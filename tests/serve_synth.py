"""A tiny synthetic serving directory (no data, no trained runs), for CI tests.

Same layout and writer (:func:`aerosentinel.serve.export_onnx.publish`) as the real export:
5 fold models x 3 small quantile boosters on real window features of synthetic windows,
torch-fitted baselines of two synthetic engines, and 45 calibration scores.
Engine degradation lives in the T48 residual, so attributions have a known answer.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnx

from aerosentinel.data.baseline_residuals import BaselineConfig, EngineBaseline, fit_engine_baseline
from aerosentinel.features import feature_names, window_features
from aerosentinel.serve.engine import BASELINE_DIR, CALIBRATION, QUANTILE_MODEL
from aerosentinel.serve.export_onnx import publish, weights_of
from aerosentinel.serve.lgbm_onnx import boosters_to_onnx
from aerosentinel.serve.onnx_graphs import baseline_to_onnx
from aerosentinel.serve.schemas import CHANNELS, WINDOW, XS_NAMES

K_FOLDS = 5
LEVELS = (0.05, 0.5, 0.95)
T48 = XS_NAMES.index("T48")
ENGINES = ("DS01-07", "DS02-11")
W_LO = np.array([0.0, 0.2, 40.0, 450.0])
W_HI = np.array([30000.0, 0.8, 90.0, 520.0])


def healthy_xs(w: np.ndarray) -> np.ndarray:
    """A smooth W -> X_s map (the 'physics' of the synthetic engines)."""
    z = (w - W_LO) / (W_HI - W_LO)
    base = np.linspace(500.0, 1500.0, len(XS_NAMES))
    return base * (1.0 + 0.3 * z[:, :1] - 0.2 * z[:, 1:2] + 0.1 * z[:, 2:3] * z[:, 3:4])


def engine_rows(seed: int, n_cycles: int = 8, rows_per_cycle: int = 160) -> dict[str, Any]:
    """Raw rows of one synthetic engine; T48 drifts upward after cycle 5."""
    rng = np.random.default_rng(seed)
    n = n_cycles * rows_per_cycle
    cycle = np.repeat(np.arange(1, n_cycles + 1), rows_per_cycle)
    w = W_LO + (W_HI - W_LO) * rng.random((n, 4))
    xs = healthy_xs(w) * (1.0 + 0.001 * rng.standard_normal((n, len(XS_NAMES))))
    xs[:, T48] += 4.0 * np.clip(cycle - 5, 0, None)
    return {"w": w.astype(np.float32), "x_s": xs.astype(np.float32), "cycle": cycle}


def fit_synthetic_baseline(seed: int) -> tuple[EngineBaseline, dict[str, Any]]:
    """Torch baseline of one synthetic engine (short fit)."""
    rows = engine_rows(seed)
    base = fit_engine_baseline(rows["w"], rows["x_s"], rows["cycle"], BaselineConfig(steps=150))
    return base, rows


def raw_windows(rows: dict[str, Any], cycle: int, n: int = 6) -> np.ndarray:
    """``n`` raw ``[64, 18]`` windows from one cycle of an engine (rows wrap if short)."""
    idx = np.flatnonzero(rows["cycle"] == cycle)
    out = []
    for i in range(n):
        sel = idx[(np.arange(WINDOW) + 10 * i) % len(idx)]
        out.append(np.concatenate([rows["w"][sel], rows["x_s"][sel]], axis=1))
    return np.stack(out).astype(np.float32)


def training_features(seed: int = 0, n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Features of synthetic full windows; RUL falls with the mean T48 residual."""
    rng = np.random.default_rng(seed)
    full = rng.standard_normal((n, WINDOW, len(CHANNELS) + len(XS_NAMES))).astype(np.float32)
    full[:, :, : len(CHANNELS)] *= 0.1
    drift = rng.uniform(0.0, 3.0, n).astype(np.float32)
    full[:, :, len(CHANNELS) + T48] = 0.3 * full[:, :, len(CHANNELS) + T48] + drift[:, None]
    y = np.clip(40.0 - 12.0 * drift + rng.normal(0.0, 2.0, n), 0.0, 40.0)
    return window_features(full), y.astype(np.float32)


def train_boosters(x: np.ndarray, y: np.ndarray) -> list[lgb.Booster]:
    """5 folds x 3 quantile boosters (folds = disjoint fifths of the rows)."""
    names = feature_names(list(CHANNELS) + [f"r_{s}" for s in XS_NAMES], regime=False)
    out = []
    for k in range(K_FOLDS):
        keep = np.arange(len(x)) % K_FOLDS != k
        for q in LEVELS:
            params = {
                "objective": "quantile",
                "alpha": q,
                "num_leaves": 7,
                "learning_rate": 0.1,
                "min_data_in_leaf": 10,
                "boost_from_average": False,
                "verbose": -1,
                "seed": k,
            }
            ds = lgb.Dataset(x[keep], y[keep], feature_name=names, free_raw_data=False)
            out.append(lgb.train(params, ds, num_boost_round=40))
    return out


def build_model_dir(out: Path) -> dict[str, Any]:
    """Write a complete serving directory to ``out``; returns its pieces for assertions."""
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / BASELINE_DIR).mkdir(parents=True)
    x, y = training_features()
    boosters = train_boosters(x, y)
    names = list(boosters[0].feature_name())
    onnx.save(
        boosters_to_onnx([b.dump_model() for b in boosters], x.shape[1], output_shape=(K_FOLDS, 3)),
        str(tmp / QUANTILE_MODEL),
    )
    rng = np.random.default_rng(1)
    units = np.arange(45)
    cal = {
        "s_lo": rng.normal(0.0, 2.0, 45).tolist(),
        "s_hi": rng.normal(0.0, 2.0, 45).tolist(),
        "fold": (units % K_FOLDS).tolist(),
        "unit": units.tolist(),
        "n_cal_units": 45,
        "min_units_asymmetric": 60,
    }
    (tmp / CALIBRATION).write_text(json.dumps(cal))
    demo, bases, engines = {}, {}, {}
    for i, eid in enumerate(ENGINES):
        base, rows = fit_synthetic_baseline(10 + i)
        rel = f"{BASELINE_DIR}/{eid}.onnx"
        onnx.save(baseline_to_onnx(weights_of(base)), str(tmp / rel))
        demo[eid], bases[eid], engines[eid] = rel, base, rows
    lo = np.r_[W_LO, np.full(len(XS_NAMES), 0.0)]
    hi = np.r_[W_HI, np.full(len(XS_NAMES), 3000.0)]
    span = hi - lo
    publish(
        tmp,
        out,
        {
            "experiment": "synthetic",
            "seed": 0,
            "calibration_draw": 0,
            "n_folds": K_FOLDS,
            "quantile_levels": list(LEVELS),
            "alpha_default": 0.1,
            "alpha_grid": [0.05, 0.1, 0.2],
            "lead_time": 5,
            "first_decision_cycle": 6,
            "window": WINDOW,
            "stride": 10,
            "downsample_factor": 10,
            "channels": list(CHANNELS),
            "feature_names": names,
            "input_ranges": {"lo": (lo - 0.25 * span).tolist(), "hi": (hi + 0.25 * span).tolist()},
            "demo_engines": demo,
        },
    )
    return {"boosters": boosters, "x": x, "baselines": bases, "engines": engines, "cal": cal}

"""Export the served model to ``models/serve/`` (offline; needs lightgbm, torch and the data).

Usage::

    uv run python -m aerosentinel.serve.export_onnx            # seed 0, draw 0
    uv run python -m aerosentinel.serve.export_onnx --out models/serve

What is written (all small JSON except the ONNX graphs):

- ``quantile_lgbm.onnx``: the K = 5 fold models x 3 quantile boosters of the Phase 4 pooled
  quantile LightGBM, one float64 graph ``features [N, 192] -> quantiles [N, 5, 3]``
  (:mod:`aerosentinel.serve.lgbm_onnx`);
- ``calibration.json``: the cycle-level, out-of-fold CQR scores of one calibration cycle per
  dev unit (``cqr_unit`` draw ``--draw`` of the Phase 4 evaluation, same generator), with
  each score's fold;
- ``baselines/<DSxx>-<unit>.onnx``: the training-time baselines of the pooled test engines
  (the bundled demo engines), as ONNX graphs built from their weights;
- ``manifest.json``: channel order, window settings, feature names, input ranges from dev
  data, lead time, file checksums, provenance and the model id.

Self-checks before writing: booster feature names equal the serving feature names; the ONNX
quantiles match ``Booster.predict`` on real dev windows (max abs diff < 1e-4); each exported
baseline matches its torch residuals (< 1e-4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from aerosentinel.data.baseline_residuals import EngineBaseline, residuals
from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.data.ncmapss_windows import channel_names
from aerosentinel.features import feature_names
from aerosentinel.pipelines.conformal import (
    _load_boosters,
    scores_of,
    subset_cfg,
    to_cycles,
)
from aerosentinel.pipelines.ncmapss import build_index, features_from_index, store_root
from aerosentinel.runs import run_dir
from aerosentinel.serve.engine import (
    BASELINE_DIR,
    CALIBRATION,
    MANIFEST,
    QUANTILE_MODEL,
    sha256_file,
)
from aerosentinel.serve.lgbm_onnx import boosters_to_onnx
from aerosentinel.serve.onnx_graphs import BaselineWeights, baseline_to_onnx
from aerosentinel.serve.schemas import CHANNELS, WINDOW
from aerosentinel.uncertainty.conformal import one_cycle_per_unit
from aerosentinel.utils import get_paths

EXPERIMENT = "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10"
PARITY_TOL = 1e-4
#: Input-range margin: a channel may leave the dev [min, max] by this share of its span.
RANGE_MARGIN = 0.25


def compose_cfg(stem: str) -> DictConfig:
    """Composed Hydra config of an experiment."""
    with initialize_config_dir(str(get_paths().configs), version_base="1.3"):
        return compose("config", overrides=[f"experiment={stem}"])


def engine_id(ds: str, unit: int) -> str:
    """Demo engine id, e.g. ``DS02-11``."""
    return f"{ds}-{int(unit):02d}"


def weights_of(base: EngineBaseline) -> BaselineWeights:
    """Numpy weights of a torch-fitted :class:`EngineBaseline`."""
    st = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in base.state.items()}
    layers = tuple((st[f"{i}.weight"], st[f"{i}.bias"]) for i in (0, 2, 4))
    return BaselineWeights(
        np.asarray(base.w_mean, np.float64),
        np.asarray(base.w_std, np.float64),
        np.asarray(base.x_mean, np.float64),
        np.asarray(base.x_std, np.float64),
        layers,
    )


def load_baseline(store: UnitStore, unit: int) -> EngineBaseline:
    """The training-time baseline of one unit (written by ``scripts/prepare_ncmapss.py``)."""
    with (store.unit_dir(unit) / "baseline.pkl").open("rb") as f:
        base: EngineBaseline = pickle.load(f)  # noqa: S301 - our own derived artifact
    return base


def baseline_parity(base: EngineBaseline, store: UnitStore, unit: int, n: int = 5000) -> float:
    """Max abs diff of the ONNX baseline vs torch residuals on ``n`` rows of the unit."""
    ua = store.load(unit)
    sel = np.linspace(0, len(ua.W) - 1, min(n, len(ua.W))).round().astype(np.int64)
    w, xs = np.asarray(ua.W)[sel], np.asarray(ua.X_s)[sel]
    ref = residuals(base, w, xs)
    sess = ort.InferenceSession(
        baseline_to_onnx(weights_of(base)).SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    got = sess.run(None, {"w": w.astype(np.float64), "x_s": xs.astype(np.float64)})[0]
    return float(np.abs(np.asarray(got) - ref).max())


def calibration_scores(rd: Path, draw_seed: int, draw: int) -> dict[str, Any]:
    """Cycle-level OOF scores of one calibration cycle per dev unit (Phase 4 ``cqr_unit``)."""
    with np.load(rd / "oof_per_window.npz") as z:
        oof = {k: z[k] for k in z.files}
    dev = to_cycles(
        oof["unit"], oof["cycle"], oof["y"], oof["y_cap"], oof["q"][None], fold=oof["fold"]
    )
    assert dev.fold is not None
    scores = scores_of(dev.q[0], dev.y_cap, dev.fold, dev.unit)
    idx = one_cycle_per_unit(dev.unit, np.random.default_rng([draw_seed, draw]))
    s = scores.take(idx)
    return {
        "s_lo": s.lo.tolist(),
        "s_hi": s.hi.tolist(),
        "fold": s.fold.tolist(),
        "unit": s.unit.tolist(),
        "cycle": dev.cycle[idx].tolist(),
    }


def input_ranges(dev_stores: list[UnitStore]) -> dict[str, list[float]]:
    """Per-channel dev [min, max] widened by :data:`RANGE_MARGIN` of the span."""
    lo = np.full(len(CHANNELS), np.inf)
    hi = np.full(len(CHANNELS), -np.inf)
    for st in dev_stores:
        for u in st.units:
            ua = st.load(u)
            both = [np.asarray(ua.W), np.asarray(ua.X_s)]
            lo = np.minimum(lo, np.concatenate([a.min(0) for a in both]))
            hi = np.maximum(hi, np.concatenate([a.max(0) for a in both]))
    span = hi - lo
    return {
        "dev_min": lo.tolist(),
        "dev_max": hi.tolist(),
        "lo": (lo - RANGE_MARGIN * span).tolist(),
        "hi": (hi + RANGE_MARGIN * span).tolist(),
    }


def _git_sha(root: Path) -> str:
    out = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def export(out: Path, *, seed: int = 0, draw: int = 0, experiment: str = EXPERIMENT) -> Path:
    """Write the serving directory; returns the manifest path."""
    paths = get_paths()
    cfg = compose_cfg(experiment)
    rd = run_dir(paths, experiment, seed)
    meta = json.loads((rd / "train_meta.json").read_text())
    k_folds = len(meta["folds"])
    subsets = [str(s) for s in cfg.data.subsets]
    if int(cfg.data.window) != WINDOW:
        raise ValueError("experiment window differs from the API schema")

    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / BASELINE_DIR).mkdir(parents=True)

    # quantile boosters -> one ONNX graph
    dev_stores = [UnitStore(store_root(), ds, "dev") for ds in subsets]
    names = feature_names(channel_names(dev_stores[0], ["W", "X_s", "residuals"]), regime=False)
    if tuple(channel_names(dev_stores[0], ["W", "X_s"])) != CHANNELS:
        raise ValueError("store channel order differs from the API schema")
    boosters = [b for k in range(k_folds) for b in _load_boosters(rd, k)]
    for b in boosters:
        if list(b.feature_name()) != names:
            raise ValueError("booster feature names differ from the serving features")
    model = boosters_to_onnx(
        [b.dump_model() for b in boosters], len(names), output_shape=(k_folds, 3)
    )
    onnx.save(model, str(tmp / QUANTILE_MODEL))

    # parity on real dev windows (one unit per subset, first 400 windows each)
    sess = ort.InferenceSession(str(tmp / QUANTILE_MODEL), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for st in dev_stores:
        sc = subset_cfg(cfg, st.dataset)
        x = features_from_index(sc, st, build_index(sc, st, st.units[:1])).x[:400]
        got = np.asarray(sess.run(None, {"features": x.astype(np.float64)})[0], np.float64)
        for k in range(k_folds):
            ref = np.stack([b.predict(x) for b in boosters[3 * k : 3 * k + 3]], axis=1)
            max_diff = max(max_diff, float(np.abs(got[:, k, :] - ref).max()))
    if max_diff >= PARITY_TOL:
        raise RuntimeError(f"quantile ONNX parity failed: max abs diff {max_diff:.3g}")

    # calibration scores
    cal = calibration_scores(rd, int(cfg.conformal.draw_seed), draw)
    n_cal = len(set(cal["unit"]))
    if n_cal != int(meta["n_cal_units"]):
        raise RuntimeError(f"{n_cal} calibration units, train_meta says {meta['n_cal_units']}")
    cal |= {
        "experiment": experiment,
        "seed": seed,
        "draw": draw,
        "draw_seed": int(cfg.conformal.draw_seed),
        "method": "cqr_unit",
        "n_cal_units": n_cal,
        "min_units_asymmetric": int(cfg.conformal.min_units_asymmetric),
    }
    (tmp / CALIBRATION).write_text(json.dumps(cal) + "\n")

    # demo-engine baselines (pooled test engines)
    demo: dict[str, str] = {}
    base_diff = 0.0
    for ds in subsets:
        st = UnitStore(store_root(), ds, "test", allow_test=True)
        for u in st.units:
            base = load_baseline(st, u)
            base_diff = max(base_diff, baseline_parity(base, st, u))
            rel = f"{BASELINE_DIR}/{engine_id(ds, u)}.onnx"
            onnx.save(baseline_to_onnx(weights_of(base)), str(tmp / rel))
            demo[engine_id(ds, u)] = rel
    if base_diff >= PARITY_TOL:
        raise RuntimeError(f"baseline ONNX parity failed: max abs diff {base_diff:.3g}")

    policy = OmegaConf.load(paths.configs / "policy" / "ncmapss.yaml")
    fields = {
        "experiment": experiment,
        "seed": seed,
        "calibration_draw": draw,
        "n_folds": k_folds,
        "quantile_levels": meta["quantile_levels"],
        "alpha_default": float(cfg.conformal.alpha),
        "alpha_grid": [float(a) for a in cfg.conformal.alpha_grid],
        "lead_time": int(policy.lead),
        "first_decision_cycle": int(policy.first_decision_cycle),
        "window": int(cfg.data.window),
        "stride": int(cfg.data.stride),
        "downsample_factor": int(cfg.data.downsample_factor),
        "channels": list(CHANNELS),
        "feature_names": names,
        "input_ranges": input_ranges(dev_stores),
        "demo_engines": demo,
        "parity": {"quantiles_max_abs_diff": max_diff, "baselines_max_abs_diff": base_diff},
        "train_commit": meta["folds"][0]["git"]["sha"],
        "export_commit": _git_sha(paths.root),
    }
    return publish(tmp, out, fields)


def publish(tmp: Path, out: Path, fields: dict[str, Any]) -> Path:
    """Checksum the files of ``tmp``, write its manifest and move it to ``out``.

    The model id is a hash of the quantile graph and the calibration scores, so a client can
    tell which model produced a prediction.
    """
    files = {
        p.relative_to(tmp).as_posix(): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()
    }
    digest = hashlib.sha256((files[QUANTILE_MODEL] + files[CALIBRATION]).encode()).hexdigest()
    manifest = {
        "format": "aerosentinel-serve/1",
        "model_id": digest[:16],
        **fields,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
    }
    (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out / MANIFEST


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=get_paths().root / "models" / "serve")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draw", type=int, default=0)
    args = ap.parse_args()
    path = export(args.out, seed=args.seed, draw=args.draw)
    m = json.loads(path.read_text())
    print(json.dumps({k: m[k] for k in ("model_id", "parity", "n_folds")}, indent=1))
    print(f"{len(m['demo_engines'])} demo engines -> {path.parent}")


if __name__ == "__main__":
    main()

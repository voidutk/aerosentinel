"""Serving benchmark: ONNX parity, Phase 4 reproduction, baseline refit effect, latency, image.

Writes ``reports/results/ncmapss-pooled_lgbm_serve-benchmark.json`` (README "Serving" tables
via ``scripts/make_tables.py``). Needs the exported model (``models/serve``), the processed
data and the Phase 4 run directory.

Usage::

    uv run python scripts/benchmark_serving.py                         # in-process parts
    uv run python scripts/benchmark_serving.py --url http://127.0.0.1:8000 \\
        --image aerosentinel-api:0.6                                   # + container parts

Latency is wall time of one ``/predict`` worth of work at batch 1 (one window, with the
14-row occlusion attribution), p50/p95 over ``--reps`` calls after warm-up, on this machine's
CPU. ``--url`` adds the same request over HTTP against a running server (e.g. the container).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.pipelines.conformal import _load_boosters, subset_cfg
from aerosentinel.pipelines.ncmapss import build_index, features_from_index, store_root
from aerosentinel.runs import git_info, run_dir
from aerosentinel.serve.baseline_fit import fit_baseline
from aerosentinel.serve.engine import ServingModel
from aerosentinel.serve.export_onnx import baseline_parity, load_baseline
from aerosentinel.serve.replay import (
    EngineRef,
    cycle_windows,
    experiment_cfg,
    open_store,
    pooled_test_engines,
)
from aerosentinel.utils import get_paths

NAME = "ncmapss-pooled_lgbm_serve-benchmark"
PARITY_TOL = 1e-4


def pct(ts: list[float]) -> dict[str, float]:
    """p50/p95/mean in milliseconds."""
    a = np.asarray(ts) * 1e3
    return {
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "mean_ms": float(a.mean()),
        "n": len(a),
    }


def parity(m: ServingModel, cfg: Any, n_per_subset: int) -> dict[str, Any]:
    """Max abs diff per booster (dev windows of every subset) and per demo baseline."""
    rd = run_dir(get_paths(), m.manifest["experiment"], int(m.manifest["seed"]))
    boosters = [b for k in range(m.n_folds) for b in _load_boosters(rd, k)]
    per = np.zeros(len(boosters))
    n_rows = 0
    for ds in cfg.data.subsets:
        st = UnitStore(store_root(), str(ds), "dev")
        sc = subset_cfg(cfg, str(ds))
        x = features_from_index(sc, st, build_index(sc, st, st.units[-2:])).x
        x = x[np.linspace(0, len(x) - 1, min(n_per_subset, len(x))).astype(int)]
        got = np.asarray(m.quantiles.run(None, {"features": x.astype(np.float64)})[0])
        got = got.reshape(len(x), -1).astype(np.float64)
        for j, b in enumerate(boosters):
            per[j] = max(per[j], float(np.abs(got[:, j] - b.predict(x)).max()))
        n_rows += len(x)
    base = {}
    for ref in pooled_test_engines(cfg):
        st = open_store(ref)
        base[ref.engine_id] = baseline_parity(load_baseline(st, ref.unit), st, ref.unit)
    return {
        "tolerance": PARITY_TOL,
        "n_dev_windows": n_rows,
        "booster_max_abs_diff": {
            f"fold{j // 3}_q{m.manifest['quantile_levels'][j % 3]}": float(per[j])
            for j in range(len(per))
        },
        "boosters_max": float(per.max()),
        "boosters_pass": bool(per.max() < PARITY_TOL),
        "baseline_max_abs_diff": base,
        "baselines_max": float(max(base.values())),
        "baselines_pass": bool(max(base.values()) < PARITY_TOL),
    }


def reproduction(m: ServingModel, cfg: Any) -> dict[str, Any]:
    """Served intervals vs the Phase 4 ``cqr_unit`` test parquet (seed, draw, alpha 0.10)."""
    rd = run_dir(get_paths(), m.manifest["experiment"], int(m.manifest["seed"]))
    d = pd.read_parquet(rd / "intervals" / "cqr_unit_test.parquet")
    d = d[(d.draw == int(m.manifest["calibration_draw"])) & np.isclose(d.alpha, 0.10)]
    d = d.set_index(["unit_key", "cycle"])
    diffs: list[list[float]] = []
    decisions_equal = 0
    n_windows = []
    for ref in pooled_test_engines(cfg):
        sess = m.engine_baseline(ref.engine_id)
        for c, win in cycle_windows(cfg, ref):
            r = m.predict_cycle(win, sess, 0.10, attribute=False)
            row = d.loc[(ref.unit_key, c)]
            diffs.append([abs(r.lower - row.lo), abs(r.median - row.med), abs(r.upper - row.hi)])
            decisions_equal += int((r.lower <= m.lead) == (row.lo <= m.lead))
            n_windows.append(len(win))
    a = np.asarray(diffs)
    return {
        "n_engines": len(pooled_test_engines(cfg)),
        "n_cycles": len(a),
        "windows_per_cycle": {
            "median": float(np.median(n_windows)),
            "min": int(min(n_windows)),
            "max": int(max(n_windows)),
        },
        "max_abs_diff": {
            "lower": float(a[:, 0].max()),
            "median": float(a[:, 1].max()),
            "upper": float(a[:, 2].max()),
        },  # fmt: skip
        "rows_over_1e-4": int((a.max(axis=1) >= 1e-4).sum()),
        "decision_agreement": decisions_equal / len(a),
    }


def refit_effect(m: ServingModel, cfg: Any, engines: list[EngineRef]) -> dict[str, Any]:
    """Numpy-refit baseline (POST /baseline) vs the training-time torch baseline.

    For each engine: refit on all rows of its first 5 cycles, then predict every scored cycle
    with both baselines. Reports per-cycle differences in median and lower bound, and the
    conformal decision cycle (first cycle with lower <= L) under both.
    """
    per: list[dict[str, Any]] = []
    for ref in engines:
        st = open_store(ref)
        ua = st.load(ref.unit)
        cyc = np.asarray(ua.A[:, st.a_col("cycle")])
        first = np.isin(cyc, np.unique(cyc)[:5])
        t0 = time.perf_counter()
        fit = fit_baseline(np.asarray(ua.W)[first], np.asarray(ua.X_s)[first], cyc[first])
        fit_s = time.perf_counter() - t0
        s_train = m.engine_baseline(ref.engine_id)
        s_refit = m.artifact_baseline(fit.weights)
        d_med, d_lo, trig = [], [], {"train": None, "refit": None}
        for c, win in cycle_windows(cfg, ref):
            a = m.predict_cycle(win, s_train, 0.10, attribute=False)
            b = m.predict_cycle(win, s_refit, 0.10, attribute=False, check_ranges=False)
            d_med.append(b.median - a.median)
            d_lo.append(b.lower - a.lower)
            for k, r in (("train", a), ("refit", b)):
                if trig[k] is None and r.lower <= m.lead:
                    trig[k] = c
        per.append({
            "engine": ref.engine_id,
            "fit_seconds": fit_s,
            "fit_mse": fit.fit_mse,
            "n_cycles": len(d_med),
            "mean_abs_diff_median": float(np.mean(np.abs(d_med))),
            "max_abs_diff_median": float(np.max(np.abs(d_med))),
            "mean_diff_median": float(np.mean(d_med)),
            "mean_abs_diff_lower": float(np.mean(np.abs(d_lo))),
            "decision_cycle_train": trig["train"],
            "decision_cycle_refit": trig["refit"],
        })  # fmt: skip
    mad = [p["mean_abs_diff_median"] for p in per]
    return {
        "engines": per,
        "mean_abs_diff_median": float(np.mean(mad)),
        "max_abs_diff_median": float(max(p["max_abs_diff_median"] for p in per)),
        "mean_abs_diff_lower": float(np.mean([p["mean_abs_diff_lower"] for p in per])),
        "decision_cycle_changes": sum(
            p["decision_cycle_train"] != p["decision_cycle_refit"] for p in per
        ),
        "fit_seconds_median": float(np.median([p["fit_seconds"] for p in per])),
    }


def latency_inprocess(m: ServingModel, cfg: Any, reps: int) -> dict[str, Any]:
    """Batch-1 and one-full-cycle latency of the engine (no HTTP)."""
    ref = EngineRef("DS02", 11)
    cycles = list(cycle_windows(cfg, ref))
    c, full = cycles[len(cycles) // 2]
    sess = m.engine_baseline(ref.engine_id)
    one = full[:1]
    out: dict[str, Any] = {"engine": ref.engine_id, "cycle": c, "cycle_windows": len(full)}
    for key, win, attribute, n in (
        ("batch1_predict", one, True, reps),
        ("batch1_no_attribution", one, False, reps),
        ("full_cycle_predict", full, True, max(20, reps // 10)),
    ):
        for _ in range(5):
            m.predict_cycle(win, sess, 0.10, attribute=attribute)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            m.predict_cycle(win, sess, 0.10, attribute=attribute)
            ts.append(time.perf_counter() - t0)
        out[key] = pct(ts)
    return out


def latency_http(url: str, m: ServingModel, cfg: Any, reps: int) -> dict[str, Any]:
    """Batch-1 ``POST /predict`` round trips against a running server."""
    import httpx

    ref = EngineRef("DS02", 11)
    cycles = list(cycle_windows(cfg, ref))
    _, full = cycles[len(cycles) // 2]
    body = {"windows": full[:1].tolist(), "engine_id": ref.engine_id}
    with httpx.Client(base_url=url, timeout=30.0) as client:
        health = client.get("/health").json()
        for _ in range(10):
            client.post("/predict", json=body).raise_for_status()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            r = client.post("/predict", json=body)
            ts.append(time.perf_counter() - t0)
            r.raise_for_status()
        sample = r.json()
    return {"url": url, "health": health, "batch1_predict": pct(ts), "sample_response": sample}


def image_info(image: str) -> dict[str, Any]:
    """Size of a local Docker image: compressed (what a pull downloads) and unpacked.

    ``docker image inspect .Size`` is the compressed content size under the containerd image
    store; the unpacked size is ``du`` of the container's root filesystem (run as root).
    """

    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()

    packed = int(run("docker", "image", "inspect", image, "--format", "{{.Size}}"))
    du = run("docker", "run", "--rm", "--user", "0", "--entrypoint", "du", image, "-sxb", "/")
    unpacked = int(du.split()[0])
    return {
        "image": image,
        "compressed_bytes": packed,
        "compressed_mb": round(packed / 1e6, 1),
        "unpacked_bytes": unpacked,
        "unpacked_mb": round(unpacked / 1e6, 1),
    }


def main() -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, default=get_paths().root / "models" / "serve")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--url", default=None, help="running server for HTTP latency")
    ap.add_argument("--image", default=None, help="Docker image to size")
    ap.add_argument("--only", choices=["container"], default=None,
                    help="update only the container fields of an existing JSON")  # fmt: skip
    args = ap.parse_args()

    paths = get_paths()
    out_path = paths.results / f"{NAME}.json"
    m = ServingModel(args.model_dir)
    cfg = experiment_cfg(m.manifest["experiment"])
    doc: dict[str, Any]
    if args.only == "container":
        doc = json.loads(out_path.read_text())
    else:
        engines = pooled_test_engines(cfg)
        refit_set = [e for i, e in enumerate(engines) if i % 4 == 0]  # 8 of 29, all subsets
        print("parity ...", flush=True)
        par = parity(m, cfg, n_per_subset=400)
        print("reproduction ...", flush=True)
        rep = reproduction(m, cfg)
        print("latency ...", flush=True)
        lat = latency_inprocess(m, cfg, args.reps)
        print(f"refit effect on {len(refit_set)} engines ...", flush=True)
        ref = refit_effect(m, cfg, refit_set)
        doc = {
            "experiment": NAME,
            "dataset": "ncmapss-pooled",
            "model": "lgbm",
            "setting": "serve-benchmark",
            "served": {
                "source_experiment": m.manifest["experiment"],
                "seed": m.manifest["seed"],
                "calibration_draw": m.manifest["calibration_draw"],
                "model_id": m.model_id,
                "n_folds": m.n_folds,
                "lead_time": m.lead,
            },
            "parity": par,
            "phase4_reproduction": rep,
            "baseline_refit_effect": ref,
            "latency_inprocess": lat,
            "machine": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": sys.version.split()[0],
            },
            "git": git_info(paths.root),
        }
    if args.url:
        doc["latency_http"] = latency_http(args.url, m, cfg, args.reps)
    if args.image:
        doc["image"] = image_info(args.image)
    doc["written_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    out_path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

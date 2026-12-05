"""Build the dashboard's demo bundle ``app/demo_data/`` (SPEC §9; must stay <= 10 MB).

Everything the "Fleet Control Room" shows is precomputed here, so the app reads no raw data
and needs neither the model nor the package:

- ``cycles.parquet``: every scored cycle (>= 6) of the 29 pooled N-CMAPSS test engines: true
  RUL (capped and uncapped), and the median and bounds at alpha 0.05 / 0.10 / 0.20. These
  are the Phase 4 ``cqr_unit`` intervals of the served run (seed 0, calibration draw 0),
  which the served ONNX model reproduces (``scripts/benchmark_serving.py``).
- ``attributions.parquet``: per cycle, the served model's occlusion attribution of the 14
  residual sensors (RUL cycles each sensor's deviation costs), on up to 16 evenly spaced
  windows of the cycle.
- ``profiles.parquet``: per cycle, the flight's altitude and Mach resampled to 120 points.
- ``engines.parquet``: per engine and alpha, the conformal policy's decision and removal
  cycle and outcome (lead time 5), plus the engine's subset, flight class and last cycle.
- ``policy.json``: the Phase 5 cost table (pooled test engines) at C_f/C_p 5, 10, 50.
- ``meta.json``: provenance and caveats.

Usage::

    uv run python scripts/build_demo_bundle.py
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aerosentinel.decision.policy import simulate, threshold_decision
from aerosentinel.runs import git_info, run_dir
from aerosentinel.serve.engine import PLAN_HORIZON, ServingModel
from aerosentinel.serve.replay import (
    cycle_windows,
    experiment_cfg,
    flight_profile,
    open_store,
    pooled_test_engines,
)
from aerosentinel.serve.schemas import XS_NAMES
from aerosentinel.utils import get_paths

OUT = get_paths().root / "app" / "demo_data"
MAX_BYTES = 10 * 1024 * 1024
ALPHAS = (0.05, 0.10, 0.20)
WINDOWS_PER_CYCLE = 16
PROFILE_POINTS = 120
POLICY_ROWS = (
    ("fixed_subset", "Fixed interval, T* per subset"),
    ("fixed_pooled", "Fixed interval, pooled T*"),
    ("point", "Point threshold, OOF-tuned margin"),
    ("conformal_a05", "Conformal lower bound, α = 0.05"),
    ("conformal_a10", "Conformal lower bound, α = 0.10"),
    ("conformal_a20", "Conformal lower bound, α = 0.20"),
    ("oracle", "Oracle (removal exactly at t_fail)"),
)


def akey(alpha: float) -> str:
    """Column suffix of an alpha (``0.10`` -> ``10``)."""
    return f"{round(alpha * 100):02d}"


def intervals(m: ServingModel) -> pd.DataFrame:
    """Phase 4 cqr_unit test intervals of the served seed and draw, one row per cycle."""
    rd = run_dir(get_paths(), m.manifest["experiment"], int(m.manifest["seed"]))
    d = pd.read_parquet(rd / "intervals" / "cqr_unit_test.parquet")
    d = d[d.draw == int(m.manifest["calibration_draw"])]
    wide = None
    for a in ALPHAS:
        s = d[np.isclose(d.alpha, a)].set_index(["unit_key", "cycle"])
        cols = s[["lo", "hi"]].rename(columns={"lo": f"lo_{akey(a)}", "hi": f"hi_{akey(a)}"})
        if wide is None:
            wide = s[["dataset", "unit", "y_capped", "y_uncapped", "med"]].join(cols)
        else:
            if not np.allclose(wide["med"], s["med"].reindex(wide.index)):
                raise RuntimeError("median differs across alpha")
            wide = wide.join(cols)
    assert wide is not None
    return wide.reset_index().sort_values(["unit_key", "cycle"])


def policy_table(results: Path) -> dict[str, Any]:
    """Phase 5 test-engine costs per C_f/C_p and policy (from the results JSONs)."""
    out: dict[str, Any] = {}
    for ratio in (5, 10, 50):
        doc = json.loads(
            (results / f"ncmapss-pooled_lgbm_policy-cqr-unit-cf{ratio}-l5.json").read_text()
        )
        t = doc["results"]["test"]
        rows = []
        for key, label in POLICY_ROWS:
            p, ci = t["policies"][key], t["ci"][key]
            rows.append({
                "key": key,
                "policy": label,
                "cost": p["cost_per_engine"]["mean"],
                "cost_std_seeds": p["cost_per_engine"]["std_seeds"],
                "cost_ci": [ci["cost"]["lo"], ci["cost"]["hi"]],
                "failure_pct": 100 * p["failure_rate"]["mean"],
                "failure_ci_pct": [100 * ci["failed"]["lo"], 100 * ci["failed"]["hi"]],
                "waste": p["mean_waste"]["mean"],
                "saving_vs_subset_pct": t["savings"].get(key, {}).get("fixed_subset", {}).get(
                    "pct_of_base"
                ),
            })  # fmt: skip
        out[str(ratio)] = {
            "rows": rows,
            "assumptions": doc["assumptions"]["text"],
            "typical_life": doc["assumptions"]["typical_life"],
            "n_engines": t["policies"]["oracle"]["n_engines"],
            "source": f"reports/results/{doc['experiment']}.json",
        }
    return out


def main() -> int:
    """Build and size-check the bundle."""
    paths = get_paths()
    m = ServingModel(paths.root / "models" / "serve")
    cfg = experiment_cfg(m.manifest["experiment"])
    iv = intervals(m)
    engines = pooled_test_engines(cfg)
    attr_rows, prof_rows, eng_rows = [], [], []
    for i, ref in enumerate(engines):
        print(f"[{i + 1}/{len(engines)}] {ref.engine_id}", flush=True)
        sess = m.engine_baseline(ref.engine_id)
        for c, win in cycle_windows(cfg, ref):
            sel = np.unique(np.linspace(0, len(win) - 1, WINDOWS_PER_CYCLE).round().astype(int))
            r = m.predict_cycle(win[sel], sess, 0.10)
            delta = dict((s, d) for s, d, _ in r.attributions)
            attr_rows.append({"engine_id": ref.engine_id, "cycle": c,
                              **{s: np.float32(delta[s]) for s in XS_NAMES}})  # fmt: skip
            prof = flight_profile(ref, c, PROFILE_POINTS)
            prof_rows.append({
                "engine_id": ref.engine_id,
                "cycle": c,
                "alt": prof[:, 0].astype(np.float32),
                "mach": prof[:, 1].astype(np.float32),
            })  # fmt: skip
        e = iv[iv.unit_key == ref.unit_key]
        t_fail = e.cycle + e.y_uncapped
        if t_fail.nunique() != 1:
            raise RuntimeError(f"{ref.engine_id}: inconsistent last cycle")
        st = open_store(ref)
        ua = st.load(ref.unit)
        fc = int(np.asarray(ua.A[:1, st.a_col("Fc")])[0])
        row: dict[str, Any] = {
            "engine_id": ref.engine_id,
            "dataset": ref.dataset,
            "unit": ref.unit,
            "flight_class": fc,
            "first_cycle": int(e.cycle.min()),
            "t_fail": int(t_fail.iloc[0]),
        }
        for a in ALPHAS:
            cyc = e.cycle.to_numpy()
            lo = e[f"lo_{akey(a)}"].to_numpy()
            d = threshold_decision(cyc, lo, float(m.lead))
            o = simulate(ref.unit_key, d, int(t_fail.iloc[0]), m.lead)
            row |= {
                f"decision_{akey(a)}": -1 if o.decision_cycle is None else o.decision_cycle,
                f"removal_{akey(a)}": -1 if o.removal_cycle is None else o.removal_cycle,
                f"failed_{akey(a)}": bool(o.failed),
                f"waste_{akey(a)}": int(o.waste),
            }
        eng_rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    cycles = iv.merge(pd.DataFrame([{"unit_key": e.unit_key, "engine_id": e.engine_id}
                                    for e in engines]), on="unit_key")  # fmt: skip
    keep = ["engine_id", "cycle", "y_uncapped", "y_capped", "med"]
    keep += [f"{b}_{akey(a)}" for a in ALPHAS for b in ("lo", "hi")]
    cycles = cycles[keep].rename(columns={"y_uncapped": "rul_true", "y_capped": "rul_true_capped"})
    for c in cycles.columns[2:]:
        cycles[c] = cycles[c].astype(np.float32)
    cycles["cycle"] = cycles["cycle"].astype(np.int16)
    opts = {"index": False, "compression": "zstd"}
    cycles.to_parquet(OUT / "cycles.parquet", **opts)
    pd.DataFrame(attr_rows).astype({"cycle": np.int16}).to_parquet(
        OUT / "attributions.parquet", **opts
    )
    pd.DataFrame(prof_rows).astype({"cycle": np.int16}).to_parquet(OUT / "profiles.parquet", **opts)
    pd.DataFrame(eng_rows).to_parquet(OUT / "engines.parquet", **opts)
    (OUT / "policy.json").write_text(json.dumps(policy_table(paths.results), indent=1) + "\n")
    bench = paths.results / "ncmapss-pooled_lgbm_serve-benchmark.json"
    meta = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "built_by": "scripts/build_demo_bundle.py",
        "git": git_info(paths.root),
        "model_id": m.model_id,
        "experiment": m.manifest["experiment"],
        "seed": m.manifest["seed"],
        "calibration_draw": m.manifest["calibration_draw"],
        "lead_time": m.lead,
        "plan_horizon": PLAN_HORIZON,
        "first_decision_cycle": int(m.manifest["first_decision_cycle"]),
        "alphas": list(ALPHAS),
        "n_engines": len(engines),
        "n_cycles": int(len(cycles)),
        "attribution": (
            "Occlusion against the healthy baseline: each residual sensor reset to 0 and the "
            f"fold-mean median re-predicted, on up to {WINDOWS_PER_CYCLE} evenly spaced windows "
            "of the cycle. delta = RUL cycles the sensor's deviation costs."
        ),
        "intervals": (
            "Unit-level CQR (CV+ over 5 fold models, 45 calibration engines, alpha split 50/50), "
            "seed 0 and calibration draw 0 of the Phase 4 pooled run; the README's Phase 4 "
            "tables average 3 seeds x 20 draws."
        ),
        "benchmark": json.loads(bench.read_text())["phase4_reproduction"]
        if bench.is_file()
        else None,
        "sensors": list(XS_NAMES),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    total = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    print(f"bundle: {total / 1e6:.2f} MB in {OUT}")
    if total > MAX_BYTES:
        raise SystemExit(f"bundle is {total / 1e6:.1f} MB > 10 MB: publish it as an HF dataset")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

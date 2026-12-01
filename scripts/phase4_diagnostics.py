"""Post-hoc Phase 4 diagnostics: why calibrated intervals over-cover under a capped target.

Written after the first test results (not pre-registered); it changes no method or number.
For each evaluated interval setting it reads the saved per-cycle parquet files and writes
``reports/results/<dataset>_lgbm_cqr-diag-a10.json`` with, at α = 0.10 and per seed:

- the share of dev out-of-fold and of headline test rows whose true RUL is at the cap
  (``y_uncapped >= cap``): a point mass in the target;
- for every method, coverage / lower / upper violation on dev out-of-fold rows (leave-unit-out
  calibration) and on headline test rows, and the share of intervals whose upper bound reaches
  the cap (such an interval can never miss upward against the capped truth).

If the point mass at the cap exceeds α_hi, the calibrated upper bound sits at the cap, the
upper tail never misses, and coverage tends to 1 − α_lo instead of 1 − α.

Usage: ``uv run python scripts/phase4_diagnostics.py``
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from aerosentinel.runs import git_info
from aerosentinel.utils import get_paths

SETTINGS = (
    "cmapss-fd002_lgbm_cqr-cap125-a10",
    "cmapss-fd004_lgbm_cqr-cap125-a10",
    "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10",
    "ncmapss-ds02_lgbm_cqr-single-full-res-cap48-ds10-a10",
)
ALPHA = 0.10


def row_caps(df: pd.DataFrame, data_cfg: dict[str, Any]) -> np.ndarray:
    """Cap of every row (dataset-wise when pooled)."""
    caps = data_cfg.get("caps")
    if caps:
        return df["dataset"].map({str(k): float(v) for k, v in caps.items()}).to_numpy()
    return np.full(len(df), float(data_cfg["cap"]))


def rates(df: pd.DataFrame, cap: np.ndarray) -> dict[str, float]:
    """Coverage, violations and upper-bound-at-cap share (mean over draws if several)."""
    y, lo, hi = df["y_capped"].to_numpy(), df["lo"].to_numpy(), df["hi"].to_numpy()
    return {
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "lower_violation": float(np.mean(y < lo)),
        "upper_violation": float(np.mean(y > hi)),
        "share_upper_bound_at_or_above_cap": float(np.mean(hi >= cap - 1e-9)),
        "rows": int(len(df)),
    }


def diagnose(doc: dict[str, Any]) -> dict[str, Any]:
    root = get_paths().root
    data_cfg = doc["config"]["data"]
    per_seed = []
    for block in doc["per_seed"]:
        out: dict[str, Any] = {"seed": block["seed"], "methods": {}}
        for m, files in block["interval_files"].items():
            res: dict[str, Any] = {}
            for split, rec in files.items():
                if rec["path"] is None:
                    continue
                df = pd.read_parquet(root / rec["path"])
                df = df[np.isclose(df["alpha"], ALPHA)]
                if split == "test" and "is_last" in df:
                    df = df[df["is_last"]]
                cap = row_caps(df, data_cfg)
                res[split] = rates(df, cap)
                at_cap = float(np.mean(df["y_uncapped"].to_numpy() >= cap))
                out.setdefault("share_rows_at_cap", {})[split] = at_cap
            out["methods"][m] = res
        per_seed.append(out)
    methods = sorted({m for b in per_seed for m in b["methods"]})
    summary: dict[str, Any] = {}
    for m in methods:
        summary[m] = {}
        for split in ("dev_oof", "test"):
            vals = [b["methods"][m][split] for b in per_seed if split in b["methods"].get(m, {})]
            if vals:
                summary[m][split] = {
                    k: float(np.mean([v[k] for v in vals])) for k in vals[0] if k != "rows"
                }
    at_cap = {
        split: float(np.mean([b["share_rows_at_cap"][split] for b in per_seed]))
        for split in ("dev_oof", "test")
    }
    return {
        "alpha_lo": doc["alpha_lo"],
        "alpha_hi": doc["alpha_hi"],
        "share_rows_at_cap": at_cap,
        "point_mass_exceeds_alpha_hi": at_cap["dev_oof"] > float(doc["alpha_hi"]),
        "summary": summary,
        "per_seed": per_seed,
    }


def round_cap_hits(doc: dict[str, Any]) -> dict[str, Any]:
    """Boosters per quantile level whose best iteration reached the round cap (budget flag)."""
    root = get_paths().root
    cap = int(doc["config"]["model"]["params"]["n_estimators"])
    levels = [f"{q:g}" for q in doc["quantile_levels"]]
    hits = dict.fromkeys(levels, 0)
    total = 0
    for seed in doc["seeds"]:
        for p in sorted(
            (root / "outputs" / "runs" / doc["experiment"] / f"seed_{seed}").glob(
                "fold_*.done.json"
            )
        ):
            its = json.loads(p.read_text())["best_iterations"]
            total += 1
            for lv, it in zip(levels, its, strict=True):
                hits[lv] += int(it >= cap - 5)
    return {"n_estimators_cap": cap, "fits_per_level": total, "hit_cap_per_level": hits}


def main() -> int:
    """Write one diagnostics JSON per evaluated setting."""
    paths = get_paths()
    for stem in SETTINGS:
        p = paths.results / f"{stem}.json"
        if not p.exists():
            print(f"{stem}: not evaluated, skipped")
            continue
        doc = json.loads(p.read_text())
        name = f"{doc['dataset']}_lgbm_cqr-diag-a10"
        out = {
            "experiment": name,
            "dataset": doc["dataset"],
            "model": "lgbm",
            "setting": "cqr-diag-a10",
            "written_by": "scripts/phase4_diagnostics.py",
            "post_hoc": "written after the first Phase 4 test results; not pre-registered; "
            "reads saved intervals only and changes no method or number",
            "source_experiment": stem,
            "alpha": ALPHA,
            "test_rows": "C-MAPSS: last cycle per test unit; N-CMAPSS: every test cycle >= 6",
            "dev_rows": "every dev cycle, out-of-fold model, leave-unit-out calibration",
            **diagnose(doc),
            "boosting_rounds": round_cap_hits(doc),
            "git": git_info(paths.root),
        }
        (paths.results / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
        print(
            f"{name}: rows at cap dev {out['share_rows_at_cap']['dev_oof']:.3f} "
            f"test {out['share_rows_at_cap']['test']:.3f}; alpha_hi {out['alpha_hi']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

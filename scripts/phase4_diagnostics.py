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

It also re-diagnoses the superseded results in ``reports/results/superseded/`` (the first
FD002 / FD004 / DS02 fits, whose quantile boosters started from the marginal quantile; their
run directories were moved to ``outputs/runs/_superseded_bfa/``) and writes their diagnostics
next to them, so the bug note in the README compares like with like.

Usage: ``uv run python scripts/phase4_diagnostics.py``
"""

from __future__ import annotations

import json
from pathlib import Path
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
SUPERSEDED_RUNS = "outputs/runs/_superseded_bfa"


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


def _relocate(path: str, superseded: bool) -> str:
    """Interval-file path of a run (moved under ``SUPERSEDED_RUNS`` if superseded)."""
    return path.replace("outputs/runs/", SUPERSEDED_RUNS + "/", 1) if superseded else path


def diagnose(doc: dict[str, Any], superseded: bool = False) -> dict[str, Any]:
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
                df = pd.read_parquet(root / _relocate(rec["path"], superseded))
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


def round_cap_hits(doc: dict[str, Any], superseded: bool = False) -> dict[str, Any]:
    """Boosters per quantile level that ran into the round cap (budget flag).

    A booster ran to the cap when early stopping never fired, i.e. its best iteration is
    within the last ``early_stopping_rounds`` rounds. Also records the fewest rounds per
    level (a booster that stops after a handful of rounds has learned next to nothing).
    """
    root = get_paths().root
    cap = int(doc["config"]["model"]["params"]["n_estimators"])
    esr = int(doc["config"]["model"]["early_stopping_rounds"])
    levels = [f"{q:g}" for q in doc["quantile_levels"]]
    hits = dict.fromkeys(levels, 0)
    fewest: dict[str, int] = {}
    total = 0
    for seed in doc["seeds"]:
        for p in sorted(
            (
                root
                / (SUPERSEDED_RUNS if superseded else "outputs/runs")
                / doc["experiment"]
                / f"seed_{seed}"
            ).glob("fold_*.done.json")
        ):
            its = json.loads(p.read_text())["best_iterations"]
            total += 1
            for lv, it in zip(levels, its, strict=True):
                hits[lv] += int(it > cap - esr)
                fewest[lv] = min(fewest.get(lv, it), int(it))
    return {
        "n_estimators_cap": cap,
        "early_stopping_rounds": esr,
        "hit_cap_rule": "best_iteration > n_estimators - early_stopping_rounds",
        "fits_per_level": total,
        "hit_cap_per_level": hits,
        "fewest_rounds_per_level": fewest,
    }


def main() -> int:
    """Write one diagnostics JSON per evaluated setting (current and superseded)."""
    paths = get_paths()
    for out_dir, superseded in ((paths.results, False), (paths.results / "superseded", True)):
        for stem in SETTINGS:
            p = out_dir / f"{stem}.json"
            if not p.exists():
                print(f"{stem}: not evaluated{' (superseded)' if superseded else ''}, skipped")
                continue
            write_diag(p, out_dir, superseded)
    return 0


def write_diag(p: Path, out_dir: Path, superseded: bool) -> None:
    """Diagnose one interval results JSON and write its diagnostics JSON into ``out_dir``."""
    paths = get_paths()
    stem = p.stem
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
        "train_commit": doc.get("train_commit"),
        "preregistration_commit": doc.get("preregistration_commit"),
        "n_cal_units": doc["n_cal_units"],
        "alpha": ALPHA,
        "test_rows": "C-MAPSS: last cycle per test unit; N-CMAPSS: every test cycle >= 6",
        "dev_rows": "every dev cycle, out-of-fold model, leave-unit-out calibration",
        **diagnose(doc, superseded),
        "boosting_rounds": round_cap_hits(doc, superseded),
        "git": git_info(paths.root),
    }
    if superseded:
        out["superseded"] = (
            "diagnostics of the first fit, superseded: its quantile boosters started from "
            "the marginal quantile (LightGBM boost_from_average=True)"
        )
    (out_dir / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"{name}: rows at cap dev {out['share_rows_at_cap']['dev_oof']:.3f} "
        f"test {out['share_rows_at_cap']['test']:.3f}; alpha_hi {out['alpha_hi']}"
    )


if __name__ == "__main__":
    raise SystemExit(main())

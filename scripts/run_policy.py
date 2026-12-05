"""Run the Phase 5 maintenance-policy simulator (SPEC §7) on saved Phase 4 intervals.

Usage::

    uv run python scripts/run_policy.py --stage check      # verify the alpha-grid intervals
    uv run python scripts/run_policy.py --stage simulate   # tune on dev OOF, simulate, write JSONs

Stages:

- ``check``: recomputes every dev out-of-fold bound from the saved OOF quantiles and
  calibration scores (all seeds, alphas, draws) and compares it with the saved parquet; checks
  the saved test bounds for monotonicity in alpha and against the Phase 4 coverage. Writes
  ``reports/results/ncmapss-pooled_lgbm_policy-interval-check.json``; exits 1 if it fails.
- ``simulate``: refuses to run unless the "Phase 5 pre-registered hypotheses" are committed in
  README.md and the compute paths (src, configs, pyproject, uv.lock) are clean. Writes one
  results JSON per setting and C_f/C_p ratio.

Nothing is retrained or re-predicted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aerosentinel.pipelines.policy import interval_check, load_policy_cfg, simulate_all


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("check", "simulate"), required=True)
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="policy YAML (default: configs/policy/ncmapss.yaml)",
    )
    ap.add_argument("--allow-dirty", action="store_true", help="tests only; recorded in the JSONs")
    args = ap.parse_args(argv)
    cfg = load_policy_cfg(args.config)
    if args.stage == "check":
        doc = interval_check(cfg)
        for ds, block in doc["settings"].items():
            for s in block["per_seed"]:
                d, t = s["dev"], s["test"]
                print(
                    f"[check] {ds} seed {s['seed']}: passed={s['passed']} "
                    f"dev max|diff|={d['max_abs_diff']:.2e} over {d['rows_compared']} rows; "
                    f"test lo/hi monotonicity violations="
                    f"{t['rows_lower_bound_decreasing_in_alpha']}/"
                    f"{t['rows_upper_bound_increasing_in_alpha']}, "
                    f"max coverage diff vs Phase 4={t['max_coverage_diff_vs_phase4_json']:.1e}"
                )
        print(f"[check] passed={doc['passed']}")
        return 0 if doc["passed"] else 1
    simulate_all(cfg, allow_dirty=args.allow_dirty)
    return 0


if __name__ == "__main__":
    sys.exit(main())

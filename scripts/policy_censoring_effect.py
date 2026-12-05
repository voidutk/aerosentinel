"""Before/after the post-hoc censoring correction (Phase 5) -> one results JSON.

Usage: ``uv run python scripts/policy_censoring_effect.py [--before <commit>]``

The pre-correction policy results are the JSONs committed at ``--before`` (default
``26af844``, the Phase 5 results commit, which counted the five dev engines that stop at the
100-cycle simulation cap as run to failure). The post-correction results are the current
``reports/results/ncmapss-pooled_lgbm_policy-*-cf*-l*.json``, which drop them as right-censored.
Writes ``reports/results/ncmapss-pooled_lgbm_policy-censoring-effect.json`` with, per C_f/C_p,
split and policy: cost per engine, failure rate and mean waste before and after, the tuned
parameters, and the cost differences against both fixed-interval baselines. Both sides are
copied from results JSONs; nothing is recomputed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from typing import Any

from aerosentinel.runs import git_info
from aerosentinel.utils import get_paths

DATASET = "ncmapss-pooled"
PATTERN = f"reports/results/{DATASET}_lgbm_policy-cqr-unit-cf"
METRICS = (("cost_per_engine", "cost"), ("failure_rate", "failure_rate"), ("mean_waste", "waste"))


def _before(commit: str) -> dict[str, dict[str, Any]]:
    root = get_paths().root
    names = subprocess.run(
        ["git", "ls-tree", "--name-only", commit, "reports/results/"],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout.split()  # fmt: skip
    out = {}
    for n in names:
        if n.startswith(PATTERN) and n.endswith(".json"):
            text = subprocess.run(
                ["git", "show", f"{commit}:{n}"], cwd=root, check=True, capture_output=True,
                text=True,
            ).stdout  # fmt: skip
            d = json.loads(text)
            out[f"{float(d['assumptions']['cost_ratio']):g}"] = d
    return out


def _after() -> dict[str, dict[str, Any]]:
    paths = get_paths()
    out = {}
    for p in sorted(paths.results.glob(f"{DATASET}_lgbm_policy-cqr-unit-cf*-l*.json")):
        d = json.loads(p.read_text())
        out[f"{float(d['assumptions']['cost_ratio']):g}"] = d
    return out


def _tuned(d: dict[str, Any]) -> dict[str, Any]:
    t = d["tuned"]
    return {
        "t_star_subset": {g: v["t_star"] for g, v in t["fixed_subset"].items()},
        "t_star_pooled": t["fixed_pooled"]["pooled"]["t_star"],
        "margin_per_seed": [s["margin"] for s in t["per_seed"]],
        "alpha_star_per_seed": [s["alpha_star"] for s in t["per_seed"]],
        "typical_life": d["assumptions"]["typical_life"],
        "n_dev_units": len(d["dev_units"]),
        "n_test_units": len(d["test_units"]),
    }


def _side(d: dict[str, Any], split: str) -> dict[str, Any]:
    r = d["results"][split]
    pols = {p: {k: v[m]["mean"] for m, k in METRICS} for p, v in r["policies"].items()}
    sav = {
        p: {b: r["savings"][p][b]["pct_of_base"] for b in r["savings"][p]}
        for p in r.get("savings", {})
    }
    return {"policies": pols, "cost_difference_pct": sav}


def main() -> int:
    """Write the before/after JSON."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before", default="26af844", help="commit holding the pre-correction JSONs")
    args = ap.parse_args()
    paths = get_paths()
    before, after = _before(args.before), _after()
    if not before or set(before) != set(after):
        print(f"cost ratios differ: before {sorted(before)}, after {sorted(after)}")
        return 1
    per_ratio = {}
    for r in sorted(after, key=float):
        b, a = before[r], after[r]
        per_ratio[r] = {
            "tuned": {"before": _tuned(b), "after": _tuned(a)},
            **{sp: {"before": _side(b, sp), "after": _side(a, sp)} for sp in ("dev_oof", "test")},
        }
    a0 = after[sorted(after, key=float)[0]]
    doc = {
        "experiment": f"{DATASET}_lgbm_policy-censoring-effect",
        "dataset": DATASET,
        "model": "lgbm",
        "setting": "policy-censoring-effect",
        "protocol": "policy-diag",
        "post_hoc": True,
        "written_by": "scripts/policy_censoring_effect.py",
        "before_commit": args.before,
        "censoring": a0.get("censoring"),
        "per_ratio": per_ratio,
        "git": git_info(paths.root),
    }
    out = paths.results / f"{doc['experiment']}.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out.relative_to(paths.root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

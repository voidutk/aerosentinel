"""Phase 5 post-hoc diagnostics (not pre-registered) -> one results JSON.

Usage: ``uv run python scripts/policy_diagnostics.py`` (after ``scripts/run_policy.py
--stage simulate``).

Writes ``reports/results/ncmapss-pooled_lgbm_policy-diag-l5.json`` with, for every C_f/C_p:

1. Failures per run: the number of engines failing in service in each (seed, calibration
   draw) run of every policy, on test and dev OOF, as a histogram. The results JSONs keep
   only means; a statement such as "at most k engines fail" needs the per-run counts.
2. Costs without the short-lived engines: mean cost per engine of every policy on the test
   engines that the per-subset fixed interval did not let fail (the engines it let fail in
   every run are dropped).

Policies are re-run with the decision rules and the tuned parameters recorded in the results
JSONs (no re-tuning); the script checks that the re-run reproduces each JSON's mean cost.
Units the results JSON lists as right-censored are dropped, as in the simulation.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import numpy as np

from aerosentinel.decision.policy import (
    CostModel,
    Outcome,
    mean_cost,
    run_fixed,
    run_oracle,
    run_threshold,
    trajectories,
)
from aerosentinel.pipelines.policy import Source, conformal_name, prediction_sets
from aerosentinel.runs import git_info
from aerosentinel.utils import get_paths

DATASET = "ncmapss-pooled"


def _docs() -> list[dict[str, Any]]:
    paths = get_paths()
    docs = [
        json.loads(p.read_text())
        for p in sorted(paths.results.glob(f"{DATASET}_lgbm_policy-*-cf*-l*.json"))
    ]
    return sorted(docs, key=lambda d: float(d["assumptions"]["cost_ratio"]))


def _hist(counts: list[int]) -> dict[str, Any]:
    c = Counter(counts)
    return {
        "runs": len(counts),
        "failures_per_run": {str(k): c[k] for k in sorted(c)},
        "max": int(max(counts)),
        "mean": float(np.mean(counts)),
        "share_runs_ge_2": float(np.mean([k >= 2 for k in counts])),
    }


def runs_of(doc: dict[str, Any], src: Source, split: str) -> dict[str, list[list[Outcome]]]:
    """Every policy's per-run outcomes, re-simulated with the JSON's tuned parameters."""
    a = doc["assumptions"]
    lead, first = int(a["lead"]), int(a["first_decision_cycle"])
    grid = [float(x) for x in doc["alpha_grid"]]
    method = doc["source"]["method"]
    t_sub = {g: int(v["t_star"]) for g, v in doc["tuned"]["fixed_subset"].items()}
    t_pool = {g: int(v["t_star"]) for g, v in doc["tuned"]["fixed_pooled"].items()}
    tuned = {int(s["seed"]): s for s in doc["tuned"]["per_seed"]}
    out: dict[str, list[list[Outcome]]] = {}
    for seed in src.seeds:
        frame = src.frame(seed, method, split)
        key = "test_units" if split == "test" else "dev_units"
        cens = doc.get("censoring", {}).get(key, [])  # right-censored units were dropped
        frame = frame[~frame["unit_key"].isin(cens)].reset_index(drop=True)
        sets = {al: prediction_sets(frame, src, split, al) for al in grid}
        base = trajectories(sets[float(doc["alpha"])][0].frame)
        m = int(tuned[seed]["margin"])
        out.setdefault("point", []).append(run_threshold(base, "med", lead + m, lead, first))
        if seed == src.seeds[0]:
            out["fixed_subset"] = [run_fixed(base, t_sub, lead, first)]
            out["fixed_pooled"] = [run_fixed(base, t_pool, lead, first)]
            out["oracle"] = [run_oracle(base, lead, first)]
        astar = float(tuned[seed]["alpha_star"])
        for al in grid:
            for ps in sets[al]:
                o = run_threshold(trajectories(ps.frame), "lo", lead, lead, first)
                out.setdefault(conformal_name(al), []).append(o)
                if np.isclose(al, astar):
                    out.setdefault("conformal_alpha_star", []).append(o)
    return out


def main() -> int:
    """Write the diagnostics JSON."""
    paths = get_paths()
    docs = _docs()
    if not docs:
        print("no policy results; run scripts/run_policy.py --stage simulate first")
        return 1
    src = Source.load(docs[0]["source"]["experiment"])
    per_ratio: dict[str, Any] = {}
    for doc in docs:
        a = doc["assumptions"]
        cm = CostModel(float(a["c_p"]), float(a["c_f"]), float(a["waste_per_cycle"]))
        block: dict[str, Any] = {}
        for split in ("test", "dev_oof"):
            runs = runs_of(doc, src, split)
            fail = {p: _hist([sum(o.failed for o in r) for r in rs]) for p, rs in runs.items()}
            for p, rs in runs.items():  # reproduces the results JSON
                got = float(np.mean([mean_cost(r, cm) for r in rs]))
                want = doc["results"][split]["policies"][p]["cost_per_engine"]["mean"]
                if not np.isclose(got, want, rtol=0, atol=1e-9):
                    raise RuntimeError(f"{p} {split}: re-run cost {got} != JSON {want}")
            block[split] = {"failure_counts": fail}
        t = doc["results"]["test"]
        short = sorted(
            int(u["unit_key"]) for u in t["per_unit"]["fixed_subset"] if float(u["failed"]) == 1.0
        )
        without = {
            p: float(np.mean([u["cost"] for u in rows if int(u["unit_key"]) not in short]))
            for p, rows in t["per_unit"].items()
        }
        block["test"]["cost_without_short_lived"] = {
            "dropped_units": short,
            "n_engines": len(t["per_unit"]["oracle"]) - len(short),
            "cost_per_engine": without,
        }
        per_ratio[f"{float(a['cost_ratio']):g}"] = block
    doc_out = {
        "experiment": f"{DATASET}_lgbm_policy-diag-l{docs[0]['assumptions']['lead']}",
        "dataset": DATASET,
        "model": "lgbm",
        "setting": f"policy-diag-l{docs[0]['assumptions']['lead']}",
        "protocol": "policy-diag",
        "post_hoc": True,
        "written_by": "scripts/policy_diagnostics.py",
        "source_results": [d["experiment"] for d in docs],
        "per_ratio": per_ratio,
        "git": git_info(paths.root),
    }
    out = paths.results / f"{doc_out['experiment']}.json"
    out.write_text(json.dumps(doc_out, indent=2) + "\n")
    print(f"wrote {out.relative_to(paths.root)}")
    for r, b in per_ratio.items():
        f = b["test"]["failure_counts"]["conformal_a10"]
        print(f"  C_f/C_p {r}: conformal a10 test failures per run {f['failures_per_run']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

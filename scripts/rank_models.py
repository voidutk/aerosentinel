"""Freeze the Phase 3 model ranking from out-of-fold validation only (never test).

Usage: ``uv run python scripts/rank_models.py``

Ranks the 14 DS02 ds10 grid configs (cap 48, W + X_s + residuals): LightGBM x {full, cruise}
and {tcn, tsmixer, transformer} x {single, multi} x {full, cruise}. The metric is the
out-of-fold per-cycle RMSE on the calibration units of the unit rotation, cycles >= 6, capped
truth, mean over seeds 0, 1, 2. It reads only ``outputs/runs/<stem>/seed_<s>/train_meta.json``
(written by training, which never opens the test split).

Each per-cycle prediction uses only that cycle's windows (plus the engine's own baseline from
cycles 1-5), so scoring every cycle of a calib unit equals scoring the last cycle (median of
its windows) of the unit's trajectory truncated at each cycle: the selection metric matches the
test protocol.

Kaggle picks (full resolution): the best config of each of the two best-ranked **neural**
families. LightGBM stays at ds10; the JSON records whether it ranks in the overall top 2.
Writes ``reports/results/ncmapss-ds02_data_model-ranking-cap48-ds10.json``.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from hydra import compose, initialize_config_dir

from aerosentinel.runs import config_hash, git_info, run_dir
from aerosentinel.utils import get_paths

NETS = ("tcn", "tsmixer", "transformer")


def grid_stems() -> list[str]:
    """The 14 ranked configs."""
    out = [f"ncmapss-ds02_lgbm_single-{s}-res-cap48-ds10" for s in ("full", "cruise")]
    for n in NETS:
        for t in ("single", "multi"):
            out += [f"ncmapss-ds02_{n}_{t}-{s}-res-cap48-ds10" for s in ("full", "cruise")]
    return out


def oof_row(stem: str) -> dict[str, Any]:
    """Mean and std over seeds of the OOF per-cycle RMSE (cycles >= 6) of one config."""
    paths = get_paths()
    with initialize_config_dir(str(paths.configs), version_base="1.3"):
        cfg = compose("config", overrides=[f"experiment={stem}"])
    h = config_hash(cfg)
    vals, shas = [], set()
    for s in cfg.seeds:
        meta = json.loads((run_dir(paths, stem, int(s)) / "train_meta.json").read_text())
        if meta["config_hash"] != h:
            raise RuntimeError(f"{stem} seed {s}: stale run (config hash differs)")
        vals.append(float(meta["oof_per_cycle_ge6_capped"]["rmse"]))
        shas.add(meta["git"]["sha"])
    v = np.array(vals)
    _, model, setting = stem.split("_", 2)
    return {
        "experiment": stem,
        "family": model,
        "task": setting.split("-")[0],
        "setting": setting.split("-")[1],
        "oof_rmse_ge6_mean": float(v.mean()),
        "oof_rmse_ge6_std": float(v.std(ddof=1)),
        "oof_rmse_ge6_per_seed": vals,
        "train_shas": sorted(shas),
    }


def main() -> int:
    """Rank and write the ranking JSON."""
    paths = get_paths()
    rows = sorted((oof_row(s) for s in grid_stems()), key=lambda r: r["oof_rmse_ge6_mean"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    best_per_family: dict[str, dict[str, Any]] = {}
    for r in rows:
        best_per_family.setdefault(r["family"], r)
    neural = [best_per_family[f] for f in best_per_family if f in NETS][:2]
    families_by_rank = list(best_per_family)
    doc = {
        "experiment": "ncmapss-ds02_data_model-ranking-cap48-ds10",
        "dataset": "ncmapss-ds02",
        "model": "data",
        "setting": "model-ranking-cap48-ds10",
        "written_by": "scripts/rank_models.py",
        "metric": "out-of-fold per-cycle RMSE on the calib unit of each of the 6 rotation "
        "folds, cycles >= 6, truth capped at 48; mean over seeds 0, 1, 2",
        "test_units_read": False,
        "rule": "rank all 14 grid configs; Kaggle full-resolution picks = best config of each "
        "of the two best-ranked neural families; LightGBM stays at ds10",
        "ranking": rows,
        "families_by_rank": families_by_rank,
        "lgbm_in_overall_top2": any(r["family"] == "lgbm" for r in rows[:2]),
        "kaggle_picks": [r["experiment"] for r in neural],
        "git": git_info(paths.root),
    }
    out = paths.results / f"{doc['experiment']}.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    for r in rows:
        print(
            f"{r['rank']:2d}  {r['oof_rmse_ge6_mean']:.3f} ± {r['oof_rmse_ge6_std']:.3f}  "
            f"{r['experiment']}"
        )
    print(f"Kaggle picks: {doc['kaggle_picks']}; LightGBM in top 2: {doc['lgbm_in_overall_top2']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

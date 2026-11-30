"""Leave-one-flight-class-out (LOFCO) generalization (SPEC §5.5 item 1), on dev units only.

The Phase 2 flight-class audit picked DS03 (every DS02 dev unit is class 3). For each flight
class k:

- **LOFCO:** hold out every dev unit of class k. The other classes' units train
  ``n_val_rotations`` models, each early-stopping on a different one of them; the held-out
  units are predicted by the mean of those models (as the official test units are).
- **In-distribution reference:** the standard unit rotation over all dev units
  (:func:`aerosentinel.data.splits.rotation_folds`), whose out-of-fold predictions cover the
  same units with models that *did* see class k in training.

The generalization gap is the per-cycle RMSE difference on the same units. Confound: LOFCO
models train on fewer units than the rotation models (reported per class). No official test
unit is read. Flight class (``Fc``) is used only to form the splits, never as an input.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.data.ncmapss_windows import channel_names
from aerosentinel.data.splits import rotation_folds
from aerosentinel.metrics import point_metrics
from aerosentinel.pipelines.ncmapss import (
    FIRST_SCORED_CYCLE,
    _start_git,
    _summary,
    channel_groups,
    fit_fold,
    fit_summary,
    is_net,
    load_meta,
    min_cycle,
    per_cycle_frame,
    predict_fold,
    run_cap,
    run_data,
    store_root,
    train_commit,
)
from aerosentinel.runs import cfg_dict, config_hash, git_info, run_dir
from aerosentinel.utils import get_paths


def unit_flight_classes(store: UnitStore) -> dict[int, int]:
    """Flight class of each unit (constant within a unit; checked)."""
    col = store.a_col("Fc")
    out = {}
    for u in store.units:
        fc = np.unique(np.asarray(store.load(u).A[:, col]))
        if len(fc) != 1:
            raise ValueError(f"unit {u} has several flight classes {fc}")
        out[u] = int(fc[0])
    return out


def lofco_splits(classes: dict[int, int], n_val_rotations: int, seed: int) -> list[dict[str, Any]]:
    """Per held-out class: the held-out units and ``n_val_rotations`` (train, val) pairs.

    Validation units are drawn without replacement from a seeded permutation of the
    training-class units, so each rotation early-stops on a different unit.
    """
    out = []
    rng = np.random.default_rng(seed)
    for k in sorted(set(classes.values())):
        held = sorted(u for u, c in classes.items() if c == k)
        pool = sorted(u for u, c in classes.items() if c != k)
        if len(pool) < 2:
            raise ValueError(f"class {k}: fewer than 2 training units")
        order = [int(x) for x in rng.permutation(pool)]
        rots = []
        for i in range(min(n_val_rotations, len(pool))):
            va = [order[i]]
            rots.append({"train_units": [u for u in pool if u not in va], "val_units": va})
        out.append({"class": k, "held_out_units": held, "rotations": rots})
    return out


def _cycle_metrics(cyc: pd.DataFrame) -> dict[str, Any] | None:
    late = cyc[cyc["cycle"] >= FIRST_SCORED_CYCLE]
    if late.empty:
        return None
    return {"n_cycles": len(late), **point_metrics(late["rul_true_capped"], late["pred"])}


def train_lofco(cfg: DictConfig) -> Path:
    """Train one seed of the LOFCO protocol and its in-distribution reference.

    Writes per-cycle predictions (``lofco_per_cycle.csv``, ``indist_per_cycle.csv``) and a
    ``train_meta.json`` with per-class metrics. Resumable at fit level.
    """
    git = _start_git(cfg)
    seed = int(cfg.seed)
    cap = run_cap(cfg)
    store = UnitStore(store_root(), str(cfg.data.subset), "dev")
    classes = unit_flight_classes(store)
    t0 = time.perf_counter()
    data = run_data(cfg, store, store.units, targets=True)
    rd = run_dir(get_paths(), str(cfg.name), seed)
    rd.mkdir(parents=True, exist_ok=True)
    fits: list[dict[str, Any]] = []
    # LOFCO
    lofco_pred = np.full(len(data.y), np.nan)
    splits = lofco_splits(classes, int(cfg.lofco.n_val_rotations), int(cfg.split_seed))
    for sp in splits:
        k = sp["class"]
        mheld = np.isin(data.unit, sp["held_out_units"])
        preds = []
        for i, r in enumerate(sp["rotations"]):
            tag = f"lofco_c{k}_r{i}"
            fs = seed * 1000 + 100 + 10 * k + i
            rec = fit_fold(cfg, data, r["train_units"], r["val_units"], seed, rd, tag, git, fs)
            fits.append({"protocol": "lofco", "class": k, **rec})
            preds.append(predict_fold(cfg, data, rd, tag, mheld)["rul"])
            print(f"[lofco] {cfg.name} seed={seed} {tag} done", flush=True)
        lofco_pred[mheld] = np.mean(preds, axis=0)
    # in-distribution reference: standard rotation, out-of-fold
    ind_pred = np.full(len(data.y), np.nan)
    for i, (tr, va, ca) in enumerate(rotation_folds(store.units, seed=int(cfg.split_seed))):
        tag = f"rot_{i}"
        rec = fit_fold(cfg, data, tr, va, seed, rd, tag, git, seed * 1000 + i)
        fits.append({"protocol": "indist", "calib_units": ca, **rec})
        mca = np.isin(data.unit, ca)
        ind_pred[mca] = predict_fold(cfg, data, rd, tag, mca)["rul"]
        print(f"[lofco] {cfg.name} seed={seed} {tag} done", flush=True)
    if np.isnan(lofco_pred).any() or np.isnan(ind_pred).any():
        raise RuntimeError("some dev windows received no held-out prediction")
    lof = per_cycle_frame(data.y, data.unit, data.cycle, lofco_pred, cap)
    ind = per_cycle_frame(data.y, data.unit, data.cycle, ind_pred, cap)
    lof.to_csv(rd / "lofco_per_cycle.csv", index=False)
    ind.to_csv(rd / "indist_per_cycle.csv", index=False)
    per_class = {}
    for sp in splits:
        held = sp["held_out_units"]
        a = _cycle_metrics(lof[lof["unit"].isin(held)])
        b = _cycle_metrics(ind[ind["unit"].isin(held)])
        per_class[str(sp["class"])] = {
            "held_out_units": held,
            "n_lofco_train_units": len(sp["rotations"][0]["train_units"]),
            "n_indist_train_units": len(store.units) - 2,
            "lofco": a,
            "indist": b,
            "gap_rmse": None if a is None or b is None else a["rmse"] - b["rmse"],
        }
    meta: dict[str, Any] = {
        "experiment": str(cfg.name),
        "seed": seed,
        "config_hash": config_hash(cfg),
        "config": cfg_dict(cfg),
        "dev_units": store.units,
        "flight_classes": {str(u): c for u, c in classes.items()},
        "splits": splits,
        "folds": fits,
        "channels": channel_names(store, channel_groups(cfg)),
        "min_cycle": min_cycle(cfg),
        "per_class": per_class,
        "lofco_all": _cycle_metrics(lof),
        "indist_all": _cycle_metrics(ind),
        "train_seconds": time.perf_counter() - t0,
        "git": git,
    }
    (rd / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[lofco] {cfg.name} seed={seed} -> {rd}")
    return rd


def evaluate_lofco(cfg: DictConfig) -> dict[str, Any]:
    """Aggregate the LOFCO seeds into ``reports/results/<name>.json`` (no test units)."""
    paths = get_paths()
    name = str(cfg.name)
    seeds = [int(s) for s in cfg.seeds]
    metas = [load_meta(cfg, s) for s in seeds]
    provenance = train_commit(metas, bool(cfg.get("allow_dirty", False)))
    classes = sorted(metas[0]["per_class"])
    per_seed = [
        {
            "seed": m["seed"],
            "per_class": m["per_class"],
            "lofco_all": m["lofco_all"],
            "indist_all": m["indist_all"],
            "fit": fit_summary([f for f in m["folds"]]),
            "train_git": m["git"],
        }
        for m in metas
    ]

    def stat(vals: list[float]) -> dict[str, float]:
        v = np.array(vals, dtype=np.float64)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}

    summary: dict[str, Any] = {
        "per_class": {
            k: {
                "held_out_units": metas[0]["per_class"][k]["held_out_units"],
                "n_lofco_train_units": metas[0]["per_class"][k]["n_lofco_train_units"],
                "n_indist_train_units": metas[0]["per_class"][k]["n_indist_train_units"],
                "lofco_rmse": stat([m["per_class"][k]["lofco"]["rmse"] for m in metas]),
                "indist_rmse": stat([m["per_class"][k]["indist"]["rmse"] for m in metas]),
                "gap_rmse": stat([m["per_class"][k]["gap_rmse"] for m in metas]),
                "n_cycles": metas[0]["per_class"][k]["lofco"]["n_cycles"],
            }
            for k in classes
        },
        "lofco_all_capped": _summary(per_seed, ["lofco_all"]),
        "indist_all_capped": _summary(per_seed, ["indist_all"]),
    }
    if is_net(cfg):
        hits = [h for s in per_seed for h in s["fit"]["hit_max_epochs"]]
        summary["share_fits_hit_max_epochs"] = float(np.mean(hits))
    dataset, model_name, setting = name.split("_", 2)
    doc: dict[str, Any] = {
        "experiment": name,
        "dataset": dataset,
        "model": model_name,
        "setting": setting,
        "written_by": "aerosentinel.evaluate (pipelines.lofco)",
        "protocol": {
            "lofco": "per flight class k: train on the other classes' dev units "
            f"({cfg.lofco.n_val_rotations} models, each early-stopping on a different one of "
            "them), predict class k's dev units with the mean of those models",
            "indist": "standard unit rotation over all dev units (out-of-fold), same units",
            "metric": "per-cycle RMSE, cycles >= 6, capped truth; gap = lofco - indist",
            "confound": "LOFCO models train on fewer units than the rotation models",
            "test_units": "none read",
            "std": "sample std over seeds (ddof=1)",
        },
        "config_hash": config_hash(cfg),
        "config": cfg_dict(cfg),
        "train_commit": provenance,
        "git": git_info(paths.root),
        "seeds": seeds,
        "flight_classes": metas[0]["flight_classes"],
        "summary": summary,
        "per_seed": per_seed,
    }
    doc["config"].pop("seed", None)
    paths.results.mkdir(parents=True, exist_ok=True)
    out = paths.results / f"{name}.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[evaluate] {name}: LOFCO per-class RMSE written -> {out}")
    return doc

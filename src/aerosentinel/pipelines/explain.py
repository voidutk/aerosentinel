"""DS02 sensor attributions (SPEC §8) for the Phase 3 models: TreeSHAP and integrated gradients.

Both run on saved Phase 3 checkpoints (nothing is trained): the rank-1 LightGBM
(``ncmapss-ds02_lgbm_single-full-res-cap48-ds10``) and the TCN multi-task pick
(``ncmapss-ds02_tcn_multi-full-res-cap48-ds10``). Test units 11, 14, 15 use every fold model of
a seed (attributions averaged, as the prediction is); dev units use the fold model whose
calibration unit they are (out of fold). Results: per unit, the share of each residual sensor
in the residual-channel attribution, per component, and the H18 check. Opens the DS02 test
split, so it runs only after the committed pre-registration check.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.data.ncmapss_windows import WindowSource
from aerosentinel.explain.attributions import (
    SENSOR_COMPONENT,
    TURBINE_SECTION,
    channel_group,
    component_shares,
    integrated_gradients,
    per_unit_magnitude,
    residual_sensor_shares,
    shap_channel_contributions,
    shares,
    turbine_hypothesis,
)
from aerosentinel.pipelines.conformal import _clean, check_preregistered
from aerosentinel.pipelines.ncmapss import (
    build_index,
    channel_groups,
    features_from_index,
    load_net,
    store_root,
)
from aerosentinel.runs import git_info, run_dir
from aerosentinel.utils import get_paths

LGBM_SOURCE = "ncmapss-ds02_lgbm_single-full-res-cap48-ds10"
TCN_SOURCE = "ncmapss-ds02_tcn_multi-full-res-cap48-ds10"
F64 = NDArray[np.float64]


def subsample_per_cycle(unit: Any, cycle: Any, k: int) -> NDArray[np.int64]:
    """Up to ``k`` evenly spaced windows of every (unit, cycle), in index order."""
    keys = np.stack([np.asarray(unit), np.asarray(cycle)], axis=1)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = []
    for g in range(inv.max() + 1):
        idx = np.flatnonzero(inv == g)
        pick = np.unique(np.linspace(0, len(idx) - 1, min(k, len(idx))).round().astype(int))
        out.append(idx[pick])
    return np.sort(np.concatenate(out)).astype(np.int64)


def _source(name: str, seed: int) -> tuple[Path, dict[str, Any], DictConfig]:
    rd = run_dir(get_paths(), name, seed)
    meta: dict[str, Any] = json.loads((rd / "train_meta.json").read_text())
    cfg = OmegaConf.create(meta["config"])
    assert isinstance(cfg, DictConfig)
    return rd, meta, cfg


def _summarize(
    per_seed: list[pd.DataFrame], w_names: list[str], with_groups: bool
) -> dict[str, Any]:
    """Mean and std over seeds of the per-unit residual-sensor shares, plus component shares,
    group shares (W / X_s / residuals) and the H18 check on the seed-mean shares."""
    sens = [residual_sensor_shares(m) for m in per_seed]
    mean = sum(sens) / len(sens)
    std = np.sqrt(sum((s - mean) ** 2 for s in sens) / max(1, len(sens) - 1))
    assert isinstance(mean, pd.DataFrame) and isinstance(std, pd.DataFrame)
    all_units = mean.mean(axis=0)
    out: dict[str, Any] = {
        "residual_sensor_shares": {
            str(u): {s: {"mean": float(mean.loc[u, s]), "std": float(std.loc[u, s])} for s in mean}
            for u in mean.index
        },
        "residual_sensor_shares_all_units": {s: float(all_units[s]) for s in all_units.index},
        "component_shares": {
            str(u): {c: float(v) for c, v in row.items()}
            for u, row in component_shares(mean).iterrows()
        },
        "h18": turbine_hypothesis(mean),
    }
    if with_groups:
        grp = []
        for m in per_seed:
            sh = shares(m)
            g = sh.T.groupby(lambda c: channel_group(str(c), w_names)).sum().T
            grp.append(g)
        gm = sum(grp) / len(grp)
        assert isinstance(gm, pd.DataFrame)
        out["group_shares"] = {
            str(u): {c: float(v) for c, v in row.items()} for u, row in gm.iterrows()
        }
    return out


def _run(
    name: str,
    seeds: list[int],
    attribute: Callable[[Path, dict[str, Any], DictConfig, UnitStore, list[int] | None], F64],
    channels_of: Callable[[DictConfig, UnitStore], list[str]],
    keys: Callable[[DictConfig, UnitStore], tuple[NDArray[np.int64], NDArray[np.int64]]],
    with_groups: bool,
) -> dict[str, Any]:
    """Shared driver: per seed, test units (fold-mean signed attribution) and dev units
    (each from its out-of-fold model), aggregated per unit."""
    out: dict[str, Any] = {"test": [], "dev_oof": []}
    w_names: list[str] = []
    for seed in seeds:
        rd, meta, cfg = _source(name, seed)
        ds = str(cfg.data.subset)
        test = UnitStore(store_root(), ds, "test", allow_test=True)
        dev = UnitStore(store_root(), ds, "dev")
        w_names = list(dev.var_names["W"])
        chans = channels_of(cfg, dev)
        tu, tc = keys(cfg, test)
        attrs = [attribute(rd, f, cfg, test, None) for f in meta["folds"]]
        out["test"].append(per_unit_magnitude(np.mean(attrs, axis=0), tu, tc, chans))
        du, dc = keys(cfg, dev)
        dev_attr = np.full((len(du), len(chans)), np.nan)
        for f in meta["folds"]:
            m = np.isin(du, f["calib_units"])
            dev_attr[m] = attribute(rd, f, cfg, dev, [int(u) for u in f["calib_units"]])
        if np.isnan(dev_attr).any():
            raise RuntimeError("some dev windows have no out-of-fold attribution")
        out["dev_oof"].append(per_unit_magnitude(dev_attr, du, dc, chans))
        print(f"[explain] {name} seed={seed} done", flush=True)
    return {split: _summarize(v, w_names, with_groups) for split, v in out.items()}


def lgbm_shap(seeds: list[int]) -> dict[str, Any]:
    """TreeSHAP of the Phase 3 rank-1 LightGBM, every window of every unit."""
    cache: dict[tuple[str, str], Any] = {}

    def feats(cfg: DictConfig, store: UnitStore, units: list[int] | None) -> Any:
        key = (store.split, str(units))
        if key not in cache:
            us = store.units if units is None else units
            cache[key] = features_from_index(cfg, store, build_index(cfg, store, us))
        return cache[key]

    def attribute(
        rd: Path, f: dict[str, Any], cfg: DictConfig, store: UnitStore, units: list[int] | None
    ) -> F64:
        fe = feats(cfg, store, units)
        booster = lgb.Booster(model_file=str(rd / f"{f['tag']}.txt"))
        return shap_channel_contributions(booster, fe.x, fe.names)[0]

    def channels_of(cfg: DictConfig, store: UnitStore) -> list[str]:
        fe = feats(cfg, store, None)
        return list(dict.fromkeys(n.split("__", 1)[0] for n in fe.names))

    def keys(cfg: DictConfig, store: UnitStore) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        fe = feats(cfg, store, None)
        return fe.unit, fe.cycle

    return _run(LGBM_SOURCE, seeds, attribute, channels_of, keys, with_groups=True)


def tcn_ig(seeds: list[int], windows_per_cycle: int, n_steps: int) -> dict[str, Any]:
    """Integrated gradients of the Phase 3 TCN on the residual channels.

    Up to ``windows_per_cycle`` evenly spaced windows per cycle (the per-cycle median of
    attributions needs only a few), ``n_steps`` Gauss-Legendre steps.
    """
    cache: dict[tuple[str, str], tuple[WindowSource, NDArray[np.int64]]] = {}
    gaps: list[float] = []

    def source(cfg: DictConfig, store: UnitStore, units: list[int] | None) -> Any:
        key = (store.split, str(units))
        if key not in cache:
            idx = build_index(cfg, store, store.units)
            src = WindowSource(store, idx, channel_groups(cfg))
            keep = subsample_per_cycle(idx.unit, idx.cycle, windows_per_cycle)
            sel = np.zeros(len(src), dtype=bool)
            sel[keep] = True
            if units is not None:
                sel &= np.isin(idx.unit, units)
            cache[key] = (src.subset(sel), np.flatnonzero(sel))
        return cache[key]

    def attribute(
        rd: Path, f: dict[str, Any], cfg: DictConfig, store: UnitStore, units: list[int] | None
    ) -> F64:
        src, _ = source(cfg, store, units)
        net = load_net(rd, f["tag"])
        res = [i for i, c in enumerate(src.channels) if c.startswith("r_")]
        x = src.gather(np.arange(len(src)))
        a, gap = integrated_gradients(net, x, res, n_steps=n_steps)
        scale = float(cfg.data.cap)  # net output is RUL / cap
        gaps.append(float(np.max(np.abs(gap)) * scale))
        return a * scale

    def channels_of(cfg: DictConfig, store: UnitStore) -> list[str]:
        src, _ = source(cfg, store, None)
        return [c for c in src.channels if c.startswith("r_")]

    def keys(cfg: DictConfig, store: UnitStore) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        src, _ = source(cfg, store, None)
        return src.unit, src.cycle

    out = _run(TCN_SOURCE, seeds, attribute, channels_of, keys, with_groups=False)
    out["completeness_max_abs_gap_cycles"] = max(gaps) if gaps else None
    return out


def run_ds02_attributions(
    cfg_like: DictConfig, seeds: list[int], windows_per_cycle: int = 8, n_steps: int = 32
) -> list[Path]:
    """Write ``ncmapss-ds02_lgbm_shap-attr.json`` and ``ncmapss-ds02_tcn_ig-attr.json``."""
    prov = check_preregistered(cfg_like)
    paths = get_paths()
    written = []
    common = {
        "dataset": "ncmapss-ds02",
        "seeds": seeds,
        "sensor_component": SENSOR_COMPONENT,
        "turbine_section": list(TURBINE_SECTION),
        "aggregation": "signed attribution per window and channel (summed over statistics or "
        "time steps), averaged over the seed's fold models on test units (out-of-fold model on "
        "dev units); then |.|, per-cycle median over the cycle's windows, per-unit mean over "
        "cycles; shares among the 14 residual channels; mean and std over seeds",
        "h18_rule": "for every test unit the top residual sensor is T48, T50 or P50 and the "
        "turbine group's share exceeds 3/14",
        **prov,
        "git": git_info(paths.root),
    }
    for stem, model, method, fn in (
        ("ncmapss-ds02_lgbm_shap-attr", "lgbm", "TreeSHAP (LightGBM pred_contrib)", None),
        ("ncmapss-ds02_tcn_ig-attr", "tcn", "integrated gradients (captum)", "ig"),
    ):
        if fn is None:
            body = lgbm_shap(seeds)
            src = LGBM_SOURCE
            extra: dict[str, Any] = {"windows": "every window"}
        else:
            body = tcn_ig(seeds, windows_per_cycle, n_steps)
            src = TCN_SOURCE
            extra = {
                "windows": f"up to {windows_per_cycle} evenly spaced windows per cycle",
                "n_steps": n_steps,
                "baseline": "the same window with the 14 residual channels set to 0 (the "
                "engine's healthy baseline); W and raw X_s get no attribution",
            }
        doc = {
            "experiment": stem,
            "model": model,
            "setting": stem.split("_", 2)[2],
            "written_by": "scripts/run_conformal.py --stage explain (pipelines.explain)",
            "source_experiment": src,
            "source_train_shas": sorted(
                {str(_source(src, s)[1].get("git", {}).get("sha") or "") for s in seeds}
            ),
            "method": method,
            **extra,
            **common,
            **body,
        }
        out = paths.results / f"{stem}.json"
        out.write_text(json.dumps(_clean(doc), indent=2) + "\n")
        written.append(out)
        h = doc["test"]["h18"]
        print(f"[explain] {stem}: H18 holds for every test unit: {h['holds_for_every_unit']}")
    return written

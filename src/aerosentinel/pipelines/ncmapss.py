"""N-CMAPSS pipeline: unit-rotation training (LightGBM and nets) and final test evaluation.

Protocol (SPEC §1.3):

- Inputs are W + X_s, plus the healthy-baseline residuals when ``data.residuals`` is true.
  Models train and are scored from ``min_cycle``: 6 for residual models (cycles 1-5 are
  in-sample for the baseline), 1 otherwise unless ``data.min_cycle`` says so (the "nores6"
  control trains W + X_s from cycle 6). Every result also reports a "cycles >= 6" block so
  runs compare like for like.
- Splits are by unit. The dev units rotate through ``rotation_folds``: per fold 4 train /
  1 val (early stopping) / 1 calib unit. The calib unit's predictions are out-of-fold, and
  every dev unit is a calib unit exactly once. Official test units are read only by
  :func:`evaluate_ncmapss`; the test prediction is the mean of the fold models.
- One ``data.stride`` serves every split. Windows never cross a (unit, cycle) boundary or a
  cruise-run edge. Per-cycle prediction = median of the cycle's window predictions; per-cycle
  metrics are primary, per-window secondary. Targets are capped at ``data.cap``; truth is
  reported capped (primary) and uncapped.
- Provenance: git is recorded at process start and training refuses a dirty tree (code or
  configs) unless ``allow_dirty`` (tests only). Each fold writes its model and a
  ``<tag>.done.json`` atomically, so an interrupted seed resumes at fold level.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from aerosentinel.data.masks import CruiseMaskParams
from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.data.ncmapss_windows import (
    WindowSource,
    channel_names,
    iter_batches,
    window_index,
)
from aerosentinel.data.splits import rotation_folds
from aerosentinel.data.windows import FlightWindowIndex, aggregate_per_cycle
from aerosentinel.metrics import point_metrics
from aerosentinel.models.heads import NET_NAMES, RULNet, build_net, n_params
from aerosentinel.models.lgbm import feature_names, train_booster, window_features
from aerosentinel.models.net_trainer import (
    MultiTask,
    NetTrainConfig,
    ThetaScaler,
    fit_net,
    predict_source,
)
from aerosentinel.runs import (
    COMPUTE_PATHS,
    cfg_dict,
    config_hash,
    git_info,
    require_clean,
    run_dir,
)
from aerosentinel.utils import get_paths

#: Cycles 1..BASELINE_CYCLES are in-sample for the residual baseline.
FIRST_SCORED_CYCLE = 6
F32 = NDArray[np.float32]
FOLD_FORMAT = 1  # bump if the per-fold artifact layout changes (part of the done marker)


def store_root() -> Path:
    """``data/processed/ncmapss`` of the current project root."""
    return get_paths().data_processed / "ncmapss"


def channel_groups(cfg: DictConfig) -> list[str]:
    """Input channel groups of the run: W, X_s (+ residuals)."""
    return ["W", "X_s", "residuals"] if bool(cfg.data.residuals) else ["W", "X_s"]


def min_cycle(cfg: DictConfig) -> int:
    """First cycle a model trains on and is scored on.

    ``data.min_cycle`` if set; else 6 with residual channels and 1 without.
    """
    explicit = cfg.data.get("min_cycle")
    if explicit is not None:
        if bool(cfg.data.residuals) and int(explicit) < FIRST_SCORED_CYCLE:
            raise ValueError("residual models cannot train or score before cycle 6")
        return int(explicit)
    return FIRST_SCORED_CYCLE if bool(cfg.data.residuals) else 1


def mask_params(cfg: DictConfig) -> CruiseMaskParams:
    """Cruise-mask parameters from the data config."""
    return CruiseMaskParams(**dict(cfg.data.mask))


def is_net(cfg: DictConfig) -> bool:
    """True for the neural models (TCN, TSMixer, Transformer)."""
    return str(cfg.model.name) in NET_NAMES


def is_multitask(cfg: DictConfig) -> bool:
    """True for multi-task nets (hs + theta auxiliary heads)."""
    return is_net(cfg) and bool(cfg.model.multitask.enabled)


def build_index(
    cfg: DictConfig, store: UnitStore, units: list[int], setting: str | None = None
) -> FlightWindowIndex:
    """Window index of ``units`` with the run's T, stride, downsample, mask and min cycle."""
    d = cfg.data
    return window_index(
        store,
        units,
        str(d.setting) if setting is None else setting,
        mask_params(cfg),
        window=int(d.window),
        stride=int(d.stride),
        downsample=int(d.downsample_factor),
        min_cycle=min_cycle(cfg),
        cache_dir=store_root() / str(store.dataset) / "index",
    )


@dataclass
class Features:
    """Engineered window features with their keys and raw (uncapped) end labels."""

    x: F32
    y: F32
    unit: NDArray[np.int64]
    cycle: NDArray[np.int64]
    names: list[str]


def features_from_index(cfg: DictConfig, store: UnitStore, idx: FlightWindowIndex) -> Features:
    """LightGBM window features of every window of ``idx``, in index order."""
    groups = channel_groups(cfg)
    xs, ys, us, cs = [], [], [], []
    for b in iter_batches(store, idx, groups, batch_size=2048):
        xs.append(window_features(b.x))
        ys.append(b.y)
        us.append(b.unit)
        cs.append(b.cycle)
    names = feature_names(channel_names(store, groups), regime=False)
    if not xs:
        e = np.zeros(0, dtype=np.int64)
        return Features(np.zeros((0, len(names)), np.float32), np.zeros(0, np.float32), e, e, names)
    return Features(
        np.concatenate(xs), np.concatenate(ys), np.concatenate(us), np.concatenate(cs), names
    )


def build_features(cfg: DictConfig, store: UnitStore, units: list[int]) -> Features:
    """Window index over ``units`` -> LightGBM window features, gathered batch by batch."""
    return features_from_index(cfg, store, build_index(cfg, store, units))


def cap_labels(y: NDArray[Any], cap: int | None) -> F32:
    """Piecewise-linear cap: ``min(y, cap)`` (no-op for ``cap=None``)."""
    yy = np.asarray(y, dtype=np.float32)
    return yy if cap is None else np.minimum(yy, np.float32(cap))


def run_cap(cfg: DictConfig) -> int | None:
    """The run's RUL cap (None = uncapped)."""
    return None if cfg.data.cap is None else int(cfg.data.cap)


def cruise_scorable_cycles(cfg: DictConfig, store: UnitStore) -> pd.DataFrame:
    """``(unit, cycle)`` pairs a ``cruise_only`` run with this config would score.

    Same window length, stride, downsample, mask and first scored cycle as ``cfg``; only
    the setting is forced to ``cruise_only``. Built from the window index alone (altitude
    and flight boundaries), so no labels are read. Used to score full-flight models on
    exactly the cycles cruise-only models can score (like-for-like flight-stage comparison).
    """
    idx = build_index(cfg, store, store.units, setting="cruise_only")
    if len(idx.unit) == 0:
        return pd.DataFrame({"unit": [], "cycle": []}, dtype=np.int64)
    uc = np.unique(np.stack([idx.unit, idx.cycle], axis=1), axis=0)
    return pd.DataFrame({"unit": uc[:, 0], "cycle": uc[:, 1]})


def per_cycle_frame(
    y: NDArray[Any], unit: NDArray[Any], cycle: NDArray[Any], pred: NDArray[Any], cap: int | None
) -> pd.DataFrame:
    """Per-cycle prediction (median over the cycle's windows) and truth."""
    u, c, p = aggregate_per_cycle(np.asarray(pred, np.float64), unit, cycle)
    _, _, yy = aggregate_per_cycle(np.asarray(y, np.float64), unit, cycle)
    _, counts = np.unique(np.stack([unit, cycle], axis=1), axis=0, return_counts=True)
    return pd.DataFrame(
        {
            "unit": u,
            "cycle": c,
            "n_windows": counts,
            "rul_true": yy,
            "rul_true_capped": cap_labels(yy, cap).astype(np.float64),
            "pred": p,
        }
    )


# --- data for one family -------------------------------------------------------------------


@dataclass
class RunData:
    """All windows of some units for one model family, in index order.

    ``feats`` for LightGBM, ``src`` (on-the-fly windows, plus hs/theta targets on dev) for
    nets. ``y``, ``unit`` and ``cycle`` align with the index either way.
    """

    idx: FlightWindowIndex
    feats: Features | None
    src: WindowSource | None

    @property
    def y(self) -> F32:
        """Raw RUL at each window end."""
        if self.feats is not None:
            return self.feats.y
        assert self.src is not None
        return self.src.y

    @property
    def unit(self) -> NDArray[np.int64]:
        """Unit of each window."""
        return self.idx.unit

    @property
    def cycle(self) -> NDArray[np.int64]:
        """Cycle of each window."""
        return self.idx.cycle

    def input_names(self) -> list[str]:
        """Model input names (features for LightGBM, channels for nets)."""
        if self.feats is not None:
            return self.feats.names
        assert self.src is not None
        return list(self.src.channels)


def run_data(cfg: DictConfig, store: UnitStore, units: list[int], *, targets: bool) -> RunData:
    """Index + family-specific data; ``targets`` loads hs/theta for multi-task training."""
    idx = build_index(cfg, store, units)
    if not is_net(cfg):
        return RunData(idx, features_from_index(cfg, store, idx), None)
    want = ("hs", "theta") if targets and is_multitask(cfg) else ()
    return RunData(idx, None, WindowSource(store, idx, channel_groups(cfg), targets=want))


# --- one fold: fit, save, resume, predict ----------------------------------------------------


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _done_path(rd: Path, tag: str) -> Path:
    return rd / f"{tag}.done.json"


def fold_done(rd: Path, tag: str, chash: str) -> dict[str, Any] | None:
    """The fold's done record if it finished with this config hash, else None."""
    p = _done_path(rd, tag)
    if not p.is_file():
        return None
    rec: dict[str, Any] = json.loads(p.read_text())
    if rec.get("config_hash") != chash or rec.get("fold_format") != FOLD_FORMAT:
        return None
    return rec


def net_arch(cfg: DictConfig) -> dict[str, Any]:
    """Architecture kwargs as plain Python (JSON-serializable) values."""
    arch = OmegaConf.to_container(cfg.model.arch, resolve=True)
    assert isinstance(arch, dict)
    return {str(k): v for k, v in arch.items()}


def net_train_config(cfg: DictConfig) -> NetTrainConfig:
    """Training budget of a net run."""
    return NetTrainConfig(**dict(cfg.model.train))


def multitask_config(cfg: DictConfig) -> MultiTask:
    """Multi-task switch and lambdas of a net run."""
    return MultiTask(**dict(cfg.model.multitask))


def fit_fold(
    cfg: DictConfig,
    data: RunData,
    train_units: list[int],
    val_units: list[int],
    seed: int,
    rd: Path,
    tag: str,
    git: dict[str, Any],
    fold_seed: int,
) -> dict[str, Any]:
    """Fit one model on ``train_units`` (early stopping on ``val_units``) unless already done.

    ``fold_seed`` seeds the net initialization and batch order (LightGBM uses ``seed``).
    Saves ``<tag>.txt`` (LightGBM) or ``<tag>.pt`` + ``<tag>.json`` (nets), then the done
    record ``<tag>.done.json`` (written last, atomically). Returns the done record.
    """
    chash = config_hash(cfg)
    rec = fold_done(rd, tag, chash)
    if rec is not None:
        return rec
    cap = run_cap(cfg)
    mtr, mva = np.isin(data.unit, train_units), np.isin(data.unit, val_units)
    t0 = time.perf_counter()
    info: dict[str, Any]
    if data.feats is not None:
        f = data.feats
        y = cap_labels(f.y, cap)
        booster = train_booster(
            f.x[mtr],
            y[mtr],
            f.x[mva],
            y[mva],
            f.names,
            dict(cfg.model.params),
            seed,  # as in Phase 2, so the retrain reproduces it
            int(cfg.model.early_stopping_rounds),
        )
        booster.save_model(str(rd / f"{tag}.txt"), num_iteration=booster.best_iteration)
        dump = booster.dump_model(num_iteration=booster.best_iteration)
        info = {
            "best_iteration": int(booster.best_iteration),
            "n_params": int(sum(t["num_leaves"] for t in dump["tree_info"])),
        }
    else:
        assert data.src is not None
        if cap is None:
            raise ValueError("nets need a RUL cap (target scale)")
        train, val = data.src.subset(mtr), data.src.subset(mva)
        mean, std = train.channel_stats(seed=seed)
        mt = multitask_config(cfg)
        scaler = ThetaScaler.fit(train.theta) if mt.enabled and train.theta is not None else None
        n_theta = 0 if scaler is None else len(scaler.keep)
        torch.manual_seed(fold_seed)
        net = build_net(
            str(cfg.model.name),
            net_arch(cfg),
            mean,
            std,
            int(cfg.data.window),
            mt.enabled,
            n_theta,
        )
        fit = fit_net(net, train, val, float(cap), net_train_config(cfg), mt, fold_seed, scaler)
        torch.save(net.state_dict(), rd / f"{tag}.pt")
        net_meta = {
            "model": str(cfg.model.name),
            "arch": net_arch(cfg),
            "channels": list(train.channels),
            "window": int(cfg.data.window),
            "multitask": mt.enabled,
            "n_theta": n_theta,
            "theta_targets": [train.theta_names[i] for i in scaler.keep] if scaler else [],
            "cap": cap,
        }
        (rd / f"{tag}.json").write_text(json.dumps(net_meta, indent=2))
        info = {**fit, "n_params": n_params(net), "theta_targets": net_meta["theta_targets"]}
    rec = {
        "tag": tag,
        "fold_format": FOLD_FORMAT,
        "config_hash": chash,
        "train_units": [int(u) for u in train_units],
        "val_units": [int(u) for u in val_units],
        "n_train_windows": int(mtr.sum()),
        "n_val_windows": int(mva.sum()),
        "fit_seconds": time.perf_counter() - t0,
        "git": git,
        **info,
    }
    _atomic_write_text(_done_path(rd, tag), json.dumps(rec, indent=2))
    return rec


def load_net(rd: Path, tag: str) -> RULNet:
    """Rebuild a fold net saved by :func:`fit_fold`."""
    meta = json.loads((rd / f"{tag}.json").read_text())
    c = len(meta["channels"])
    net = build_net(
        meta["model"],
        meta["arch"],
        np.zeros(c, np.float32),
        np.ones(c, np.float32),
        int(meta["window"]),
        bool(meta["multitask"]),
        int(meta["n_theta"]),
    )
    net.load_state_dict(torch.load(rd / f"{tag}.pt", weights_only=True))
    net.eval()
    return net


def predict_fold(
    cfg: DictConfig, data: RunData, rd: Path, tag: str, mask: NDArray[np.bool_] | None = None
) -> dict[str, F32]:
    """Window predictions of a saved fold model on ``data`` (optionally a masked subset)."""
    if data.feats is not None:
        booster = lgb.Booster(model_file=str(rd / f"{tag}.txt"))
        x = data.feats.x if mask is None else data.feats.x[mask]
        return {"rul": np.asarray(booster.predict(x), dtype=np.float32)}
    assert data.src is not None
    src = data.src if mask is None else data.src.subset(mask)
    cap = run_cap(cfg)
    assert cap is not None
    net = load_net(rd, tag)
    return predict_source(net, src, float(cap), int(cfg.model.train.eval_batch_size))


# --- training ------------------------------------------------------------------------------


def _start_git(cfg: DictConfig) -> dict[str, Any]:
    """Git state at process start; refuse dirty code unless ``allow_dirty``."""
    git = git_info(get_paths().root)
    allow = bool(cfg.get("allow_dirty", False))
    require_clean(git, allow)
    return {**git, "allow_dirty": allow}


def train_ncmapss(cfg: DictConfig) -> Path:
    """Train one seed over the unit rotation; save fold models + OOF predictions.

    Never reads official test units. Resumable: folds with a matching done record are
    reused, not retrained.

    Returns
    -------
    pathlib.Path
        The run directory.
    """
    git = _start_git(cfg)
    seed = int(cfg.seed)
    cap = run_cap(cfg)
    store = UnitStore(store_root(), str(cfg.data.subset), "dev")
    t0 = time.perf_counter()
    data = run_data(cfg, store, store.units, targets=True)
    folds = rotation_folds(store.units, seed=int(cfg.split_seed))
    rd = run_dir(get_paths(), str(cfg.name), seed)
    rd.mkdir(parents=True, exist_ok=True)
    oof = np.full(len(data.y), np.nan, dtype=np.float64)
    oof_hs = np.full(len(data.y), np.nan, dtype=np.float64)
    fold_info = []
    for i, (tr, va, ca) in enumerate(folds):
        tag = f"fold_{i}"
        rec = fit_fold(cfg, data, tr, va, seed, rd, tag, git, fold_seed=seed * 1000 + i)
        mca = np.isin(data.unit, ca)
        if not np.isnan(oof[mca]).all():
            raise RuntimeError(f"calib units {ca} were already predicted by another fold")
        pred = predict_fold(cfg, data, rd, tag, mca)
        oof[mca] = pred["rul"]
        if "hs_prob" in pred:
            oof_hs[mca] = pred["hs_prob"]
        fold_info.append({"fold": i, "calib_units": ca, **rec})
        print(f"[train] {cfg.name} seed={seed} {tag} done ({rec['fit_seconds']:.0f}s)", flush=True)
    if np.isnan(oof).any():
        raise RuntimeError("some dev windows received no out-of-fold prediction")
    oof_fold = np.full(len(data.y), -1, dtype=np.int64)
    for f in fold_info:
        oof_fold[np.isin(data.unit, f["calib_units"])] = f["fold"]
    np.savez(
        rd / "oof_per_window.npz",
        unit=data.unit,
        cycle=data.cycle,
        start=data.idx.start,
        y=data.y,
        pred=oof,
        hs_prob=oof_hs,
        fold=oof_fold,
    )
    cyc = per_cycle_frame(data.y, data.unit, data.cycle, oof, cap)
    cyc.to_csv(rd / "oof_per_cycle.csv", index=False)
    late = cyc[cyc["cycle"] >= FIRST_SCORED_CYCLE]
    meta: dict[str, Any] = {
        "experiment": str(cfg.name),
        "seed": seed,
        "config_hash": config_hash(cfg),
        "config": cfg_dict(cfg),
        "dev_units": store.units,
        "folds": fold_info,
        "input_names": data.input_names(),
        "channels": channel_names(store, channel_groups(cfg)),
        "min_cycle": min_cycle(cfg),
        "n_dev_windows": len(data.y),
        "oof_per_cycle_capped": point_metrics(cyc["rul_true_capped"], cyc["pred"]),
        "oof_per_cycle_ge6_capped": point_metrics(late["rul_true_capped"], late["pred"]),
        "oof_per_window_capped": point_metrics(cap_labels(data.y, cap), oof),
        "n_oof_cycles": len(cyc),
        "n_params": _n_params(fold_info),
        "train_seconds": time.perf_counter() - t0,
        "git": git,
    }
    (rd / "train_meta.json").write_text(json.dumps(meta, indent=2))
    r = meta["oof_per_cycle_ge6_capped"]["rmse"]
    print(f"[train] {cfg.name} seed={seed} OOF per-cycle RMSE >=6 (capped) {r:.3f} -> {rd}")
    return rd


def _n_params(fold_info: list[dict[str, Any]]) -> int:
    """Nets: parameters of one fold model. LightGBM: leaves summed over the fold models."""
    vals = [int(f["n_params"]) for f in fold_info]
    return vals[0] if "epochs_run" in fold_info[0] else sum(vals)


def fit_summary(fold_info: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-fold budget use: epochs (nets) or boosting rounds (LightGBM)."""
    if "epochs_run" in fold_info[0]:
        return {
            "epochs_run": [int(f["epochs_run"]) for f in fold_info],
            "best_epoch": [int(f["best_epoch"]) for f in fold_info],
            "hit_max_epochs": [bool(f["hit_max_epochs"]) for f in fold_info],
        }
    return {"best_iterations": [int(f["best_iteration"]) for f in fold_info]}


# --- evaluation ----------------------------------------------------------------------------


class StaleRunError(RuntimeError):
    """A saved run was trained with a different config than the one being evaluated."""


class ProvenanceError(RuntimeError):
    """Seeds or folds of a run were trained from different or uncommitted code."""


def _compute_equivalent(root: Path, shas: list[str]) -> bool:
    """True if every commit has the same content under :data:`COMPUTE_PATHS`."""
    for s in shas[1:]:
        r = subprocess.run(
            ["git", "diff", "--quiet", shas[0], s, "--", *COMPUTE_PATHS],
            cwd=root,
            capture_output=True,
        )
        if r.returncode != 0:
            return False
    return True


def train_commit(metas: list[dict[str, Any]], allow_dirty: bool) -> dict[str, Any]:
    """The commit(s) every fold of every seed was trained from, checked for consistency.

    Raises
    ------
    ProvenanceError
        If any fold was trained from a dirty tree, or the commits differ in compute paths,
        unless ``allow_dirty``.
    """
    gits = [f["git"] for m in metas for f in m["folds"]] + [m["git"] for m in metas]
    shas = sorted({g.get("sha") or "" for g in gits})
    dirty = any(g.get("dirty") for g in gits)
    equivalent = "" not in shas and _compute_equivalent(get_paths().root, shas)
    rec = {"shas": shas, "dirty": dirty, "compute_equivalent": equivalent}
    if not allow_dirty and (dirty or not equivalent):
        raise ProvenanceError(f"inconsistent training provenance: {rec}")
    return rec


def _summary(per_seed: list[dict[str, Any]], path: list[str]) -> dict[str, Any] | None:
    """Mean and sample std (ddof=1) of the metric dict found at ``path`` in each seed."""
    vals = []
    for s in per_seed:
        d: Any = s
        for k in path:
            d = d[k]
        vals.append(d)
    if any(v is None for v in vals):
        return None
    out = {}
    for m in vals[0]:
        v = np.array([x[m] for x in vals], dtype=np.float64)
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    return out


def _metric_block(df: pd.DataFrame) -> dict[str, Any] | None:
    if df.empty:
        return None
    return {
        "n_cycles": len(df),
        "capped": point_metrics(df["rul_true_capped"], df["pred"]),
        "uncapped": point_metrics(df["rul_true"], df["pred"]),
    }


def _excluded_cycles(store: UnitStore, cyc: pd.DataFrame, first: int) -> dict[str, Any]:
    """Cycles of the evaluated units without a valid window, per unit and in total."""
    per_unit: dict[str, Any] = {}
    for u in store.units:
        fl = np.load(store.unit_dir(u) / "flights.npy")
        eligible = set(int(c) for c in fl[:, 0] if c >= first)
        scored = set(cyc.loc[cyc["unit"] == u, "cycle"].astype(int))
        per_unit[str(u)] = {
            "n_cycles": int(len(fl)),
            "n_before_first_scored_cycle": int((fl[:, 0] < first).sum()),
            "n_without_window": len(eligible - scored),
            "n_scored": len(scored),
        }
    tot = {k: sum(v[k] for v in per_unit.values()) for k in next(iter(per_unit.values()))}
    return {"total": tot, "per_unit": per_unit}


def load_meta(cfg: DictConfig, seed: int) -> dict[str, Any]:
    """A seed's ``train_meta.json``, refusing a stale config hash."""
    rd = run_dir(get_paths(), str(cfg.name), seed)
    meta: dict[str, Any] = json.loads((rd / "train_meta.json").read_text())
    expected = config_hash(cfg)
    if meta["config_hash"] != expected:
        raise StaleRunError(f"{rd}: trained with {meta['config_hash']}, evaluating {expected}")
    return meta


def evaluate_ncmapss(cfg: DictConfig) -> dict[str, Any]:
    """Score every seed on the official test units and write ``reports/results/<name>.json``.

    The only N-CMAPSS code path that opens the test split (``allow_test=True``).
    """
    eval_git = git_info(get_paths().root)
    paths = get_paths()
    name = str(cfg.name)
    cap = run_cap(cfg)
    expected = config_hash(cfg)
    seeds = [int(s) for s in cfg.seeds]
    metas = [load_meta(cfg, s) for s in seeds]  # stale check before touching the test split
    provenance = train_commit(metas, bool(cfg.get("allow_dirty", False)))
    test = UnitStore(store_root(), str(cfg.data.subset), "test", allow_test=True)
    data = run_data(cfg, test, test.units, targets=False)
    first = min_cycle(cfg)
    cruise_cycles = cruise_scorable_cycles(cfg, test)
    cap_y = cap_labels(data.y, cap)
    per_seed: list[dict[str, Any]] = []
    excluded: dict[str, Any] = {}
    for seed, meta in zip(seeds, metas, strict=True):
        rd = run_dir(paths, name, seed)
        preds = [predict_fold(cfg, data, rd, f["tag"])["rul"] for f in meta["folds"]]
        pred = np.mean(preds, axis=0)
        cyc = per_cycle_frame(data.y, data.unit, data.cycle, pred, cap)
        cyc.to_csv(rd / "test_per_cycle.csv", index=False)
        np.savez(
            rd / "test_per_window.npz",
            unit=data.unit,
            cycle=data.cycle,
            start=data.idx.start,
            y=data.y,
            pred=pred,
        )
        excluded = _excluded_cycles(test, cyc, first)
        late = cyc[cyc["cycle"] >= FIRST_SCORED_CYCLE]
        on_cruise = cyc.merge(cruise_cycles, on=["unit", "cycle"], how="inner")
        if len(on_cruise) != len(cruise_cycles):
            raise RuntimeError(
                f"{name}: {len(cruise_cycles) - len(on_cruise)} cruise-scorable test cycles "
                "have no prediction in this run"
            )
        per_seed.append(
            {
                "seed": seed,
                "oof_val": {
                    "per_cycle_capped": meta["oof_per_cycle_capped"],
                    "per_cycle_ge6_capped": meta["oof_per_cycle_ge6_capped"],
                    "per_window_capped": meta["oof_per_window_capped"],
                },
                "test_per_cycle": _metric_block(cyc),
                "test_per_cycle_cycles_ge6": _metric_block(late),
                "test_per_cycle_cruise_cycles": _metric_block(on_cruise),
                "test_per_window": {
                    "capped": point_metrics(cap_y, pred),
                    "uncapped": point_metrics(data.y, pred),
                },
                "test_per_unit_per_cycle": {
                    str(u): _metric_block(cyc[cyc["unit"] == u]) for u in test.units
                },
                "fit": fit_summary(meta["folds"]),
                "n_params": meta["n_params"],
                "train_seconds": meta["train_seconds"],
                "train_git": meta["git"],
            }
        )
    meta = metas[-1]
    dataset, model_name, setting = name.split("_", 2)
    summary: dict[str, Any] = {
        "oof_val_per_cycle_capped": _summary(per_seed, ["oof_val", "per_cycle_capped"]),
        "oof_val_per_cycle_ge6_capped": _summary(per_seed, ["oof_val", "per_cycle_ge6_capped"]),
        "test_per_cycle_capped": _summary(per_seed, ["test_per_cycle", "capped"]),
        "test_per_cycle_uncapped": _summary(per_seed, ["test_per_cycle", "uncapped"]),
        "test_per_cycle_ge6_capped": _summary(per_seed, ["test_per_cycle_cycles_ge6", "capped"]),
        "test_per_cycle_cruise_cycles_capped": _summary(
            per_seed, ["test_per_cycle_cruise_cycles", "capped"]
        ),
        "test_per_window_capped": _summary(per_seed, ["test_per_window", "capped"]),
        "test_per_window_uncapped": _summary(per_seed, ["test_per_window", "uncapped"]),
        "test_per_unit_per_cycle_capped": {
            str(u): _summary(per_seed, ["test_per_unit_per_cycle", str(u), "capped"])
            for u in test.units
        },
    }
    if is_net(cfg):
        hits = [h for s in per_seed for h in s["fit"]["hit_max_epochs"]]
        summary["share_fits_hit_max_epochs"] = float(np.mean(hits))
    doc: dict[str, Any] = {
        "experiment": name,
        "dataset": dataset,
        "model": model_name,
        "setting": setting,
        "written_by": "aerosentinel.evaluate (pipelines.ncmapss)",
        "protocol": {
            "inputs": channel_groups(cfg),
            "first_scored_cycle": first,
            "split": "unit-level rotation over dev units: per fold 4 train / 1 val (early "
            "stopping) / 1 calib (out-of-fold prediction); every dev unit is calib once",
            "oof_val": "per-cycle metrics on the calib unit of each fold (out-of-fold)",
            "test": "official test units; prediction = mean of the fold models' window "
            "predictions; per-cycle = median of the cycle's window predictions",
            "setting": str(cfg.data.setting),
            "windows": f"T={cfg.data.window} model samples, stride={cfg.data.stride} model "
            f"samples (same for every split), downsample={cfg.data.downsample_factor}; never "
            "crossing a (unit, cycle) boundary or a cruise-run edge",
            "truth": f"capped at {cap} (primary) and uncapped (secondary)",
            "score": "Saxena score with d = pred - true; score_mean is the N-CMAPSS convention",
            "std": "sample std over seeds (ddof=1)",
            "cruise_cycles": "test_per_cycle_cruise_cycles scores this run only on the test "
            "cycles a cruise_only run can score (like-for-like flight-stage comparison)",
        },
        "config_hash": expected,
        "config": cfg_dict(cfg),
        "train_commit": provenance,
        "git": eval_git,
        "seeds": seeds,
        "dev_units": meta.get("dev_units"),
        "test_units": test.units,
        "folds": [
            {k: f[k] for k in ("fold", "train_units", "val_units", "calib_units")}
            for f in meta["folds"]
        ],
        "channels": meta.get("channels"),
        "n_inputs": len(meta.get("input_names", [])),
        "n_dev_windows": meta.get("n_dev_windows"),
        "n_test_windows": len(data.y),
        "excluded_test_cycles": excluded,
        "cruise_scorable_test_cycles": {
            "n": len(cruise_cycles),
            "rule": "cycles a cruise_only run with the same T, stride, downsample, mask and "
            "first scored cycle has >= 1 window in; every run is also scored on exactly these",
        },
        "summary": summary,
        "per_seed": per_seed,
    }
    if is_net(cfg):
        doc["train_budget"] = asdict(net_train_config(cfg))
        doc["multitask"] = asdict(multitask_config(cfg))
    doc["config"].pop("seed", None)
    paths.results.mkdir(parents=True, exist_ok=True)
    out = paths.results / f"{name}.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")
    r = summary["test_per_cycle_ge6_capped"]["rmse"]
    print(f"[evaluate] {name}: per-cycle RMSE >=6 (capped) {r['mean']:.2f} ± {r['std']:.2f}")
    return doc

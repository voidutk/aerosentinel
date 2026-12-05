"""Phase 4 pipeline: quantile LightGBM cross-fitting and conformal intervals (SPEC §6).

Training (:func:`train_conformal`, never reads test units)
    One seed per call. Units are split into folds once (split seed, independent of the model
    seed, so seeds are paired). Each fold fits three LightGBM boosters at quantile levels
    ``(alpha_lo, 0.5, 1 - alpha_hi)`` on its training units, early-stopping on an inner set
    of its own units, and predicts its held-out units: those predictions are out of fold.

    - C-MAPSS FD002/FD004 and pooled N-CMAPSS: ``conformal.k_folds`` folds over units
      (stratified by subset when pooled); the early-stopping units are ``inner_val_frac`` of
      each fold's training units. C-MAPSS preprocessing is refit per fold on its train units.
    - DS02 (``k_folds: null``): the Phase 3 rotation (4 train / 1 early-stopping / 1 calib).

Evaluation (:func:`evaluate_conformal`, the only Phase 4 path that opens test units)
    Per seed and per total alpha in ``conformal.alpha_grid``, from saved predictions only:

    - ``cqr_unit``: CV+ CQR on one random cycle per calibration unit, ``n_draws`` draws.
    - ``cqr_split``: CV+ CQR on every calibration window's score (the naive comparison).
    - ``cqr_cycle``: CV+ CQR on every calibration cycle's score (N-CMAPSS diagnostic).
    - ``qr_uncal``: the fold-mean raw quantiles (training alpha only).
    - ``ens_uncal``: Gaussian interval from the spread of the fold models' median predictions.

    Test intervals use every fold model (CV+). Dev out-of-fold intervals, saved for Phase 5,
    use only the fold model that never saw the unit and calibrate leave-unit-out: the unit's
    own scores are dropped. Every interval is saved per cycle as parquet under
    ``outputs/runs/<stem>/seed_<s>/intervals/``.

MC dropout and the TCN ensemble (:func:`evaluate_mc_dropout`) reuse the Phase 3 TCN
checkpoints on DS02; no net is trained here.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from aerosentinel.data.cmapss import CYCLE, RUL, UNIT, add_rul, load_test, load_train
from aerosentinel.data.ncmapss import UnitStore
from aerosentinel.data.ncmapss_windows import WindowSource
from aerosentinel.data.prepare import Preprocessor, fit_preprocessor
from aerosentinel.data.splits import rotation_folds, train_val_units
from aerosentinel.data.windows import aggregate_per_cycle, last_window
from aerosentinel.metrics import point_metrics
from aerosentinel.models.lgbm import feature_names, train_booster, window_features
from aerosentinel.pipelines.ncmapss import (
    build_index,
    channel_groups,
    features_from_index,
    load_net,
    store_root,
    train_commit,
)
from aerosentinel.runs import cfg_dict, config_hash, git_info, raw_dir, require_clean, run_dir
from aerosentinel.uncertainty.conformal import (
    alpha_split,
    cluster_bootstrap_ci,
    cqr_scores,
    cv_plus_bounds,
    gaussian_interval,
    interval_metrics,
    one_cycle_per_unit,
    quantile_levels,
    split_bounds,
)
from aerosentinel.utils import get_paths

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
I64 = NDArray[np.int64]
FOLD_FORMAT = 1
#: Global unit key on pooled N-CMAPSS: ``100 * subset number + unit`` (DS03 unit 7 -> 307).
UNIT_KEY_BASE = 100
#: Searched for in README history before any Phase 4 test evaluation.
PREREG_MARKER = "Phase 4 pre-registered hypotheses"
DS02_CAVEAT = (
    "Window-level calibration on at most 6 engines. Windows from one engine are not "
    "exchangeable, so no coverage guarantee holds — illustrative only."
)
CQR_METHODS = ("cqr_unit", "cqr_split", "cqr_cycle")


# --- config helpers ------------------------------------------------------------------------


def is_cmapss(cfg: DictConfig) -> bool:
    """True for C-MAPSS experiments."""
    return str(cfg.data.family) == "cmapss"


def subsets(cfg: DictConfig) -> list[str]:
    """N-CMAPSS subsets of the run: ``data.subsets`` (pooled) or ``[data.subset]``."""
    if cfg.data.get("subsets") is not None:
        return [str(s) for s in cfg.data.subsets]
    return [str(cfg.data.subset)]


def subset_cap(cfg: DictConfig, ds: str) -> int:
    """RUL cap of one subset: ``data.caps[ds]`` when pooled, else ``data.cap``."""
    caps = cfg.data.get("caps")
    if caps is not None:
        return int(caps[ds])
    return int(cfg.data.cap)


def subset_cfg(cfg: DictConfig, ds: str) -> DictConfig:
    """The run's data settings restricted to one subset (for the shared N-CMAPSS helpers)."""
    data = OmegaConf.to_container(cfg.data, resolve=True)
    assert isinstance(data, dict)
    data.pop("subsets", None)
    data.pop("caps", None)
    data["subset"] = ds
    data["cap"] = subset_cap(cfg, ds)
    out = OmegaConf.create({"data": data, "model": {"name": "lgbm"}})
    assert isinstance(out, DictConfig)
    return out


def unit_key(ds: str, unit: int) -> int:
    """Global unit key ``100 * subset number + unit``."""
    return UNIT_KEY_BASE * int(ds[2:4]) + int(unit)


def key_subset(key: int) -> str:
    """Subset name of a global unit key."""
    return f"DS{key // UNIT_KEY_BASE:02d}"


def alphas(cfg: DictConfig) -> tuple[float, list[float]]:
    """Training (headline) alpha and the alpha grid for saved intervals."""
    c = cfg.conformal
    a = float(c.alpha)
    grid = sorted({float(x) for x in c.alpha_grid} | {a})
    return a, grid


def _clean(obj: Any) -> Any:
    """Recursively replace NaN/inf floats by None (strict JSON)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, float | np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def start_git(cfg: DictConfig) -> dict[str, Any]:
    """Git state at process start; refuse a dirty tree unless ``allow_dirty``."""
    git = git_info(get_paths().root)
    allow = bool(cfg.get("allow_dirty", False))
    require_clean(git, allow)
    return {**git, "allow_dirty": allow}


# --- folds ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    """One cross-fitting fold: fit on ``train``, early-stop on ``val``, predict ``held``."""

    train: list[int]
    val: list[int]
    held: list[int]


def stratified_unit_folds(groups: dict[str, list[int]], k: int, seed: int) -> list[list[int]]:
    """Deal each group's shuffled units round-robin over ``k`` folds (one offset across groups).

    Every unit lands in exactly one fold; each fold gets ``len(group) // k`` or one more of
    every group's units, and fold sizes differ by at most one overall.
    """
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    offset = 0
    for g in sorted(groups):
        perm = rng.permutation(np.array(sorted(groups[g]), dtype=np.int64))
        for i, u in enumerate(perm):
            folds[(offset + i) % k].append(int(u))
        offset += len(perm)
    return [sorted(f) for f in folds]


def fold_plan(cfg: DictConfig, groups: dict[str, list[int]]) -> list[Fold]:
    """Folds of the run (fixed by ``split_seed``, independent of the model seed)."""
    units = sorted(u for g in groups.values() for u in g)
    split_seed = int(cfg.split_seed)
    k = cfg.conformal.get("k_folds")
    if k is None:
        return [Fold(tr, va, ca) for tr, va, ca in rotation_folds(units, seed=split_seed)]
    held_sets = stratified_unit_folds(groups, int(k), split_seed)
    frac = float(cfg.conformal.inner_val_frac)
    out = []
    for held in held_sets:
        rest = [u for u in units if u not in set(held)]
        tr, va = train_val_units(rest, frac, split_seed)
        out.append(Fold(tr, va, held))
    return out


# --- feature tables ------------------------------------------------------------------------


@dataclass
class Table:
    """Engineered window features with keys and labels, in a fixed window order."""

    x: F32
    y: F64  # uncapped RUL at the window end
    y_cap: F64
    unit: I64  # unit key (global on pooled N-CMAPSS)
    cycle: I64
    names: list[str]
    is_last: NDArray[np.bool_] | None = None  # C-MAPSS test: the unit's last observed cycle

    def take(self, mask: NDArray[np.bool_]) -> Table:
        """Rows where ``mask`` is True."""
        return Table(
            self.x[mask],
            self.y[mask],
            self.y_cap[mask],
            self.unit[mask],
            self.cycle[mask],
            self.names,
            None if self.is_last is None else self.is_last[mask],
        )


def ncmapss_table(cfg: DictConfig, stores: Sequence[UnitStore]) -> Table:
    """LightGBM window features of every unit of ``stores`` (one store per subset)."""
    parts: list[Table] = []
    for store in stores:
        ds = str(store.dataset)
        sc = subset_cfg(cfg, ds)
        f = features_from_index(sc, store, build_index(sc, store, store.units))
        cap = float(subset_cap(cfg, ds))
        y = f.y.astype(np.float64)
        keys = np.array([unit_key(ds, int(u)) for u in f.unit], dtype=np.int64)
        parts.append(Table(f.x, y, np.minimum(y, cap), keys, f.cycle.astype(np.int64), f.names))
    names = parts[0].names
    if any(p.names != names for p in parts):
        raise ValueError("feature names differ across subsets")
    return Table(
        np.concatenate([p.x for p in parts]),
        np.concatenate([p.y for p in parts]),
        np.concatenate([p.y_cap for p in parts]),
        np.concatenate([p.unit for p in parts]),
        np.concatenate([p.cycle for p in parts]),
        names,
    )


def cmapss_dev_frame(cfg: DictConfig) -> pd.DataFrame:
    """Train-file trajectories with an uncapped ``RUL`` column."""
    return add_rul(load_train(raw_dir(cfg), str(cfg.data.subset)), cap=None)


def cmapss_table(
    df: pd.DataFrame,
    pre: Preprocessor,
    window: int,
    stride: int,
    cap: float,
    *,
    rul_last: dict[int, float] | None = None,
) -> Table:
    """Window features of C-MAPSS trajectories under a fitted preprocessor.

    Windows end on every ``stride``-th row counted back from each unit's last row (stride 1:
    every cycle with a full window). Test trajectories (``rul_last`` given: true RUL at each
    unit's last cycle) also get the edge-padded last window when shorter than ``window``, and
    truth ``rul_last + (last cycle - cycle)``; dev trajectories read the ``RUL`` column.
    """
    t = pre.transform(df).sort_values([UNIT, CYCLE])
    xs, ys, us, cs, lasts = [], [], [], [], []
    for u_raw, g in t.groupby(UNIT, sort=True):
        u = int(str(u_raw))
        x = g[pre.channels].to_numpy(dtype=np.float64)
        reg = g["regime"].to_numpy(dtype=np.int64)
        cyc = g[CYCLE].to_numpy(dtype=np.int64)
        if rul_last is None:
            rul = g[RUL].to_numpy(dtype=np.float64)
        else:
            rul = rul_last[u] + (cyc[-1] - cyc).astype(np.float64)
        n = len(g)
        if n >= window:
            k = (n - window) // stride + 1
            ends = (n - 1) - stride * np.arange(k - 1, -1, -1, dtype=np.int64)
            win = sliding_window_view(x, window, axis=0)[ends - window + 1]  # [B, C, T]
            xw = np.ascontiguousarray(win.transpose(0, 2, 1))
        elif rul_last is not None:
            xw = last_window(x, window)[0][None]
            ends = np.array([n - 1], dtype=np.int64)
        else:
            continue
        xs.append(window_features(xw.astype(np.float32), reg[ends]))
        ys.append(rul[ends])
        us.append(np.full(len(ends), u, dtype=np.int64))
        cs.append(cyc[ends])
        lasts.append(ends == n - 1)
    names = feature_names(pre.channels)
    y = np.concatenate(ys)
    return Table(
        np.concatenate(xs),
        y,
        np.minimum(y, cap),
        np.concatenate(us),
        np.concatenate(cs),
        names,
        np.concatenate(lasts) if rul_last is not None else None,
    )


def cmapss_fold_pre(cfg: DictConfig, df: pd.DataFrame, train_units: list[int]) -> Preprocessor:
    """Regime normalization + sensor selection fit on one fold's training units only."""
    d = cfg.data
    return fit_preprocessor(
        df[df[UNIT].isin(train_units)],
        int(d.n_regimes),
        float(d.var_threshold),
        seed=int(cfg.split_seed),
        max_distinct=int(d.get("max_distinct", 2)),
    )


# --- training ------------------------------------------------------------------------------


def lgbm_params(cfg: DictConfig) -> dict[str, Any]:
    """The point model's LightGBM params (quantile objective added per booster)."""
    p = OmegaConf.to_container(cfg.model.params, resolve=True)
    assert isinstance(p, dict)
    return {str(k): v for k, v in p.items()}


def fit_quantile_boosters(
    tr: Table, va: Table, levels: Sequence[float], params: dict[str, Any], seed: int, esr: int
) -> list[lgb.Booster]:
    """Three boosters (one per quantile level), early-stopped on the validation quantile loss.

    ``boost_from_average`` is off: with a point mass of the capped target at the cap, starting
    from the marginal upper quantile (= the cap) gives every row the same pinball gradient, no
    split has gain and the upper booster stops after a few rounds at a constant cap.
    """
    out = []
    for q in levels:
        p = {
            **params,
            "objective": "quantile",
            "alpha": float(q),
            "metric": "quantile",
            "boost_from_average": False,
        }
        out.append(
            train_booster(
                tr.x,
                tr.y_cap.astype(np.float32),
                va.x,
                va.y_cap.astype(np.float32),
                tr.names,
                p,
                seed,
                esr,
                categorical=["regime_id"] if "regime_id" in tr.names else None,
            )
        )
    return out


def predict_quantiles(boosters: Sequence[lgb.Booster], x: F32) -> F64:
    """``[N, 3]`` quantile predictions, sorted along the last axis (no crossing)."""
    q = np.stack([np.asarray(b.predict(x), dtype=np.float64) for b in boosters], axis=1)
    return np.sort(q, axis=1)


def _fold_done(rd: Path, k: int, chash: str) -> dict[str, Any] | None:
    p = rd / f"fold_{k}.done.json"
    if not p.is_file():
        return None
    rec: dict[str, Any] = json.loads(p.read_text())
    if rec.get("config_hash") != chash or rec.get("fold_format") != FOLD_FORMAT:
        return None
    return rec


def _load_boosters(rd: Path, k: int) -> list[lgb.Booster]:
    return [lgb.Booster(model_file=str(rd / f"fold_{k}_q{j}.txt")) for j in range(3)]


def _dev_groups(cfg: DictConfig, df: pd.DataFrame | None) -> dict[str, list[int]]:
    if is_cmapss(cfg):
        assert df is not None
        return {str(cfg.data.subset): sorted(int(u) for u in df[UNIT].unique())}
    groups = {}
    for ds in subsets(cfg):
        store = UnitStore(store_root(), ds, "dev")
        groups[ds] = [unit_key(ds, u) for u in store.units]
    return groups


def train_conformal(cfg: DictConfig) -> Path:
    """Cross-fit quantile LightGBM for one seed; save boosters and out-of-fold quantiles.

    Never reads official test units. Resumable at fold level.

    Returns
    -------
    pathlib.Path
        The run directory.
    """
    git = start_git(cfg)
    seed = int(cfg.seed)
    t0 = time.perf_counter()
    df = cmapss_dev_frame(cfg) if is_cmapss(cfg) else None
    groups = _dev_groups(cfg, df)
    folds = fold_plan(cfg, groups)
    n_cal = sum(len(g) for g in groups.values())
    alpha, _ = alphas(cfg)
    a_lo, a_hi = alpha_split(n_cal, alpha, int(cfg.conformal.min_units_asymmetric))
    levels = quantile_levels(a_lo, a_hi)
    chash = config_hash(cfg)
    rd = run_dir(get_paths(), str(cfg.name), seed)
    rd.mkdir(parents=True, exist_ok=True)
    params, esr = lgbm_params(cfg), int(cfg.model.early_stopping_rounds)
    table = None if df is not None else ncmapss_table(cfg, [_dev_store(ds) for ds in subsets(cfg)])
    oof_parts: list[tuple[Table, F64, int]] = []
    fold_info = []
    seen: set[int] = set()
    for k, fold in enumerate(folds):
        if seen & set(fold.held):
            raise RuntimeError(f"units {seen & set(fold.held)} held out by two folds")
        seen |= set(fold.held)
        if set(fold.held) & (set(fold.train) | set(fold.val)):
            raise RuntimeError(f"fold {k}: held-out units also fit or early-stop the model")
        if df is not None:
            window, stride = int(cfg.data.window), int(cfg.data.stride)
            cap = float(cfg.data.cap)
            pre = cmapss_fold_pre(cfg, df, fold.train)

            def tab(
                units: list[int],
                pre: Preprocessor = pre,
                w: int = window,
                st: int = stride,
                c: float = cap,
            ) -> Table:
                return cmapss_table(df[df[UNIT].isin(units)], pre, w, st, c)

            tr, va, held = tab(fold.train), tab(fold.val), tab(fold.held)
        else:
            assert table is not None
            tr = table.take(np.isin(table.unit, fold.train))
            va = table.take(np.isin(table.unit, fold.val))
            held = table.take(np.isin(table.unit, fold.held))
            pre = None
        rec = _fold_done(rd, k, chash)
        if rec is None:
            f0 = time.perf_counter()
            boosters = fit_quantile_boosters(tr, va, levels, params, seed, esr)
            for j, b in enumerate(boosters):
                b.save_model(str(rd / f"fold_{k}_q{j}.txt"), num_iteration=b.best_iteration)
            if pre is not None:
                with (rd / f"fold_{k}_pre.pkl").open("wb") as fh:
                    pickle.dump(pre, fh)
            rec = {
                "fold": k,
                "fold_format": FOLD_FORMAT,
                "config_hash": chash,
                "train_units": fold.train,
                "val_units": fold.val,
                "held_units": fold.held,
                "n_train_windows": len(tr.y),
                "n_val_windows": len(va.y),
                "n_held_windows": len(held.y),
                "best_iterations": [int(b.best_iteration) for b in boosters],
                "fit_seconds": time.perf_counter() - f0,
                "git": git,
            }
            _atomic_write_text(rd / f"fold_{k}.done.json", json.dumps(rec, indent=2))
        q = predict_quantiles(_load_boosters(rd, k), held.x)
        oof_parts.append((held, q, k))
        fold_info.append(rec)
        print(f"[conformal] {cfg.name} seed={seed} fold {k} done ({rec['fit_seconds']:.0f}s)")
    if seen != {u for g in groups.values() for u in g}:
        raise RuntimeError("some dev units were never held out")
    unit = np.concatenate([h.unit for h, _, _ in oof_parts])
    np.savez(
        rd / "oof_per_window.npz",
        unit=unit,
        cycle=np.concatenate([h.cycle for h, _, _ in oof_parts]),
        y=np.concatenate([h.y for h, _, _ in oof_parts]),
        y_cap=np.concatenate([h.y_cap for h, _, _ in oof_parts]),
        q=np.concatenate([q for _, q, _ in oof_parts]),
        fold=np.concatenate([np.full(len(h.y), k, dtype=np.int64) for h, _, k in oof_parts]),
    )
    meta = {
        "experiment": str(cfg.name),
        "seed": seed,
        "config_hash": chash,
        "config": cfg_dict(cfg),
        "n_cal_units": n_cal,
        "alpha": alpha,
        "alpha_lo": a_lo,
        "alpha_hi": a_hi,
        "quantile_levels": list(levels),
        "folds": fold_info,
        "input_names": oof_parts[0][0].names,
        "n_dev_windows": int(len(unit)),
        "train_seconds": time.perf_counter() - t0,
        "git": git,
    }
    (rd / "train_meta.json").write_text(json.dumps(_clean(meta), indent=2))
    print(f"[conformal] {cfg.name} seed={seed} trained in {meta['train_seconds']:.0f}s -> {rd}")
    return rd


def _dev_store(ds: str) -> UnitStore:
    return UnitStore(store_root(), ds, "dev")


# --- per-cycle predictions -----------------------------------------------------------------


@dataclass
class Cycles:
    """Per-cycle rows: keys, truth, and per-fold quantiles ``q [K, n, 3]``."""

    unit: I64
    cycle: I64
    y: F64
    y_cap: F64
    q: F64
    is_last: NDArray[np.bool_] | None = None
    fold: I64 | None = None  # dev: the fold whose model predicted the row (out of fold)

    def __len__(self) -> int:
        return len(self.unit)


def to_cycles(
    unit: I64,
    cycle: I64,
    y: F64,
    y_cap: F64,
    q: F64,
    is_last: NDArray[np.bool_] | None = None,
    fold: I64 | None = None,
) -> Cycles:
    """Per-cycle median of window quantiles (``q`` is ``[K, N, 3]``) and of the truth."""
    qs = [aggregate_per_cycle(q[k], unit, cycle) for k in range(q.shape[0])]
    u, c, _ = qs[0]
    _, _, yy = aggregate_per_cycle(y, unit, cycle)
    _, _, yc = aggregate_per_cycle(y_cap, unit, cycle)
    last = None
    if is_last is not None:
        _, _, lm = aggregate_per_cycle(is_last.astype(np.float64), unit, cycle)
        last = np.asarray(lm) > 0.5
    fo = None
    if fold is not None:
        _, _, fm = aggregate_per_cycle(fold.astype(np.float64), unit, cycle)
        fo = np.asarray(fm).astype(np.int64)
    return Cycles(
        u.astype(np.int64),
        c.astype(np.int64),
        np.asarray(yy, dtype=np.float64),
        np.asarray(yc, dtype=np.float64),
        np.stack([np.asarray(m, dtype=np.float64) for _, _, m in qs]),
        last,
        fo,
    )


# --- calibration methods -------------------------------------------------------------------


@dataclass
class Intervals:
    """Bounds of one method on a set of per-cycle rows (``draw`` per row for cqr_unit)."""

    lo: F64
    med: F64
    hi: F64


def cv_plus_test(
    test: Cycles, s_lo: F64, s_hi: F64, s_fold: I64, a_lo: float, a_hi: float
) -> Intervals:
    """CV+ test intervals: every fold model's quantiles combined with every score."""
    lo, hi = cv_plus_bounds(test.q[:, :, 0], test.q[:, :, 2], s_lo, s_hi, s_fold, a_lo, a_hi)
    return Intervals(lo, test.q[:, :, 1].mean(0), hi)


def leave_unit_out_dev(
    dev: Cycles, s_lo: F64, s_hi: F64, s_unit: I64, a_lo: float, a_hi: float
) -> Intervals:
    """Dev out-of-fold intervals: the unit's own fold model, calibrated without its scores."""
    lo = np.empty(len(dev))
    hi = np.empty(len(dev))
    for u in np.unique(dev.unit):
        m = dev.unit == u
        keep = s_unit != u
        lo[m], hi[m] = split_bounds(
            dev.q[0, m, 0], dev.q[0, m, 2], s_lo[keep], s_hi[keep], a_lo, a_hi
        )
    return Intervals(lo, dev.q[0, :, 1], hi)


@dataclass
class Scores:
    """Calibration scores with the fold and unit that produced them."""

    lo: F64
    hi: F64
    fold: I64
    unit: I64

    def take(self, idx: I64) -> Scores:
        """Subset by index."""
        return Scores(self.lo[idx], self.hi[idx], self.fold[idx], self.unit[idx])


def scores_of(q: F64, y_cap: F64, fold: I64, unit: I64) -> Scores:
    """CQR scores of out-of-fold quantiles ``q [N, 3]`` against capped truth."""
    lo, hi = cqr_scores(q[:, 0], q[:, 2], y_cap)
    return Scores(lo, hi, fold.astype(np.int64), unit.astype(np.int64))


# --- evaluation ----------------------------------------------------------------------------


class ProvenanceError(RuntimeError):
    """Pre-registration missing, a dirty tree, or a stale trained run."""


def preregistration_commit(root: Path, marker: str = PREREG_MARKER) -> str | None:
    """Oldest commit whose README diff adds ``marker`` (None if never committed).

    The default is the Phase 4 marker; Phase 5 passes its own.
    """
    r = subprocess.run(
        ["git", "log", "--format=%H", "--reverse", "-S", marker, "--", "README.md"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    shas = [s for s in r.stdout.split() if s]
    return shas[0] if r.returncode == 0 and shas else None


def check_preregistered(cfg: DictConfig) -> dict[str, Any]:
    """Refuse to open test units unless the hypotheses are committed and the tree is clean."""
    root = get_paths().root
    git = git_info(root)
    allow = bool(cfg.get("allow_dirty", False))
    sha = preregistration_commit(root)
    if not allow:
        if sha is None:
            raise ProvenanceError(f"'{PREREG_MARKER}' is not committed in README.md")
        require_clean(git, False)
    return {"preregistration_commit": sha, "eval_git": git}


def load_meta(cfg: DictConfig, seed: int) -> dict[str, Any]:
    """A seed's ``train_meta.json``, refusing a stale config hash."""
    rd = run_dir(get_paths(), str(cfg.name), seed)
    meta: dict[str, Any] = json.loads((rd / "train_meta.json").read_text())
    if meta["config_hash"] != config_hash(cfg):
        raise ProvenanceError(f"{rd}: trained with {meta['config_hash']}, config changed")
    return meta


def _test_fold_quantiles(
    cfg: DictConfig, rd: Path, meta: dict[str, Any], tables: Table | None
) -> tuple[Table, F64]:
    """Test windows and every fold model's quantiles ``[K, N, 3]``.

    The one place Phase 4 reads official test units (C-MAPSS test files here; N-CMAPSS test
    stores are opened by :func:`_ncmapss_test_table`).
    """
    k_folds = len(meta["folds"])
    if is_cmapss(cfg):
        df, rul = load_test(raw_dir(cfg), str(cfg.data.subset), allow_test=True)
        units = sorted(int(u) for u in df[UNIT].unique())
        rul_last = {u: float(r) for u, r in zip(units, rul, strict=True)}
        qs, ref = [], None
        for k in range(k_folds):
            with (rd / f"fold_{k}_pre.pkl").open("rb") as fh:
                pre: Preprocessor = pickle.load(fh)  # noqa: S301 - our own run artifact
            t = cmapss_table(
                df,
                pre,
                int(cfg.data.window),
                int(cfg.data.stride),
                float(cfg.data.cap),
                rul_last=rul_last,
            )
            if ref is not None and not (
                np.array_equal(ref.unit, t.unit) and np.array_equal(ref.cycle, t.cycle)
            ):
                raise RuntimeError("test windows differ across folds")
            ref = t
            qs.append(predict_quantiles(_load_boosters(rd, k), t.x))
        assert ref is not None
        return ref, np.stack(qs)
    assert tables is not None
    return tables, np.stack(
        [predict_quantiles(_load_boosters(rd, k), tables.x) for k in range(k_folds)]
    )


def _ncmapss_test_table(cfg: DictConfig) -> Table:
    """Window features of the official test units of every subset of the run."""
    stores = [UnitStore(store_root(), ds, "test", allow_test=True) for ds in subsets(cfg)]
    return ncmapss_table(cfg, stores)


def _frame(
    rows: Cycles, iv: Intervals, alpha: float, a_lo: float, a_hi: float, draw: int, cmapss: bool
) -> pd.DataFrame:
    """One parquet block of per-cycle intervals."""
    if cmapss:
        ds = np.full(len(rows), "", dtype=object)
        local = rows.unit
    else:
        ds = np.array([key_subset(int(k)) for k in rows.unit], dtype=object)
        local = rows.unit % UNIT_KEY_BASE
    d: dict[str, Any] = {
        "dataset": ds,
        "unit": local.astype(np.int64),
        "unit_key": rows.unit.astype(np.int64),
        "cycle": rows.cycle.astype(np.int64),
        "y_capped": rows.y_cap,
        "y_uncapped": rows.y,
        "lo": iv.lo,
        "med": iv.med,
        "hi": iv.hi,
        "alpha": np.full(len(rows), alpha),
        "alpha_lo": np.full(len(rows), a_lo),
        "alpha_hi": np.full(len(rows), a_hi),
        "draw": np.full(len(rows), draw, dtype=np.int64),
    }
    if rows.is_last is not None:
        d["is_last"] = rows.is_last
    return pd.DataFrame(d)


def _metrics(rows: Cycles, iv: Intervals, headline: NDArray[np.bool_]) -> dict[str, Any]:
    """Interval metrics on the headline rows (capped truth primary, uncapped secondary)."""
    h = headline
    capped = interval_metrics(rows.y_cap[h], iv.lo[h], iv.hi[h], rul_for_bucket=rows.y[h])
    uncapped = interval_metrics(rows.y[h], iv.lo[h], iv.hi[h])
    out = {
        "capped": capped.to_dict(),
        "uncapped": {k: uncapped.to_dict()[k] for k in ("coverage", "lower_violation", "n")},
        "point_median_capped": point_metrics(rows.y_cap[h], iv.med[h]),
    }
    if rows.is_last is not None:  # C-MAPSS: every cycle of the test trajectories (secondary)
        out["all_cycles_capped"] = {
            k: interval_metrics(rows.y_cap, iv.lo, iv.hi).to_dict()[k]
            for k in ("coverage", "lower_violation", "mean_width", "n")
        }
    return out


def _covered(rows: Cycles, iv: Intervals) -> NDArray[np.float64]:
    return ((rows.y_cap >= iv.lo) & (rows.y_cap <= iv.hi)).astype(np.float64)


@dataclass
class MethodOut:
    """Per-seed output of one method at one alpha: metrics per draw and covered indicators."""

    metrics: list[dict[str, Any]]
    covered: NDArray[np.float64]  # mean over draws, per headline test row


def _summarize_draws(ms: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and std over draws of the headline numbers."""
    keys = {
        "coverage": ("capped", "coverage"),
        "lower_violation": ("capped", "lower_violation"),
        "upper_violation": ("capped", "upper_violation"),
        "mean_width": ("capped", "mean_width"),
        "coverage_uncapped": ("uncapped", "coverage"),
    }
    out: dict[str, Any] = {}
    for name, (a, b) in keys.items():
        v = np.array([m[a][b] for m in ms], dtype=np.float64)
        out[name] = {
            "mean": float(v.mean()),
            "std_draws": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        }
    buckets: dict[str, Any] = {}
    for label in ms[0]["capped"]["buckets"]:
        v = np.array([m["capped"]["buckets"][label]["coverage"] for m in ms], dtype=np.float64)
        buckets[label] = {
            "n": ms[0]["capped"]["buckets"][label]["n"],
            "coverage": float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"),
        }
    out["buckets"] = buckets
    out["share_infinite"] = float(np.mean([m["capped"]["share_infinite"] for m in ms]))
    out["point_median_rmse_capped"] = float(np.mean([m["point_median_capped"]["rmse"] for m in ms]))
    return out


def evaluate_seed(
    cfg: DictConfig, seed: int, meta: dict[str, Any], test_table: Table | None
) -> tuple[dict[str, Any], dict[str, dict[str, MethodOut]], Cycles]:
    """Calibrate every method for one seed; write its interval parquet files.

    Returns
    -------
    (dict, dict, Cycles)
        Per-seed JSON block (metrics and interval files), the raw per-method outputs for
        aggregation over seeds, and the test rows.
    """
    paths = get_paths()
    rd = run_dir(paths, str(cfg.name), seed)
    cm = is_cmapss(cfg)
    alpha0, grid = alphas(cfg)
    n_cal = int(meta["n_cal_units"])
    min_units = int(cfg.conformal.min_units_asymmetric)
    n_draws = int(cfg.conformal.n_draws)
    draw_seed = int(cfg.conformal.draw_seed)
    k_folds = len(meta["folds"])

    with np.load(rd / "oof_per_window.npz") as z:
        oof = {k: z[k] for k in z.files}
    win_scores = scores_of(oof["q"], oof["y_cap"], oof["fold"], oof["unit"])
    dev = to_cycles(
        oof["unit"], oof["cycle"], oof["y"], oof["y_cap"], oof["q"][None], fold=oof["fold"]
    )
    cyc_scores = scores_of(dev.q[0], dev.y_cap, dev.fold, dev.unit)  # type: ignore[arg-type]

    tt, tq = _test_fold_quantiles(cfg, rd, meta, test_table)
    test = to_cycles(tt.unit, tt.cycle, tt.y, tt.y_cap, tq, is_last=tt.is_last)
    headline = test.is_last if test.is_last is not None else np.ones(len(test), dtype=bool)
    if not cm:
        min_c = int(cfg.data.get("min_cycle") or 6)
        if test.cycle.min() < min_c or dev.cycle.min() < min_c:
            raise RuntimeError("cycles before the first scored cycle reached evaluation")

    out_dir = rd / "intervals"
    out_dir.mkdir(exist_ok=True)
    methods = ["cqr_unit", "cqr_split", "qr_uncal", "ens_uncal"]
    if not cm:
        methods.insert(2, "cqr_cycle")
    if cfg.conformal.get("k_folds") is None:  # DS02: window-level CQR only (SPEC §6)
        methods = ["cqr_split", "qr_uncal", "ens_uncal"]
    blocks: dict[str, dict[str, list[pd.DataFrame]]] = {
        m: {"test": [], "dev_oof": []} for m in methods
    }
    raw: dict[str, dict[str, MethodOut]] = {m: {} for m in methods}

    for alpha in grid:
        a_lo, a_hi = alpha_split(n_cal, alpha, min_units)
        akey = f"{alpha:.2f}"
        for m in methods:
            ms: list[dict[str, Any]] = []
            cov_rows: list[NDArray[np.float64]] = []
            if m == "cqr_unit":
                for r in range(n_draws):
                    idx = one_cycle_per_unit(dev.unit, np.random.default_rng([draw_seed, r]))
                    s = cyc_scores.take(idx)
                    iv = cv_plus_test(test, s.lo, s.hi, s.fold, a_lo, a_hi)
                    dv = leave_unit_out_dev(dev, s.lo, s.hi, s.unit, a_lo, a_hi)
                    blocks[m]["test"].append(_frame(test, iv, alpha, a_lo, a_hi, r, cm))
                    blocks[m]["dev_oof"].append(_frame(dev, dv, alpha, a_lo, a_hi, r, cm))
                    ms.append(_metrics(test, iv, headline))
                    cov_rows.append(_covered(test, iv)[headline])
            elif m in ("cqr_split", "cqr_cycle"):
                s = win_scores if m == "cqr_split" else cyc_scores
                iv = cv_plus_test(test, s.lo, s.hi, s.fold, a_lo, a_hi)
                dv = leave_unit_out_dev(dev, s.lo, s.hi, s.unit, a_lo, a_hi)
                blocks[m]["test"].append(_frame(test, iv, alpha, a_lo, a_hi, 0, cm))
                blocks[m]["dev_oof"].append(_frame(dev, dv, alpha, a_lo, a_hi, 0, cm))
                ms.append(_metrics(test, iv, headline))
                cov_rows.append(_covered(test, iv)[headline])
            elif m == "qr_uncal":
                if not math.isclose(alpha, alpha0):
                    continue  # raw quantiles exist only at the training levels
                lv = meta["quantile_levels"]
                a_lo, a_hi = float(lv[0]), round(1.0 - float(lv[2]), 12)
                iv = Intervals(
                    test.q[:, :, 0].mean(0), test.q[:, :, 1].mean(0), test.q[:, :, 2].mean(0)
                )
                dv = Intervals(dev.q[0, :, 0], dev.q[0, :, 1], dev.q[0, :, 2])
                blocks[m]["test"].append(_frame(test, iv, alpha, a_lo, a_hi, 0, cm))
                blocks[m]["dev_oof"].append(_frame(dev, dv, alpha, a_lo, a_hi, 0, cm))
                ms.append(_metrics(test, iv, headline))
                cov_rows.append(_covered(test, iv)[headline])
            else:  # ens_uncal: members = fold models' per-cycle medians
                med = test.q[:, :, 1]
                mean, std = med.mean(0), med.std(0, ddof=1)
                lo, hi = gaussian_interval(mean, std, a_lo, a_hi)
                iv = Intervals(lo, mean, hi)
                blocks[m]["test"].append(_frame(test, iv, alpha, a_lo, a_hi, 0, cm))
                ms.append(_metrics(test, iv, headline))
                cov_rows.append(_covered(test, iv)[headline])
            raw[m][akey] = MethodOut(ms, np.mean(cov_rows, axis=0))

    files: dict[str, Any] = {}
    for m in methods:
        files[m] = {}
        for split in ("test", "dev_oof"):
            if not blocks[m][split]:
                files[m][split] = {
                    "path": None,
                    "rows": 0,
                    "reason": (
                        f"no {k_folds}-member ensemble exists that never saw a dev unit: every "
                        "other fold model trained on it (nested refits would be needed)"
                    ),
                }
                continue
            frame = pd.concat(blocks[m][split], ignore_index=True)
            path = out_dir / f"{m}_{split}.parquet"
            frame.to_parquet(path, index=False)
            files[m][split] = {"path": str(path.relative_to(paths.root)), "rows": int(len(frame))}

    seed_block = {
        "seed": seed,
        "n_cal_units": n_cal,
        "n_test_cycles": int(len(test)),
        "n_headline_test_rows": int(headline.sum()),
        "n_dev_cycles": int(len(dev)),
        "n_cal_windows": int(len(win_scores.lo)),
        "methods": {m: {a: raw[m][a].metrics for a in raw[m]} for m in methods},
        "interval_files": files,
        "train_seconds": meta["train_seconds"],
    }
    return seed_block, raw, test


def evaluate_conformal(cfg: DictConfig) -> dict[str, Any]:
    """Score every seed and method on the official test units; write the results JSON."""
    prov = check_preregistered(cfg)
    paths = get_paths()
    name = str(cfg.name)
    seeds = [int(s) for s in cfg.seeds]
    metas = [load_meta(cfg, s) for s in seeds]  # stale check before touching the test split
    provenance = train_commit(metas, bool(cfg.get("allow_dirty", False)))
    test_table = None if is_cmapss(cfg) else _ncmapss_test_table(cfg)
    per_seed, raws, rows = [], [], None
    for seed, meta in zip(seeds, metas, strict=True):
        block, raw, rows = evaluate_seed(cfg, seed, meta, test_table)
        per_seed.append(block)
        raws.append(raw)
        print(f"[conformal] {name} seed={seed} evaluated", flush=True)
    assert rows is not None
    alpha0, grid = alphas(cfg)
    headline = rows.is_last if rows.is_last is not None else np.ones(len(rows), dtype=bool)
    summary: dict[str, Any] = {}
    for m in raws[0]:
        summary[m] = {}
        for akey in raws[0][m]:
            per = [_summarize_draws(r[m][akey].metrics) for r in raws]
            s: dict[str, Any] = {}
            for field in per[0]:
                if field == "buckets":
                    s["buckets"] = {
                        b: {
                            "n": per[0]["buckets"][b]["n"],
                            "coverage": float(
                                np.nanmean([p["buckets"][b]["coverage"] for p in per])
                            ),
                        }
                        for b in per[0]["buckets"]
                    }
                elif isinstance(per[0][field], dict):
                    v = np.array([p[field]["mean"] for p in per], dtype=np.float64)
                    s[field] = {
                        "mean": float(v.mean()),
                        "std_seeds": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "std_draws": float(np.mean([p[field]["std_draws"] for p in per])),
                    }
                else:
                    s[field] = float(np.mean([p[field] for p in per]))
            cov = np.mean([r[m][akey].covered for r in raws], axis=0)
            s["bootstrap_ci_coverage"] = cluster_bootstrap_ci(
                cov, rows.unit[headline], int(cfg.conformal.n_boot), seed=0
            )
            a = float(akey)
            meta0 = metas[0]
            if m == "qr_uncal":
                lv = meta0["quantile_levels"]
                s["alpha_lo"], s["alpha_hi"] = float(lv[0]), round(1.0 - float(lv[2]), 12)
            else:
                s["alpha_lo"], s["alpha_hi"] = alpha_split(
                    int(meta0["n_cal_units"]), a, int(cfg.conformal.min_units_asymmetric)
                )
            summary[m][akey] = s
    dataset, model_name, setting = name.split("_", 2)
    meta0 = metas[0]
    doc: dict[str, Any] = {
        "experiment": name,
        "dataset": dataset,
        "model": model_name,
        "setting": setting,
        "written_by": "aerosentinel.evaluate (pipelines.conformal)",
        "protocol": _protocol_text(cfg),
        "caveat": DS02_CAVEAT if cfg.conformal.get("k_folds") is None else None,
        "alpha": alpha0,
        "alpha_grid": grid,
        "n_cal_units": meta0["n_cal_units"],
        "alpha_lo": meta0["alpha_lo"],
        "alpha_hi": meta0["alpha_hi"],
        "quantile_levels": meta0["quantile_levels"],
        "k_folds": len(meta0["folds"]),
        "n_draws": int(cfg.conformal.n_draws),
        "seeds": seeds,
        "headline_rows": "last cycle of each test unit"
        if is_cmapss(cfg)
        else "every scored test cycle (>= 6)",
        "n_headline_test_rows": int(headline.sum()),
        "n_test_units": int(len(np.unique(rows.unit))),
        "test_units": sorted(int(u) for u in np.unique(rows.unit)),
        "folds": [
            {k: f[k] for k in ("fold", "train_units", "val_units", "held_units")}
            for f in meta0["folds"]
        ],
        "config_hash": config_hash(cfg),
        "config": cfg_dict(cfg),
        "train_commit": provenance,
        **prov,
        "summary": summary,
        "per_seed": per_seed,
    }
    doc["config"].pop("seed", None)
    paths.results.mkdir(parents=True, exist_ok=True)
    out = paths.results / f"{name}.json"
    out.write_text(json.dumps(_clean(doc), indent=2) + "\n")
    for m in summary:
        c = summary[m].get(f"{alpha0:.2f}")
        if c:
            print(f"[conformal] {name} {m}: coverage {c['coverage']['mean']:.3f}")
    return doc


def _protocol_text(cfg: DictConfig) -> dict[str, str]:
    cm = is_cmapss(cfg)
    return {
        "base_model": "quantile LightGBM, three boosters per fold at "
        "(alpha_lo, 0.5, 1 - alpha_hi); same features and hyperparameters as the point "
        "model; early stopping on the quantile "
        "loss of the fold's early-stopping units; predictions sorted (no crossing)",
        "folds": "Phase 3 unit rotation (4 train / 1 early-stopping / 1 calib)"
        if cfg.conformal.get("k_folds") is None
        else f"{cfg.conformal.k_folds} folds over units (stratified by subset when pooled); "
        f"early stopping on {cfg.conformal.inner_val_frac:.0%} of each fold's training units",
        "per_cycle": "C-MAPSS: one window per cycle"
        if cm
        else "median of the cycle's window quantiles, cycles >= 6",
        "test_intervals": "CV+ adapted to CQR: each calibration score paired with the fold model "
        "that never saw its unit; tails calibrated separately",
        "dev_oof_intervals": "the unit's own (out-of-fold) fold model, calibrated leave-unit-out "
        "(the unit's own scores dropped); saved for Phase 5",
        "cqr_unit": "one uniformly random calibration cycle per dev unit, n_draws draws "
        "(draw r uses the same cycles for every seed and alpha)",
        "cqr_split": "every out-of-fold calibration window's score (naive)",
        "cqr_cycle": "every out-of-fold calibration cycle's score (diagnostic)",
        "qr_uncal": "fold-mean raw quantiles, uncalibrated (training alpha only)",
        "ens_uncal": "mean +- z std over the fold models' per-cycle median predictions",
        "truth": "capped (primary; dataset-wise caps when pooled) and uncapped",
        "std": "std_seeds: sample std over seeds of the per-seed mean; std_draws: mean over "
        "seeds of the std over draws (cqr_unit only)",
    }


# --- MC dropout and the TCN ensemble (Phase 3 checkpoints, DS02) ---------------------------


@torch.no_grad()
def mc_samples(
    net: torch.nn.Module, src: WindowSource, scale: float, passes: int, seed: int
) -> F64:
    """``[passes, N]`` RUL predictions with dropout active (MC dropout)."""
    torch.manual_seed(seed)
    net.train()  # dropout on; the nets have no batch norm
    out = np.empty((passes, len(src)), dtype=np.float64)
    bs = 2048
    for b0 in range(0, len(src), bs):
        sel = np.arange(b0, min(b0 + bs, len(src)))
        x = torch.from_numpy(src.gather(sel))
        for p in range(passes):
            out[p, sel] = net(x).double().numpy() * scale
    net.eval()
    return out


@torch.no_grad()
def point_predict(net: torch.nn.Module, src: WindowSource, scale: float) -> F64:
    """Deterministic RUL predictions (dropout off)."""
    net.eval()
    out = np.empty(len(src), dtype=np.float64)
    for b0 in range(0, len(src), 2048):
        sel = np.arange(b0, min(b0 + 2048, len(src)))
        out[sel] = net(torch.from_numpy(src.gather(sel))).double().numpy() * scale
    return out


def _mc_bounds(samples: F64, a_lo: float, a_hi: float) -> F64:
    """Per-window ``[N, 3]`` (lower, median, upper) from MC samples ``[P, N]``."""
    return np.stack(
        [
            np.quantile(samples, a_lo, axis=0),
            np.median(samples, axis=0),
            np.quantile(samples, 1 - a_hi, axis=0),
        ],
        axis=1,
    )


def evaluate_mc_dropout(cfg: DictConfig) -> dict[str, Any]:
    """MC dropout and the fold-ensemble interval of the Phase 3 TCN on DS02 (uncalibrated).

    No training: loads ``cfg.source_experiment``'s fold checkpoints. Test intervals average
    the fold models' window bounds (as the point prediction averages fold models), then take
    the per-cycle median. Dev out-of-fold intervals use the fold model whose calib unit it is.
    """
    prov = check_preregistered(cfg)
    paths = get_paths()
    name, src_name = str(cfg.name), str(cfg.source_experiment)
    seeds = [int(s) for s in cfg.seeds]
    passes = int(cfg.mc.passes)
    alpha0, grid = alphas(cfg)
    cap = float(cfg.data.cap)
    sc = subset_cfg(cfg, str(cfg.data.subset))
    sc.model = cfg.model
    dev_store = _dev_store(str(cfg.data.subset))
    n_cal_units = len(dev_store.units)
    test_store = UnitStore(store_root(), str(cfg.data.subset), "test", allow_test=True)
    groups = channel_groups(sc)
    dev_idx, test_idx = (
        build_index(sc, dev_store, dev_store.units),
        build_index(sc, test_store, test_store.units),
    )
    dev_src = WindowSource(dev_store, dev_idx, groups)
    test_src = WindowSource(test_store, test_idx, groups)
    ds = str(cfg.data.subset)
    tkeys = np.array([unit_key(ds, int(u)) for u in test_idx.unit], dtype=np.int64)
    dkeys = np.array([unit_key(ds, int(u)) for u in dev_idx.unit], dtype=np.int64)
    ty, dy = test_src.y.astype(np.float64), dev_src.y.astype(np.float64)
    per_seed, raws, test_rows = [], [], None
    src_metas = []
    all_members: list[NDArray[np.float64]] = []  # per-cycle predictions of every fold x seed
    for seed in seeds:
        srd = run_dir(paths, src_name, seed)
        smeta = json.loads((srd / "train_meta.json").read_text())
        src_metas.append(smeta)
        for k in ("window", "stride", "downsample_factor", "setting", "residuals", "cap"):
            if smeta["config"]["data"][k] != cfg.data[k]:
                raise ProvenanceError(f"{src_name}: data.{k} differs from {name}")
        rd = run_dir(paths, name, seed)
        (rd / "intervals").mkdir(parents=True, exist_ok=True)
        folds = smeta["folds"]
        mc_test, ens_members = [], []
        dev_mc = np.full((len(dev_src), passes), np.nan)
        dev_fold = np.full(len(dev_src), -1, dtype=np.int64)
        for f in folds:
            net = load_net(srd, f["tag"])
            mc_test.append(mc_samples(net, test_src, cap, passes, seed * 1000 + int(f["fold"])))
            ens_members.append(point_predict(net, test_src, cap))
            cal = np.isin(dev_idx.unit, f["calib_units"])
            sub = dev_src.subset(cal)
            dev_mc[cal] = mc_samples(net, sub, cap, passes, seed * 1000 + 100 + int(f["fold"])).T
            dev_fold[cal] = int(f["fold"])
        if (dev_fold < 0).any():
            raise RuntimeError("some dev windows have no out-of-fold TCN")
        all_members += [aggregate_per_cycle(p, tkeys, test_idx.cycle)[2] for p in ens_members]
        blocks: dict[str, dict[str, list[pd.DataFrame]]] = {
            "mc_dropout": {"test": [], "dev_oof": []},
            "ens_uncal": {"test": [], "dev_oof": []},
        }
        raw: dict[str, dict[str, MethodOut]] = {"mc_dropout": {}, "ens_uncal": {}}
        for alpha in grid:
            a_lo, a_hi = alpha_split(n_cal_units, alpha)
            akey = f"{alpha:.2f}"
            win = np.mean([_mc_bounds(s, a_lo, a_hi) for s in mc_test], axis=0)  # [N, 3]
            test = to_cycles(tkeys, test_idx.cycle, ty, np.minimum(ty, cap), win[None])
            test_rows = test
            iv = Intervals(test.q[0, :, 0], test.q[0, :, 1], test.q[0, :, 2])
            dwin = _mc_bounds(dev_mc.T, a_lo, a_hi)
            dev = to_cycles(dkeys, dev_idx.cycle, dy, np.minimum(dy, cap), dwin[None])
            dv = Intervals(dev.q[0, :, 0], dev.q[0, :, 1], dev.q[0, :, 2])
            blocks["mc_dropout"]["test"].append(_frame(test, iv, alpha, a_lo, a_hi, 0, False))
            blocks["mc_dropout"]["dev_oof"].append(_frame(dev, dv, alpha, a_lo, a_hi, 0, False))
            head = np.ones(len(test), dtype=bool)
            raw["mc_dropout"][akey] = MethodOut([_metrics(test, iv, head)], _covered(test, iv))
            members = np.stack(
                [aggregate_per_cycle(p, tkeys, test_idx.cycle)[2] for p in ens_members]
            )
            mean, std = members.mean(0), members.std(0, ddof=1)
            lo, hi = gaussian_interval(mean, std, a_lo, a_hi)
            ivn = Intervals(lo, mean, hi)
            blocks["ens_uncal"]["test"].append(_frame(test, ivn, alpha, a_lo, a_hi, 0, False))
            raw["ens_uncal"][akey] = MethodOut([_metrics(test, ivn, head)], _covered(test, ivn))
        files: dict[str, Any] = {}
        for m, bl in blocks.items():
            files[m] = {}
            for split in ("test", "dev_oof"):
                if not bl[split]:
                    files[m][split] = {
                        "path": None,
                        "rows": 0,
                        "reason": "no fold ensemble exists that never saw a dev unit",
                    }
                    continue
                frame = pd.concat(bl[split], ignore_index=True)
                path = rd / "intervals" / f"{m}_{split}.parquet"
                frame.to_parquet(path, index=False)
                files[m][split] = {"path": str(path.relative_to(paths.root)), "rows": len(frame)}
        per_seed.append(
            {
                "seed": seed,
                "methods": {m: {a: raw[m][a].metrics for a in raw[m]} for m in raw},
                "interval_files": files,
                "n_fold_models": len(folds),
            }
        )
        raws.append(raw)
        print(f"[mc-dropout] {name} seed={seed} evaluated", flush=True)
    assert test_rows is not None
    summary: dict[str, Any] = {}
    for m in raws[0]:
        summary[m] = {}
        for akey in raws[0][m]:
            per = [_summarize_draws(r[m][akey].metrics) for r in raws]
            s: dict[str, Any] = {}
            for field in (
                "coverage",
                "lower_violation",
                "upper_violation",
                "mean_width",
                "coverage_uncapped",
            ):
                v = np.array([p[field]["mean"] for p in per])
                s[field] = {
                    "mean": float(v.mean()),
                    "std_seeds": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                }
            s["buckets"] = {
                b: {
                    "n": per[0]["buckets"][b]["n"],
                    "coverage": float(np.nanmean([p["buckets"][b]["coverage"] for p in per])),
                }
                for b in per[0]["buckets"]
            }
            s["point_median_rmse_capped"] = float(
                np.mean([p["point_median_rmse_capped"] for p in per])
            )
            cov = np.mean([r[m][akey].covered for r in raws], axis=0)
            s["bootstrap_ci_coverage"] = cluster_bootstrap_ci(
                cov, test_rows.unit, int(cfg.conformal.n_boot)
            )
            s["alpha_lo"], s["alpha_hi"] = alpha_split(n_cal_units, float(akey))
            summary[m][akey] = s
    # The pre-registered fold x seed deep ensemble (18 members): one interval, no seed std.
    stack = np.stack(all_members)
    mean, std = stack.mean(0), stack.std(0, ddof=1)
    head = np.ones(len(test_rows), dtype=bool)
    summary["ens_all_uncal"] = {}
    frames = []
    for alpha in grid:
        a_lo, a_hi = alpha_split(n_cal_units, alpha)
        lo, hi = gaussian_interval(mean, std, a_lo, a_hi)
        ivn = Intervals(lo, mean, hi)
        frames.append(_frame(test_rows, ivn, alpha, a_lo, a_hi, 0, False))
        met = _summarize_draws([_metrics(test_rows, ivn, head)])
        e: dict[str, Any] = {
            f: {"mean": met[f]["mean"], "std_seeds": None}
            for f in (
                "coverage",
                "lower_violation",
                "upper_violation",
                "mean_width",
                "coverage_uncapped",
            )
        }
        e["buckets"] = met["buckets"]
        e["point_median_rmse_capped"] = met["point_median_rmse_capped"]
        e["bootstrap_ci_coverage"] = cluster_bootstrap_ci(
            _covered(test_rows, ivn), test_rows.unit, int(cfg.conformal.n_boot)
        )
        e["alpha_lo"], e["alpha_hi"] = a_lo, a_hi
        e["n_members"] = int(len(stack))
        summary["ens_all_uncal"][f"{alpha:.2f}"] = e
    all_dir = run_dir(paths, name, 0).parent / "all_seeds" / "intervals"
    all_dir.mkdir(parents=True, exist_ok=True)
    all_path = all_dir / "ens_all_uncal_test.parquet"
    all_frame = pd.concat(frames, ignore_index=True)
    all_frame.to_parquet(all_path, index=False)
    all_seed_files = {
        "ens_all_uncal": {
            "test": {"path": str(all_path.relative_to(paths.root)), "rows": len(all_frame)},
            "dev_oof": {
                "path": None,
                "rows": 0,
                "reason": "no fold x seed ensemble exists that never saw a dev unit",
            },
        }
    }
    dataset, model_name, setting = name.split("_", 2)
    doc = {
        "experiment": name,
        "dataset": dataset,
        "model": model_name,
        "setting": setting,
        "written_by": "aerosentinel.evaluate (pipelines.conformal.evaluate_mc_dropout)",
        "all_seed_interval_files": all_seed_files,
        "source_experiment": src_name,
        "source_train_shas": sorted({m["git"].get("sha") or "" for m in src_metas}),
        "caveat": DS02_CAVEAT,
        "protocol": {
            "mc_dropout": f"Phase 3 TCN fold checkpoints, dropout active at inference, {passes} "
            "passes per window; per-window empirical alpha_lo / 1 - alpha_hi quantiles and median, "
            "averaged over the fold models (test) or from the unit's out-of-fold model (dev), "
            "then the per-cycle median",
            "ens_all_uncal": "the pre-registered deep ensemble: mean +- z std over all fold x "
            "seed models' deterministic per-cycle predictions (18 members, one interval)",
            "ens_uncal": "mean +- z std over the fold models' deterministic per-cycle predictions "
            "(one member per fold of the seed)",
            "alpha_split": "SPEC §6 rule on the 6 DS02 dev units -> (0.05, 0.05) at alpha 0.10",
            "uncalibrated": "no conformal step; intervals are reported as produced",
        },
        "alpha": alpha0,
        "alpha_lo": alpha_split(n_cal_units, alpha0)[0],
        "alpha_hi": alpha_split(n_cal_units, alpha0)[1],
        "alpha_grid": grid,
        "n_cal_units": n_cal_units,
        "mc_passes": passes,
        "seeds": seeds,
        "n_headline_test_rows": len(test_rows),
        "test_units": sorted(int(u) for u in np.unique(test_rows.unit)),
        "config_hash": config_hash(cfg),
        "config": cfg_dict(cfg),
        **prov,
        "summary": summary,
        "per_seed": per_seed,
    }
    doc["config"].pop("seed", None)
    out = paths.results / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(doc), indent=2) + "\n")
    for m in summary:
        print(
            f"[mc-dropout] {name} {m}: "
            f"coverage {summary[m][f'{alpha0:.2f}']['coverage']['mean']:.3f}"
        )
    return doc

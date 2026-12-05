"""Maintenance policies and a walk-forward fleet simulator (SPEC §7).

Conventions (RUL semantics; the Phase 5 amendment of SPEC §7)
--------------------------------------------------------------
- ``t_fail`` is an engine's last cycle; the RUL label is ``t_fail - cycle`` (0 at ``t_fail``),
  i.e. the number of further cycles the engine can fly.
- A ``remove`` decision taken at cycle ``t`` (after flying it) takes effect at the removal
  cycle ``r = t + L`` (lead time ``L``): the engine keeps flying cycles ``t + 1 .. r``.
- The engine fails in service iff ``r > t_fail`` (it would have to fly past its last cycle).
  Otherwise it is removed as planned and wastes ``t_fail - r`` cycles of life.
- Never removing is a failure.
- No decision is taken before :data:`FIRST_DECISION_CYCLE` (cycle 6): models with residual
  channels have in-sample residuals on cycles 1–5 (SPEC §1.3 item 5).
- A policy decides from the rows at or before ``t`` only: every decision function scans rows in
  cycle order and stops at the first trigger.
- Oracle: decides at ``t_fail - L`` and removes at ``t_fail``: zero failures, zero waste.

Costs (illustrative): a planned removal costs ``C_p`` plus ``waste_per_cycle`` per wasted
cycle; an unscheduled failure costs ``C_f`` and wastes nothing.

Tuning functions take a :class:`PredictionSet` and refuse anything but out-of-fold dev-unit
predictions (:func:`require_oof`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

#: First cycle at which any policy may decide (residual channels are in-sample on cycles 1–5).
FIRST_DECISION_CYCLE = 6

Source = Literal["dev_oof", "in_sample", "test"]


# --- costs and outcomes --------------------------------------------------------------------


@dataclass(frozen=True)
class CostModel:
    """Illustrative maintenance costs.

    Attributes
    ----------
    c_p : float
        Planned removal.
    c_f : float
        Unscheduled in-service failure (replaces the planned removal; no waste).
    waste_per_cycle : float
        Cost of one cycle of life thrown away by an early removal.
    """

    c_p: float
    c_f: float
    waste_per_cycle: float

    @classmethod
    def from_ratio(cls, ratio: float, typical_life: float, c_p: float = 1.0) -> CostModel:
        """``C_f = ratio * C_p`` and ``waste_per_cycle = C_p / typical_life`` (SPEC §7)."""
        if ratio <= 0 or typical_life <= 0 or c_p <= 0:
            raise ValueError("ratio, typical_life and c_p must be positive")
        return cls(c_p=c_p, c_f=ratio * c_p, waste_per_cycle=c_p / typical_life)


@dataclass(frozen=True)
class Outcome:
    """What happened to one engine under one policy."""

    unit_key: int
    decision_cycle: int | None
    removal_cycle: int | None
    failed: bool
    waste: int


def simulate(unit_key: int, decision_cycle: int | None, t_fail: int, lead: int) -> Outcome:
    """Outcome of a decision taken at ``decision_cycle`` (None = never removed).

    Parameters
    ----------
    unit_key : int
        Engine id.
    decision_cycle : int or None
        Cycle at which ``remove`` was decided.
    t_fail : int
        Engine's last cycle.
    lead : int
        Lead time ``L`` (cycles from decision to removal).

    Returns
    -------
    Outcome
        Failure iff ``decision_cycle + lead > t_fail`` or no decision; otherwise waste
        ``t_fail - (decision_cycle + lead)``.
    """
    if lead < 0:
        raise ValueError("lead time must be non-negative")
    if decision_cycle is None:
        return Outcome(unit_key, None, None, True, 0)
    r = int(decision_cycle) + int(lead)
    if r > t_fail:
        return Outcome(unit_key, int(decision_cycle), r, True, 0)
    return Outcome(unit_key, int(decision_cycle), r, False, int(t_fail - r))


def cost(outcome: Outcome, cm: CostModel) -> float:
    """Cost of one outcome: ``C_f`` if failed, else ``C_p + waste * waste_per_cycle``."""
    if outcome.failed:
        return cm.c_f
    return cm.c_p + outcome.waste * cm.waste_per_cycle


# --- trajectories and decision rules -------------------------------------------------------


@dataclass(frozen=True)
class Trajectory:
    """One engine's per-cycle predictions, in cycle order.

    ``t_fail`` comes from the truth and is used only to score outcomes, never by a policy.
    """

    unit_key: int
    group: str
    t_fail: int
    cycles: I64
    med: F64
    lo: F64


def threshold_decision(
    cycles: I64, signal: F64, threshold: float, first_cycle: int = FIRST_DECISION_CYCLE
) -> int | None:
    """First cycle ``t >= first_cycle`` with ``signal[t] <= threshold`` (None if never).

    Parameters
    ----------
    cycles : numpy.ndarray of int
        Strictly increasing cycles.
    signal : numpy.ndarray of float
        The policy's per-cycle statistic (median prediction or lower bound).
    threshold : float
        Trigger level.
    first_cycle : int, default 6
        No decision before this cycle.

    Returns
    -------
    int or None
        The decision cycle.
    """
    c = np.asarray(cycles)
    s = np.asarray(signal, dtype=np.float64)
    if c.shape != s.shape:
        raise ValueError("cycles and signal must align")
    if len(c) > 1 and np.any(np.diff(c) <= 0):
        raise ValueError("cycles must be strictly increasing")
    hit = np.flatnonzero((c >= first_cycle) & (s <= threshold))
    return int(c[hit[0]]) if len(hit) else None


def fixed_interval_decision(t_star: int, lead: int, first_cycle: int = FIRST_DECISION_CYCLE) -> int:
    """Decision cycle that removes at ``t_star``: ``t_star - lead``."""
    d = int(t_star) - int(lead)
    if d < first_cycle:
        raise ValueError(f"removal at {t_star} needs a decision before cycle {first_cycle}")
    return d


def oracle_decision(t_fail: int, lead: int, first_cycle: int = FIRST_DECISION_CYCLE) -> int:
    """The oracle decides at ``t_fail - lead`` and removes exactly at ``t_fail``."""
    d = int(t_fail) - int(lead)
    if d < first_cycle:
        raise ValueError(f"t_fail={t_fail} is too short for lead {lead}")
    return d


def run_threshold(
    trajs: Sequence[Trajectory],
    signal: Literal["med", "lo"],
    threshold: float,
    lead: int,
    first_cycle: int = FIRST_DECISION_CYCLE,
) -> list[Outcome]:
    """Remove when ``signal <= threshold`` (point policy: ``med``; conformal: ``lo``)."""
    out = []
    for t in trajs:
        sig = t.med if signal == "med" else t.lo
        d = threshold_decision(t.cycles, sig, threshold, first_cycle)
        out.append(simulate(t.unit_key, d, t.t_fail, lead))
    return out


def run_fixed(
    trajs: Sequence[Trajectory],
    t_star: Mapping[str, int],
    lead: int,
    first_cycle: int = FIRST_DECISION_CYCLE,
) -> list[Outcome]:
    """Fixed-interval removal at ``t_star[group]`` (a pooled T* is one shared group key)."""
    out = []
    for t in trajs:
        ts = t_star[t.group] if t.group in t_star else t_star[POOLED]
        d = fixed_interval_decision(ts, lead, first_cycle)
        out.append(simulate(t.unit_key, d, t.t_fail, lead))
    return out


def run_oracle(
    trajs: Sequence[Trajectory], lead: int, first_cycle: int = FIRST_DECISION_CYCLE
) -> list[Outcome]:
    """Oracle outcomes (zero failures, zero waste)."""
    return [
        simulate(t.unit_key, oracle_decision(t.t_fail, lead, first_cycle), t.t_fail, lead)
        for t in trajs
    ]


def run_never(trajs: Sequence[Trajectory]) -> list[Outcome]:
    """Never remove: every engine fails."""
    return [simulate(t.unit_key, None, t.t_fail, 0) for t in trajs]


# --- prediction sets and the OOF guard -----------------------------------------------------

#: Group key of a fleet-wide (pooled) fixed interval.
POOLED = "pooled"

_COLUMNS = ("dataset", "unit_key", "cycle", "y_uncapped", "med", "lo")


@dataclass(frozen=True)
class PredictionSet:
    """Per-cycle predictions of one seed, one alpha and one calibration draw.

    Attributes
    ----------
    frame : pandas.DataFrame
        Columns ``dataset, unit_key, cycle, y_uncapped, med, lo``.
    source : {"dev_oof", "in_sample", "test"}
        Where the predictions come from. Only ``dev_oof`` may be used for tuning.
    test_units : frozenset of int
        The official test units of the run (must not appear in a tuning set).
    oof_units : frozenset of int
        Dev units the run's fold plan held out of some fold model (whose predictions are
        out of fold).
    """

    frame: pd.DataFrame
    source: Source
    test_units: frozenset[int]
    oof_units: frozenset[int]

    def __post_init__(self) -> None:
        missing = [c for c in _COLUMNS if c not in self.frame.columns]
        if missing:
            raise ValueError(f"prediction frame lacks columns {missing}")
        for col in ("alpha", "draw"):
            if col in self.frame.columns and self.frame[col].nunique() > 1:
                raise ValueError(f"one PredictionSet holds one {col}; split the frame first")

    @property
    def units(self) -> frozenset[int]:
        """Unit keys present."""
        return frozenset(int(u) for u in self.frame["unit_key"].unique())


def require_oof(ps: PredictionSet) -> None:
    """Refuse anything but out-of-fold dev-unit predictions.

    Raises
    ------
    ValueError
        If ``ps.source`` is not ``"dev_oof"``, if any unit is a test unit, or if any unit was
        not held out by the run's fold plan.
    """
    if ps.source != "dev_oof":
        raise ValueError(f"tuning needs out-of-fold dev predictions, got source={ps.source!r}")
    if ps.units & ps.test_units:
        raise ValueError(f"test units in a tuning set: {sorted(ps.units & ps.test_units)}")
    if not ps.units <= ps.oof_units:
        raise ValueError(
            f"units without out-of-fold predictions: {sorted(ps.units - ps.oof_units)}"
        )


def trajectories(frame: pd.DataFrame, group_col: str = "dataset") -> list[Trajectory]:
    """One :class:`Trajectory` per unit (sorted by unit key), rows sorted by cycle.

    ``t_fail = cycle + y_uncapped`` must be the same on every row of a unit.
    """
    out = []
    for key, g in frame.sort_values(["unit_key", "cycle"]).groupby("unit_key", sort=True):
        tf = (g["cycle"].to_numpy() + g["y_uncapped"].to_numpy()).astype(np.float64)
        if not np.allclose(tf, tf[0]):
            raise ValueError(f"unit {key}: inconsistent t_fail (cycle + RUL)")
        out.append(
            Trajectory(
                unit_key=int(str(key)),
                group=str(g[group_col].iloc[0]),
                t_fail=int(round(tf[0])),
                cycles=g["cycle"].to_numpy().astype(np.int64),
                med=g["med"].to_numpy().astype(np.float64),
                lo=g["lo"].to_numpy().astype(np.float64),
            )
        )
    return out


def censored_units(frame: pd.DataFrame, cap_cycle: int | None) -> list[int]:
    """Units whose last cycle reaches ``cap_cycle``: right-censored, not run to failure.

    N-CMAPSS simulations stop at a maximum number of cycles. An engine whose last cycle equals
    that cap may have been stopped by the simulation rather than by failure, so its RUL labels
    (``t_fail - cycle``) are only lower bounds and a failure rule cannot be applied to it.

    Parameters
    ----------
    frame : pandas.DataFrame
        Columns ``unit_key, cycle, y_uncapped``.
    cap_cycle : int or None
        The cap; None censors nothing.

    Returns
    -------
    list of int
        Sorted unit keys with ``max(cycle + y_uncapped) >= cap_cycle``.
    """
    if cap_cycle is None or frame.empty:
        return []
    t_fail = (frame["cycle"] + frame["y_uncapped"]).groupby(frame["unit_key"]).max()
    return sorted(int(str(u)) for u, v in t_fail.items() if int(round(float(v))) >= int(cap_cycle))


# --- summaries -----------------------------------------------------------------------------


def unit_frame(outcomes: Iterable[Outcome], cm: CostModel) -> pd.DataFrame:
    """Per-engine cost, failure and waste."""
    rows = [
        {
            "unit_key": o.unit_key,
            "decision_cycle": o.decision_cycle,
            "removal_cycle": o.removal_cycle,
            "failed": bool(o.failed),
            "waste": int(o.waste),
            "cost": cost(o, cm),
        }
        for o in outcomes
    ]
    return pd.DataFrame(rows).sort_values("unit_key").reset_index(drop=True)


def summarize(outcomes: Sequence[Outcome], cm: CostModel) -> dict[str, float]:
    """Cost per engine, failure rate and waste.

    ``mean_waste`` averages over every engine (a failed engine wastes 0), so
    ``cost = C_p (1 - f) + C_f f + waste_per_cycle * mean_waste``; ``mean_waste_removed``
    averages over planned removals only.
    """
    if not outcomes:
        raise ValueError("no outcomes")
    failed = np.array([o.failed for o in outcomes], dtype=bool)
    waste = np.array([o.waste for o in outcomes], dtype=np.float64)
    costs = np.array([cost(o, cm) for o in outcomes], dtype=np.float64)
    return {
        "n_engines": len(outcomes),
        "cost_per_engine": float(costs.mean()),
        "failure_rate": float(failed.mean()),
        "n_failures": int(failed.sum()),
        "mean_waste": float(waste.mean()),
        "mean_waste_removed": float(waste[~failed].mean()) if (~failed).any() else float("nan"),
    }


def mean_cost(outcomes: Sequence[Outcome], cm: CostModel) -> float:
    """Mean cost per engine."""
    return float(np.mean([cost(o, cm) for o in outcomes]))


# --- tuning (out-of-fold dev predictions only) ---------------------------------------------


def tune_fixed_interval(
    lifetimes: Mapping[int, int],
    groups: Mapping[int, str] | None,
    cm: CostModel,
    lead: int,
    first_cycle: int = FIRST_DECISION_CYCLE,
    test_units: frozenset[int] = frozenset(),
) -> dict[str, dict[str, Any]]:
    """Fixed removal cycle T* per group minimizing mean dev cost (ties: the smaller T*).

    Parameters
    ----------
    lifetimes : mapping of int to int
        ``t_fail`` of every **dev** unit (run-to-failure; no predictions involved).
    groups : mapping of int to str or None
        Group of every dev unit (e.g. its subset); None pools every unit under
        :data:`POOLED`.
    cm : CostModel
    lead : int
    first_cycle : int, default 6
    test_units : frozenset of int, optional
        Official test units; a lifetime of any of them raises ``ValueError``.

    Returns
    -------
    dict
        ``{group: {"t_star", "dev_cost", "n_units"}}``. Candidates are the integer removal
        cycles ``first_cycle + lead .. max lifetime``.
    """
    if not lifetimes:
        raise ValueError("no dev lifetimes")
    leaked = sorted(set(lifetimes) & set(test_units))
    if leaked:
        raise ValueError(f"test units in a tuning set: {leaked}")
    by_group: dict[str, list[int]] = {}
    for u, life in lifetimes.items():
        g = POOLED if groups is None else groups[u]
        by_group.setdefault(g, []).append(int(life))
    out: dict[str, dict[str, Any]] = {}
    for g, lives in sorted(by_group.items()):
        life_arr = np.asarray(lives, dtype=np.int64)
        cand = np.arange(first_cycle + lead, int(life_arr.max()) + 1)
        if not len(cand):
            raise ValueError(f"group {g}: no feasible removal cycle")
        fail = cand[:, None] > life_arr[None, :]
        planned = cm.c_p + (life_arr[None, :] - cand[:, None]) * cm.waste_per_cycle
        c = np.where(fail, cm.c_f, planned)
        mean = c.mean(1)
        i = int(np.argmin(mean))  # first minimum = smallest T*
        out[g] = {"t_star": int(cand[i]), "dev_cost": float(mean[i]), "n_units": int(len(life_arr))}
    return out


def tune_margin(
    ps: PredictionSet,
    cm: CostModel,
    lead: int,
    grid: Sequence[int],
    first_cycle: int = FIRST_DECISION_CYCLE,
) -> dict[str, Any]:
    """Margin of the point policy (remove when ``med <= lead + margin``) on OOF predictions.

    Ties go to the larger (safer) margin.

    Returns
    -------
    dict
        ``{"margin", "dev_cost", "curve": {margin: mean dev cost}}``.
    """
    require_oof(ps)
    trajs = trajectories(ps.frame)
    curve = {
        int(m): mean_cost(run_threshold(trajs, "med", lead + m, lead, first_cycle), cm)
        for m in grid
    }
    best = min(curve.values())
    margin = max(m for m, v in curve.items() if np.isclose(v, best, rtol=0, atol=1e-12))
    return {"margin": margin, "dev_cost": curve[margin], "curve": curve}


def select_alpha(
    by_alpha: Mapping[float, Sequence[PredictionSet]],
    cm: CostModel,
    lead: int,
    first_cycle: int = FIRST_DECISION_CYCLE,
) -> dict[str, Any]:
    """Total alpha of the conformal policy (remove when ``lo <= lead``) on OOF predictions.

    Each alpha maps to its calibration draws; the cost is averaged over draws. Ties go to the
    smaller alpha.

    Returns
    -------
    dict
        ``{"alpha", "dev_cost", "curve": {alpha: mean dev cost}}``.
    """
    curve: dict[float, float] = {}
    for a, sets in sorted(by_alpha.items()):
        if not sets:
            raise ValueError(f"no prediction sets for alpha {a}")
        costs = []
        for ps in sets:
            require_oof(ps)
            costs.append(
                mean_cost(run_threshold(trajectories(ps.frame), "lo", lead, lead, first_cycle), cm)
            )
        curve[float(a)] = float(np.mean(costs))
    best = min(curve.values())
    alpha = min(a for a, v in curve.items() if np.isclose(v, best, rtol=0, atol=1e-12))
    return {"alpha": alpha, "dev_cost": curve[alpha], "curve": curve}


# --- unit-cluster bootstrap ----------------------------------------------------------------


def bootstrap_means(
    per_unit: Mapping[str, F64], n_boot: int = 2000, seed: int = 0
) -> dict[str, F64]:
    """Bootstrap distribution of the mean of every column, resampling the same units for all.

    Parameters
    ----------
    per_unit : mapping of str to numpy.ndarray
        One value per engine for every quantity (aligned on the same engines).
    n_boot : int, default 2000
    seed : int, default 0

    Returns
    -------
    dict of str to numpy.ndarray
        ``[n_boot]`` resampled means per key (paired across keys).
    """
    arrays = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in per_unit.items()}
    sizes = {len(v) for v in arrays.values()}
    if len(sizes) != 1:
        raise ValueError("per-unit arrays must align")
    n = sizes.pop()
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    return {k: v[idx].mean(1) for k, v in arrays.items()}


def percentile_ci(boot: F64, estimate: float, level: float = 0.95) -> dict[str, float]:
    """Percentile interval of a bootstrap distribution."""
    a = (1 - level) / 2
    b = np.asarray(boot, dtype=np.float64)
    b = b[np.isfinite(b)]
    return {
        "estimate": float(estimate),
        "lo": float(np.quantile(b, a)) if len(b) else float("nan"),
        "hi": float(np.quantile(b, 1 - a)) if len(b) else float("nan"),
    }


def paired_saving(
    base: F64,
    policy: F64,
    oracle: F64,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Saving of ``policy`` against ``base`` with paired unit-bootstrap CIs.

    Returns
    -------
    dict
        ``absolute`` (cost per engine saved), ``pct_of_base`` (% of the baseline's cost) and
        ``pct_of_excess`` (% of the baseline's excess cost over the oracle).
    """
    bt = bootstrap_means({"b": base, "p": policy, "o": oracle}, n_boot, seed)
    mb, mp, mo = (float(np.mean(x)) for x in (base, policy, oracle))

    def stats(f: Callable[[Any, Any, Any], Any], est: float) -> dict[str, float]:
        with np.errstate(divide="ignore", invalid="ignore"):
            return percentile_ci(np.asarray(f(bt["b"], bt["p"], bt["o"])), est, level)

    excess = mb - mo
    return {
        "absolute": stats(lambda b, p, o: b - p, mb - mp),
        "pct_of_base": stats(lambda b, p, o: 100 * (b - p) / b, 100 * (mb - mp) / mb),
        "pct_of_excess": stats(
            lambda b, p, o: 100 * (b - p) / (b - o),
            100 * (mb - mp) / excess if excess > 0 else float("nan"),
        ),
    }

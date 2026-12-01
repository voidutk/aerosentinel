"""Conformalized quantile regression with unit-aware calibration (SPEC §6).

Conventions
-----------
- Scores are one-sided and calibrated per tail: ``s_lo = q_lo - y`` (positive when the truth
  falls below the lower quantile) and ``s_hi = y - q_hi``.
- Finite-sample ranks: the lower bound is the ``floor(alpha_lo (n + 1))``-th smallest of the
  shifted lower predictions (``-inf`` if that rank is 0) and the upper bound the
  ``ceil((1 - alpha_hi)(n + 1))``-th smallest of the shifted upper predictions (``+inf`` if the
  rank exceeds n).
- CV+ (Barber et al. 2021) adapted to CQR: each calibration score ``i`` is combined with the
  prediction of the fold model ``k(i)`` that never saw its unit. With a single fold this is
  ordinary split CQR.
- The alpha split follows the SPEC §6 rule on the number of calibration *units*.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

#: Total miscoverage for every headline interval (90 % target).
ALPHA = 0.10
#: SPEC §6: asymmetric split (0.02, 0.08) only with at least this many calibration units.
MIN_UNITS_ASYMMETRIC = 60
#: Lower-tail share of alpha in the asymmetric split (0.02 / 0.10).
LOWER_SHARE = 0.2
#: True-RUL buckets for conditional coverage (SPEC §2).
BUCKETS: tuple[tuple[float, float], ...] = ((0.0, 10.0), (10.0, 30.0), (30.0, math.inf))
_EPS = 1e-9


def lower_rank(n: int, alpha_lo: float) -> int:
    """1-based rank of the lower bound among ``n`` scores (0 means ``-inf``)."""
    return int(math.floor(alpha_lo * (n + 1) + _EPS))


def upper_rank(n: int, alpha_hi: float) -> int:
    """1-based rank of the upper bound among ``n`` scores (``> n`` means ``+inf``)."""
    return int(math.ceil((1.0 - alpha_hi) * (n + 1) - _EPS))


def is_finite_split(n: int, alpha_lo: float, alpha_hi: float) -> bool:
    """True if both one-sided bounds are finite with ``n`` calibration scores."""
    return lower_rank(n, alpha_lo) >= 1 and upper_rank(n, alpha_hi) <= n


def alpha_split(
    n_cal: int, alpha: float = ALPHA, min_units: int = MIN_UNITS_ASYMMETRIC
) -> tuple[float, float]:
    """SPEC §6 alpha split from the number of calibration units.

    ``(0.2 alpha, 0.8 alpha)`` if ``n_cal >= min_units`` and both tails give finite bounds
    with ``n_cal`` scores, else ``(alpha / 2, alpha / 2)``. At ``alpha = 0.10`` this is
    exactly the SPEC rule: (0.02, 0.08) iff ``n_cal >= 60``, else (0.05, 0.05).

    Parameters
    ----------
    n_cal : int
        Number of calibration units (not windows or cycles).
    alpha : float, default 0.10
        Total miscoverage.
    min_units : int, default 60
        Threshold for the asymmetric split.

    Returns
    -------
    (float, float)
        ``(alpha_lo, alpha_hi)``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_cal >= min_units:
        lo, hi = round(LOWER_SHARE * alpha, 12), round((1 - LOWER_SHARE) * alpha, 12)
        if is_finite_split(n_cal, lo, hi):
            return lo, hi
    half = round(alpha / 2, 12)
    return half, half


def quantile_levels(alpha_lo: float, alpha_hi: float) -> tuple[float, float, float]:
    """Base quantile levels of the CQR model: ``(alpha_lo, 0.5, 1 - alpha_hi)``."""
    return alpha_lo, 0.5, round(1.0 - alpha_hi, 12)


def cqr_scores(q_lo: ArrayLike, q_hi: ArrayLike, y: ArrayLike) -> tuple[F64, F64]:
    """One-sided CQR scores ``(q_lo - y, y - q_hi)``."""
    lo, hi, t = (np.asarray(a, dtype=np.float64) for a in (q_lo, q_hi, y))
    return lo - t, t - hi


def _kth_smallest_union(base: F64, shifts: list[F64], k: int, sign: float) -> F64:
    """``k``-th smallest of ``{base[f, j] + sign * s : s in shifts[f]}`` for every column j.

    ``base`` is ``[K, n]`` (one row per fold), ``shifts[f]`` the sorted scores of fold ``f``.
    Exact: a bisection on the value narrows each column to the true order statistic, which
    is then snapped to the largest candidate at or below the bracket's upper end.
    """
    n_test = base.shape[1]
    sizes = [len(s) for s in shifts]

    def count_le(t: F64) -> I64:
        c = np.zeros(n_test, dtype=np.int64)
        for f, s in enumerate(shifts):
            if not len(s):
                continue
            if sign > 0:  # base + s <= t  <=>  s <= t - base
                c += np.searchsorted(s, t - base[f], side="right")
            else:  # base - s <= t  <=>  s >= base - t
                c += sizes[f] - np.searchsorted(s, base[f] - t, side="left")
        return c

    lows = np.full(n_test, np.inf)
    highs = np.full(n_test, -np.inf)
    for f, s in enumerate(shifts):
        if not len(s):
            continue
        a, b = (base[f] + sign * s[0], base[f] + sign * s[-1])
        lows = np.minimum(lows, np.minimum(a, b))
        highs = np.maximum(highs, np.maximum(a, b))
    # count(lo) = 0 < k <= count(hi) = n; the margins absorb rounding in t - base
    lo, hi = lows - 1.0, highs + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        ok = count_le(mid) >= k
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
        if np.all(hi - lo <= 1e-12 * np.maximum(1.0, np.abs(hi))):
            break
    # snap: the order statistic is the largest candidate value <= hi (tolerance for rounding)
    hi = hi + 1e-9 * np.maximum(1.0, np.abs(hi))
    best = np.full(n_test, -np.inf)
    for f, s in enumerate(shifts):
        if not len(s):
            continue
        if sign > 0:
            j = np.searchsorted(s, hi - base[f], side="right") - 1
            ok = j >= 0
            v = np.where(ok, base[f] + s[np.clip(j, 0, None)], -np.inf)
        else:
            j = np.searchsorted(s, base[f] - hi, side="left")
            ok = j < len(s)
            v = np.where(ok, base[f] - s[np.clip(j, None, len(s) - 1)], -np.inf)
        best = np.maximum(best, v)
    return best


def cv_plus_bounds(
    q_lo: ArrayLike,
    q_hi: ArrayLike,
    s_lo: ArrayLike,
    s_hi: ArrayLike,
    score_fold: ArrayLike,
    alpha_lo: float,
    alpha_hi: float,
) -> tuple[F64, F64]:
    """CV+ conformalized quantile interval, each tail calibrated separately.

    Parameters
    ----------
    q_lo, q_hi : array-like
        Fold models' quantile predictions on the test points, ``[K, n_test]`` (a 1-D array is
        one fold, i.e. split CQR).
    s_lo, s_hi : array-like
        Calibration scores ``[n]`` (:func:`cqr_scores` of each score's own fold model).
    score_fold : array-like of int
        Fold ``k(i)`` in ``0..K-1`` whose model produced score ``i`` (never trained on its unit).
    alpha_lo, alpha_hi : float
        Lower- and upper-tail miscoverage.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Lower and upper bounds ``[n_test]``; ``-inf`` / ``+inf`` when ``n`` is too small for a
        finite rank.
    """
    ql = np.atleast_2d(np.asarray(q_lo, dtype=np.float64))
    qh = np.atleast_2d(np.asarray(q_hi, dtype=np.float64))
    sl = np.asarray(s_lo, dtype=np.float64)
    sh = np.asarray(s_hi, dtype=np.float64)
    fold = np.asarray(score_fold, dtype=np.int64)
    if ql.shape != qh.shape:
        raise ValueError("q_lo and q_hi must have the same shape")
    if not (len(sl) == len(sh) == len(fold)):
        raise ValueError("scores and folds must align")
    k_folds, n_test = ql.shape
    if len(fold) and (fold.min() < 0 or fold.max() >= k_folds):
        raise ValueError(f"score folds must lie in 0..{k_folds - 1}")
    n = len(sl)
    r_lo, r_hi = lower_rank(n, alpha_lo), upper_rank(n, alpha_hi)
    lo_sorted = [np.sort(sl[fold == f]) for f in range(k_folds)]
    hi_sorted = [np.sort(sh[fold == f]) for f in range(k_folds)]
    lower = np.full(n_test, -np.inf) if r_lo < 1 else _kth_smallest_union(ql, lo_sorted, r_lo, -1.0)
    upper = np.full(n_test, np.inf) if r_hi > n else _kth_smallest_union(qh, hi_sorted, r_hi, 1.0)
    return lower, upper


def split_bounds(
    q_lo: ArrayLike,
    q_hi: ArrayLike,
    s_lo: ArrayLike,
    s_hi: ArrayLike,
    alpha_lo: float,
    alpha_hi: float,
) -> tuple[F64, F64]:
    """Split CQR: one model's quantiles shifted by the pooled scores' finite-sample quantiles.

    Equal to :func:`cv_plus_bounds` with a single fold, in closed form.
    """
    sl = np.sort(np.asarray(s_lo, dtype=np.float64))
    sh = np.sort(np.asarray(s_hi, dtype=np.float64))
    n = len(sl)
    r_lo, r_hi = lower_rank(n, alpha_lo), upper_rank(n, alpha_hi)
    ql = np.asarray(q_lo, dtype=np.float64)
    qh = np.asarray(q_hi, dtype=np.float64)
    # k-th smallest of q - s  =  q - (k-th largest of s)
    lower = ql - sl[n - r_lo] if r_lo >= 1 else np.full(ql.shape, -np.inf)
    upper = qh + sh[r_hi - 1] if r_hi <= n else np.full(qh.shape, np.inf)
    return lower, upper


def one_cycle_per_unit(unit: ArrayLike, rng: np.random.Generator) -> I64:
    """Indices of one uniformly random row per unit (sorted by position).

    Parameters
    ----------
    unit : array-like of int
        Unit of every eligible row (calibration cycles).
    rng : numpy.random.Generator
        Draw generator.

    Returns
    -------
    numpy.ndarray
        One row index per distinct unit.
    """
    u = np.asarray(unit)
    if u.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(u, kind="stable")
    _, start, counts = np.unique(u[order], return_index=True, return_counts=True)
    pick = start + (rng.random(len(counts)) * counts).astype(np.int64)
    return np.sort(order[np.minimum(pick, start + counts - 1)]).astype(np.int64)


def gaussian_interval(
    mean: ArrayLike, std: ArrayLike, alpha_lo: float, alpha_hi: float
) -> tuple[F64, F64]:
    """``mean - z_{1-alpha_lo} std`` and ``mean + z_{1-alpha_hi} std`` (uncalibrated)."""
    m = np.asarray(mean, dtype=np.float64)
    s = np.asarray(std, dtype=np.float64)
    nd = NormalDist()
    return m - nd.inv_cdf(1 - alpha_lo) * s, m + nd.inv_cdf(1 - alpha_hi) * s


@dataclass(frozen=True)
class IntervalMetrics:
    """Interval quality on a set of rows."""

    n: int
    coverage: float
    lower_violation: float
    upper_violation: float
    mean_width: float
    share_infinite: float
    buckets: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for JSON."""
        return {
            "n": self.n,
            "coverage": self.coverage,
            "lower_violation": self.lower_violation,
            "upper_violation": self.upper_violation,
            "mean_width": self.mean_width,
            "share_infinite": self.share_infinite,
            "buckets": self.buckets,
        }


def bucket_label(lo: float, hi: float) -> str:
    """``"0-10"``, ``"10-30"``, ``"30+"``."""
    return f"{lo:g}+" if math.isinf(hi) else f"{lo:g}-{hi:g}"


def interval_metrics(
    y: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    rul_for_bucket: ArrayLike | None = None,
    buckets: Sequence[tuple[float, float]] = BUCKETS,
) -> IntervalMetrics:
    """Coverage, one-sided violations, width and coverage by true-RUL bucket.

    Parameters
    ----------
    y : array-like
        Truth the interval is scored against (capped or uncapped).
    lower, upper : array-like
        Interval bounds (may be infinite).
    rul_for_bucket : array-like or None
        True RUL used to assign buckets (``y`` if None); buckets are ``[lo, hi)``.
    buckets : sequence of (float, float)
        Bucket edges.

    Returns
    -------
    IntervalMetrics
        Width is averaged over finite intervals only; ``share_infinite`` says how many are not.
    """
    t, lo, hi = (np.asarray(a, dtype=np.float64).reshape(-1) for a in (y, lower, upper))
    if not (t.shape == lo.shape == hi.shape) or t.size == 0:
        raise ValueError("y, lower and upper must be non-empty and aligned")
    below, above = t < lo, t > hi
    cov = ~(below | above)
    width = hi - lo
    finite = np.isfinite(width)
    rb = t if rul_for_bucket is None else np.asarray(rul_for_bucket, dtype=np.float64).reshape(-1)
    out_b: dict[str, dict[str, float]] = {}
    for b_lo, b_hi in buckets:
        m = (rb >= b_lo) & (rb < b_hi)
        out_b[bucket_label(b_lo, b_hi)] = {
            "n": int(m.sum()),
            "coverage": float(cov[m].mean()) if m.any() else float("nan"),
            "lower_violation": float(below[m].mean()) if m.any() else float("nan"),
        }
    return IntervalMetrics(
        n=int(t.size),
        coverage=float(cov.mean()),
        lower_violation=float(below.mean()),
        upper_violation=float(above.mean()),
        mean_width=float(width[finite].mean()) if finite.any() else float("inf"),
        share_infinite=float((~finite).mean()),
        buckets=out_b,
    )


def cluster_bootstrap_ci(
    covered: ArrayLike,
    unit: ArrayLike,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, float]:
    """Percentile CI of coverage, resampling whole units with replacement.

    Parameters
    ----------
    covered : array-like of float
        Per-row coverage indicator (or a mean of indicators over seeds/draws).
    unit : array-like
        Unit of every row (the resampling cluster).
    n_boot : int, default 2000
    seed : int, default 0
    level : float, default 0.95

    Returns
    -------
    dict
        ``estimate``, ``lo``, ``hi``, ``n_units``, ``n_boot``.
    """
    c = np.asarray(covered, dtype=np.float64).reshape(-1)
    u = np.asarray(unit).reshape(-1)
    uniq, inv = np.unique(u, return_inverse=True)
    sums = np.bincount(inv.reshape(-1), weights=c, minlength=len(uniq))
    counts = np.bincount(inv.reshape(-1), minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    a = (1 - level) / 2
    return {
        "estimate": float(c.mean()),
        "lo": float(np.quantile(boot, a)),
        "hi": float(np.quantile(boot, 1 - a)),
        "n_units": int(len(uniq)),
        "n_boot": int(n_boot),
    }

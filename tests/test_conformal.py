"""Conformal intervals (SPEC §6, §11): alpha rule, ranks, CV+, one cycle per unit, coverage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aerosentinel.uncertainty import conformal as cf


@pytest.mark.parametrize(
    ("n_cal", "expected"),
    [
        (59, (0.05, 0.05)),
        (60, (0.02, 0.08)),
        (45, (0.05, 0.05)),
        (260, (0.02, 0.08)),
        (6, (0.05, 0.05)),
    ],
)
def test_alpha_rule_at_090(n_cal: int, expected: tuple[float, float]) -> None:
    assert cf.alpha_split(n_cal) == expected


def test_alpha_rule_generalizes_and_stays_finite() -> None:
    assert cf.alpha_split(260, 0.20) == (0.04, 0.16)
    assert cf.alpha_split(260, 0.05) == (0.01, 0.04)
    # asymmetric at alpha = 0.05 needs n >= 99 for a finite lower bound: fall back to symmetric
    assert cf.alpha_split(80, 0.05) == (0.025, 0.025)
    assert cf.alpha_split(30, 0.20) == (0.1, 0.1)


def test_ranks_and_finiteness() -> None:
    # SPEC §6: split-conformal at 0.02 is finite only from n = 49
    assert cf.lower_rank(48, 0.02) == 0 and cf.lower_rank(49, 0.02) == 1
    assert cf.upper_rank(19, 0.05) == 19 and cf.upper_rank(18, 0.05) == 19  # > n -> inf
    assert cf.is_finite_split(60, 0.02, 0.08)
    assert not cf.is_finite_split(10, 0.05, 0.05)


def _brute_cv_plus(
    ql: np.ndarray,
    qh: np.ndarray,
    sl: np.ndarray,
    sh: np.ndarray,
    fold: np.ndarray,
    a_lo: float,
    a_hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(sl)
    r_lo, r_hi = cf.lower_rank(n, a_lo), cf.upper_rank(n, a_hi)
    lo, hi = [], []
    for j in range(ql.shape[1]):
        vl = np.sort(ql[fold, j] - sl)
        vh = np.sort(qh[fold, j] + sh)
        lo.append(vl[r_lo - 1] if r_lo >= 1 else -np.inf)
        hi.append(vh[r_hi - 1] if r_hi <= n else np.inf)
    return np.array(lo), np.array(hi)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cv_plus_matches_brute_force(seed: int) -> None:
    rng = np.random.default_rng(seed)
    k, n, m = 4, 37, 25
    ql = rng.normal(size=(k, m)) * 5
    qh = ql + rng.uniform(1, 3, size=(k, m))
    fold = rng.integers(0, k, size=n)
    sl, sh = rng.normal(size=n) * 2, rng.normal(size=n) * 2
    sl[:3] = sl[3]  # ties
    for a_lo, a_hi in ((0.05, 0.05), (0.1, 0.2), (0.02, 0.08)):
        got = cf.cv_plus_bounds(ql, qh, sl, sh, fold, a_lo, a_hi)
        want = _brute_cv_plus(ql, qh, sl, sh, fold, a_lo, a_hi)
        np.testing.assert_allclose(got[0], want[0], rtol=0, atol=1e-9)
        np.testing.assert_allclose(got[1], want[1], rtol=0, atol=1e-9)


def test_split_equals_single_fold_cv_plus_and_infinite_when_small() -> None:
    rng = np.random.default_rng(3)
    q = rng.normal(size=20)
    sl, sh = rng.normal(size=30), rng.normal(size=30)
    a = cf.split_bounds(q, q + 1, sl, sh, 0.1, 0.1)
    b = cf.cv_plus_bounds(q, q + 1, sl, sh, np.zeros(30, int), 0.1, 0.1)
    np.testing.assert_allclose(a[0], b[0], atol=1e-9)
    np.testing.assert_allclose(a[1], b[1], atol=1e-9)
    lo, hi = cf.split_bounds(q, q + 1, sl[:5], sh[:5], 0.05, 0.05)
    assert np.isneginf(lo).all() and np.isposinf(hi).all()


def test_one_cycle_per_unit() -> None:
    unit = np.array([3, 3, 3, 7, 7, 9, 3, 9, 9, 9])
    picks = [cf.one_cycle_per_unit(unit, np.random.default_rng(s)) for s in range(30)]
    for p in picks:
        assert sorted(unit[p].tolist()) == [3, 7, 9]  # exactly one per unit, every unit
    again = cf.one_cycle_per_unit(unit, np.random.default_rng(0))
    np.testing.assert_array_equal(picks[0], again)  # reproducible
    assert len({tuple(p) for p in picks}) > 1  # varies across draws


def test_interval_metrics_by_hand() -> None:
    y = np.array([5.0, 12.0, 40.0, 25.0])
    lo = np.array([6.0, 10.0, 30.0, -np.inf])
    hi = np.array([9.0, 15.0, 35.0, 30.0])
    m = cf.interval_metrics(y, lo, hi)
    assert m.coverage == 0.5 and m.lower_violation == 0.25 and m.upper_violation == 0.25
    assert m.mean_width == pytest.approx((3 + 5 + 5) / 3) and m.share_infinite == 0.25
    assert m.buckets["0-10"] == {"n": 1, "coverage": 0.0, "lower_violation": 1.0}
    assert m.buckets["10-30"]["coverage"] == 1.0 and m.buckets["30+"]["coverage"] == 0.0


def test_gaussian_interval_and_bootstrap() -> None:
    lo, hi = cf.gaussian_interval([10.0], [2.0], 0.05, 0.05)
    assert lo[0] == pytest.approx(10 - 1.6448536 * 2, abs=1e-6)
    assert hi[0] == pytest.approx(10 + 1.6448536 * 2, abs=1e-6)
    ci = cf.cluster_bootstrap_ci(np.r_[np.ones(10), np.zeros(10)], np.repeat([1, 2], 10), 500)
    assert ci["estimate"] == 0.5 and ci["n_units"] == 2 and 0 <= ci["lo"] <= ci["hi"] <= 1


@pytest.mark.slow
def test_synthetic_exchangeable_coverage_within_3pts() -> None:
    """SPEC §11: on exchangeable data, CQR coverage is within ±3 % of target over 200 trials."""
    rng = np.random.default_rng(0)
    covs_split, covs_cv = [], []
    a_lo, a_hi = cf.alpha_split(100)
    for _ in range(200):
        x = rng.uniform(0, 10, 600)
        y = x + rng.normal(0, 1 + 0.2 * x)
        # deliberately mis-specified base quantiles (too narrow): conformal must fix them
        q_lo, q_hi = x - 0.5, x + 0.5
        cal, test = slice(0, 100), slice(100, 600)
        sl, sh = cf.cqr_scores(q_lo[cal], q_hi[cal], y[cal])
        lo, hi = cf.split_bounds(q_lo[test], q_hi[test], sl, sh, a_lo, a_hi)
        covs_split.append(cf.interval_metrics(y[test], lo, hi).coverage)
        fold = np.arange(100) % 5  # CV+ with identical fold models reduces to split CQR
        lo2, hi2 = cf.cv_plus_bounds(
            np.tile(q_lo[test], (5, 1)), np.tile(q_hi[test], (5, 1)), sl, sh, fold, a_lo, a_hi
        )
        covs_cv.append(cf.interval_metrics(y[test], lo2, hi2).coverage)
    target = 1 - cf.ALPHA
    assert abs(np.mean(covs_split) - target) <= 0.03
    assert abs(np.mean(covs_cv) - target) <= 0.03
    assert not math.isnan(np.mean(covs_cv))

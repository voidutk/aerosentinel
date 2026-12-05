"""Maintenance policy simulator (SPEC §7 and §11, Phase 5 RUL-semantics amendment)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from aerosentinel.decision import policy as pol
from synth import load_script

LEAD = 5


def _frame(
    unit_key: int, t_fail: int, med_bias: float = 0.0, lo_gap: float = 3.0, ds: str = "DS01"
) -> pd.DataFrame:
    cycles = np.arange(pol.FIRST_DECISION_CYCLE, t_fail + 1)
    rul = (t_fail - cycles).astype(np.float64)
    return pd.DataFrame(
        {
            "dataset": ds,
            "unit_key": unit_key,
            "cycle": cycles,
            "y_uncapped": rul,
            "med": rul + med_bias,
            "lo": rul + med_bias - lo_gap,
            "alpha": 0.1,
            "draw": 0,
        }
    )


def _set(frame: pd.DataFrame, source: pol.Source = "dev_oof", test=(901,)) -> pol.PredictionSet:
    units = frozenset(int(u) for u in frame["unit_key"].unique())
    return pol.PredictionSet(frame, source, frozenset(test), units)


@pytest.fixture
def fleet() -> list[pol.Trajectory]:
    return pol.trajectories(
        pd.concat([_frame(101, 60), _frame(102, 75), _frame(103, 90)], ignore_index=True)
    )


CM = pol.CostModel(c_p=1.0, c_f=10.0, waste_per_cycle=0.01)


def test_failure_boundary_follows_rul_semantics() -> None:
    # removal at t_fail is safe with zero waste; one cycle later fails
    assert pol.simulate(1, 55, 60, LEAD) == pol.Outcome(1, 55, 60, False, 0)
    assert pol.simulate(1, 56, 60, LEAD).failed
    assert pol.simulate(1, 40, 60, LEAD) == pol.Outcome(1, 40, 45, False, 15)
    assert pol.simulate(1, None, 60, LEAD).failed


def test_oracle_has_zero_failures_and_zero_waste(fleet: list[pol.Trajectory]) -> None:
    outs = pol.run_oracle(fleet, LEAD)
    for t, o in zip(fleet, outs, strict=True):
        assert o.decision_cycle == t.t_fail - LEAD and o.removal_cycle == t.t_fail
    s = pol.summarize(outs, CM)
    assert s["n_failures"] == 0 and s["mean_waste"] == 0 and s["cost_per_engine"] == CM.c_p


def test_never_remove_fails_every_engine(fleet: list[pol.Trajectory]) -> None:
    s = pol.summarize(pol.run_never(fleet), CM)
    assert s["failure_rate"] == 1.0 and s["cost_per_engine"] == CM.c_f


def test_exact_lower_bound_policy_is_safe_and_wastes_nothing(fleet: list[pol.Trajectory]) -> None:
    # lo == true RUL: trigger when RUL <= L, i.e. at t_fail - L -> removal at t_fail
    exact = pol.trajectories(_frame(1, 70, lo_gap=0.0))
    o = pol.run_threshold(exact, "lo", LEAD, LEAD)[0]
    assert not o.failed and o.waste == 0


def test_no_decision_before_cycle_6() -> None:
    cycles = np.arange(1, 20)
    signal = np.zeros(len(cycles))  # would trigger at once
    assert pol.threshold_decision(cycles, signal, 5.0) == pol.FIRST_DECISION_CYCLE
    with pytest.raises(ValueError):
        pol.fixed_interval_decision(10, LEAD)  # decision at cycle 5
    with pytest.raises(ValueError):
        pol.threshold_decision(np.array([7, 6]), np.zeros(2), 0.0)


def test_decision_ignores_rows_after_the_trigger() -> None:
    cycles = np.arange(6, 40)
    sig = np.linspace(30, -3, len(cycles))
    d = pol.threshold_decision(cycles, sig, 5.0)
    assert d is not None
    future = sig.copy()
    future[cycles > d] = np.random.default_rng(0).normal(100, 50, (cycles > d).sum())
    assert pol.threshold_decision(cycles, future, 5.0) == d


def test_cost_hand_examples() -> None:
    cm = pol.CostModel.from_ratio(50, typical_life=80)
    assert cm.c_f == 50 and cm.waste_per_cycle == pytest.approx(1 / 80)
    assert pol.cost(pol.Outcome(1, 30, 35, False, 20), cm) == pytest.approx(1 + 20 / 80)
    assert pol.cost(pol.Outcome(1, 60, 65, True, 0), cm) == 50


def test_point_and_conformal_policies(fleet: list[pol.Trajectory]) -> None:
    # unbiased median, margin 4: trigger at RUL = L + 4 -> waste 4
    point = pol.summarize(pol.run_threshold(fleet, "med", LEAD + 4, LEAD), CM)
    assert point["n_failures"] == 0 and point["mean_waste"] == 4
    # lower bound 3 cycles below the truth: waste 3
    conf = pol.summarize(pol.run_threshold(fleet, "lo", LEAD, LEAD), CM)
    assert conf["n_failures"] == 0 and conf["mean_waste"] == 3


def test_tune_fixed_interval_per_group_and_pooled() -> None:
    lifetimes = {1: 60, 2: 64, 3: 90, 4: 94}
    groups = {1: "A", 2: "A", 3: "B", 4: "B"}
    per = pol.tune_fixed_interval(lifetimes, groups, CM, LEAD)
    # removing at the group's shortest life costs 1 + small waste; anything later fails
    assert per["A"]["t_star"] == 60 and per["B"]["t_star"] == 90
    pooled = pol.tune_fixed_interval(lifetimes, None, CM, LEAD)
    assert set(pooled) == {pol.POOLED} and pooled[pol.POOLED]["t_star"] == 60
    # cheap failures: failing one of two engines beats wasting 30 cycles on both
    cheap = pol.CostModel(1.0, 1.05, 0.05)
    assert pol.tune_fixed_interval({1: 60, 2: 90}, None, cheap, LEAD)["pooled"]["t_star"] == 90


def test_tune_fixed_interval_rejects_test_units() -> None:
    with pytest.raises(ValueError, match="test units"):
        pol.tune_fixed_interval({1: 60, 2: 70}, None, CM, LEAD, test_units=frozenset({2}))


def test_censored_units_reach_the_cap() -> None:
    frame = pd.concat([_frame(101, 60), _frame(102, 100), _frame(103, 99)])
    assert pol.censored_units(frame, 100) == [102]
    assert pol.censored_units(frame, None) == []


def test_tie_breaks() -> None:
    # zero waste cost: every safe T* ties -> the smallest; every safe margin ties -> the largest
    free = pol.CostModel(1.0, 10.0, 0.0)
    assert pol.tune_fixed_interval({1: 60}, None, free, LEAD)["pooled"]["t_star"] == 6 + LEAD
    ps = _set(_frame(101, 60))
    assert pol.tune_margin(ps, free, LEAD, range(-5, 11))["margin"] == 10


def test_tune_margin_on_biased_oof_predictions() -> None:
    # median over-predicts by 4: a margin below 4 fails; 4 is the cheapest safe margin
    ps = _set(pd.concat([_frame(101, 60, med_bias=4), _frame(102, 80, med_bias=4)]))
    res = pol.tune_margin(ps, CM, LEAD, range(-5, 21))
    assert res["margin"] == 4 and res["curve"][3] > res["curve"][4]


def test_tuning_rejects_non_oof_predictions() -> None:
    frame = _frame(101, 60)
    for source in ("test", "in_sample"):
        with pytest.raises(ValueError, match="out-of-fold"):
            pol.tune_margin(_set(frame, source), CM, LEAD, range(0, 5))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="out-of-fold"):
            pol.select_alpha({0.1: [_set(frame, source)]}, CM, LEAD)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="test units"):
        pol.tune_margin(_set(frame, test=(101,)), CM, LEAD, range(0, 5))
    not_held = pol.PredictionSet(frame, "dev_oof", frozenset(), frozenset({999}))
    with pytest.raises(ValueError, match="out-of-fold"):
        pol.tune_margin(not_held, CM, LEAD, range(0, 5))


def test_prediction_set_holds_one_draw() -> None:
    f = pd.concat([_frame(101, 60), _frame(101, 60).assign(draw=1)])
    with pytest.raises(ValueError, match="draw"):
        _set(f)


def test_select_alpha_prefers_the_cheapest_then_the_smallest() -> None:
    safe = _set(_frame(101, 60, lo_gap=10))  # waste 10
    tight = _set(_frame(101, 60, lo_gap=2))  # waste 2
    risky = _set(_frame(101, 60, lo_gap=-3))  # fails
    res = pol.select_alpha({0.05: [safe], 0.1: [tight], 0.2: [risky]}, CM, LEAD)
    assert res["alpha"] == 0.1
    tie = pol.select_alpha({0.05: [tight], 0.1: [tight]}, CM, LEAD)
    assert tie["alpha"] == 0.05


def test_trajectories_reject_inconsistent_truth() -> None:
    f = _frame(101, 60)
    f.loc[f.index[3], "y_uncapped"] += 1
    with pytest.raises(ValueError, match="t_fail"):
        pol.trajectories(f)


def test_paired_saving_hand_case() -> None:
    base = np.array([1.2, 1.4, 1.0, 1.4])
    policy = np.array([1.1, 1.1, 1.0, 1.2])
    oracle = np.ones(4)
    s = pol.paired_saving(base, policy, oracle, n_boot=500, seed=0)
    assert s["absolute"]["estimate"] == pytest.approx(0.15)
    assert s["pct_of_base"]["estimate"] == pytest.approx(100 * 0.15 / 1.25)
    assert s["pct_of_excess"]["estimate"] == pytest.approx(60.0)
    assert s["absolute"]["lo"] >= 0 and s["absolute"]["lo"] <= 0.15 <= s["absolute"]["hi"]
    # paired: identical policies give a degenerate zero interval
    z = pol.paired_saving(base, base, oracle, n_boot=200)
    assert z["absolute"]["lo"] == z["absolute"]["hi"] == 0.0


def test_bootstrap_means_are_paired() -> None:
    bt = pol.bootstrap_means({"a": np.arange(5.0), "b": np.arange(5.0) + 1}, n_boot=100)
    np.testing.assert_allclose(bt["b"] - bt["a"], 1.0)
    with pytest.raises(ValueError):
        pol.bootstrap_means({"a": np.ones(3), "b": np.ones(4)})


# --- pipeline end to end on synthetic Phase 4 outputs -----------------------------------------


def _write_source(root: Path, name: str, seeds=(0, 1), draws: int = 3) -> None:
    dev = {101: 60, 102: 70, 103: 80, 201: 65, 202: 75, 203: 85}
    test = {104: 66, 105: 78, 204: 72}
    grid = (0.05, 0.1, 0.2)
    per_seed = []
    for s in seeds:
        rng = np.random.default_rng(s)
        files: dict[str, Any] = {}
        for split, units in (("dev_oof", dev), ("test", test)):
            blocks = []
            for u, tf in units.items():
                f = _frame(u, tf, med_bias=float(rng.normal(0, 2)), ds=f"DS0{u // 100}")
                for a in grid:
                    for r in range(draws):
                        width = 6.0 * (0.1 / a) ** 0.3 + 0.3 * r
                        blocks.append(f.assign(lo=f["med"] - width, alpha=a, draw=r))
            path = root / "outputs" / "runs" / name / f"seed_{s}" / "intervals"
            path.mkdir(parents=True, exist_ok=True)
            pd.concat(blocks, ignore_index=True).to_parquet(path / f"cqr_unit_{split}.parquet")
            files[split] = {"path": str((path / f"cqr_unit_{split}.parquet").relative_to(root))}
        per_seed.append({"seed": s, "interval_files": {"cqr_unit": files}})
    doc = {
        "seeds": list(seeds),
        "test_units": sorted(test),
        "folds": [{"held_units": [101, 201, 102]}, {"held_units": [202, 103, 203]}],
        "per_seed": per_seed,
        "eval_git": {"sha": "abc"},
        "train_commit": {"shas": ["abc"]},
        "alpha_lo": 0.05,
        "alpha_hi": 0.05,
        "n_cal_units": 6,
    }
    (root / "reports" / "results").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "results" / f"{name}.json").write_text(json.dumps(doc))


def test_pipeline_end_to_end_tables_and_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aerosentinel.pipelines import policy as pp

    _write_source(tmp_path, "synthetic-src")
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(tmp_path))
    cfg = pp.load_policy_cfg(Path(__file__).resolve().parents[1] / "configs/policy/ncmapss.yaml")
    cfg.n_boot = 200
    cfg.censor_at_cycle = 85  # dev unit 203 (t_fail 85) is right-censored
    st = OmegaConf.create(
        {"dataset": "ncmapss-pooled", "source": "synthetic-src", "method": "cqr_unit",
         "illustrative": False}
    )  # fmt: skip
    prov = {"preregistration_commit": None, "eval_git": {"allow_dirty": True}}
    docs = [pp.simulate_setting(cfg, st, float(r), prov) for r in cfg.cost_ratios]
    d = docs[1]
    assert d["experiment"] == "ncmapss-pooled_lgbm_policy-cqr-unit-cf10-l5"
    test = d["results"]["test"]
    assert set(test["policies"]) == set(pp.POLICIES)
    assert test["policies"]["oracle"]["failure_rate"]["mean"] == 0
    assert test["policies"]["conformal_a10"]["n_runs"] == 2 * 3  # seeds x draws
    assert set(d["tuned"]["fixed_subset"]) == {"DS01", "DS02"}
    assert d["tuned"]["fixed_subset"]["DS01"]["t_star"] <= 60  # shortest DS01 dev life
    # tuning never saw test units
    assert not set(d["dev_units"]) & set(d["test_units"])
    assert d["censoring"]["dev_units"] == [203] and d["censoring"]["test_units"] == []
    assert 203 not in d["dev_units"] and d["tuned"]["fixed_subset"]["DS02"]["n_units"] == 2
    sv = test["savings"]["conformal_a10"]["fixed_subset"]["absolute"]
    assert sv["lo"] <= sv["estimate"] <= sv["hi"]

    mt = load_script("make_tables")
    for build in (
        mt.render_policy_glance,
        mt.render_policy,
        mt.render_policy_savings,
        mt.render_policy_alpha,
    ):
        text = build(docs)
        assert "Pending" not in text and "|" in text
    assert mt.render_policy([]) == mt.POLICY_PENDING
    assert "Pending" in mt.render_policy_censoring([]) and "Pending" in mt.render_policy_diag([])
    assert all(mt.is_policy(r) for r in docs)
    assert mt.is_policy({"protocol": "policy-diag"}) and not mt.is_policy({"protocol": {}})
    rep = load_script("make_policy_report")
    rep.apply_style()
    rep.save(rep.cost_vs_alpha(docs), tmp_path / "a.png")
    rep.save(rep.failure_vs_waste(docs), tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 0


def test_names() -> None:
    from aerosentinel.pipelines import policy as pp

    assert pp.conformal_name(0.05) == "conformal_a05" and pp.akey(0.1) == "0.10"
    assert pp.experiment_name("ncmapss-ds02", "cqr_split", 50.0, 5) == (
        "ncmapss-ds02_lgbm_policy-cqr-split-cf50-l5"
    )

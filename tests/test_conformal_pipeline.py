"""Phase 4 pipeline end to end on synthetic data: folds, out-of-fold quantiles, intervals."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from aerosentinel.pipelines import conformal as pc
from aerosentinel.runs import run_dir
from aerosentinel.uncertainty.conformal import interval_metrics
from aerosentinel.utils import get_paths
from ncmapss_store import build_store, small_cfg
from synth_ncmapss import W_VAR, XS_VAR

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SMALL_CONF = ["conformal.n_draws=3", "conformal.n_boot=50"]
ALLOWED = {
    f"{c}__{s}"
    for c in [*W_VAR, *XS_VAR, *(f"r_{x}" for x in XS_VAR)]
    for s in ("last", "mean", "std", "slope", "min", "max")
}


def _cmapss_cfg(*extra: str) -> DictConfig:
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "experiment=cmapss-fd002_lgbm_cqr-cap125-a10",
                "data.window=10",
                "model.params.n_estimators=30",
                "model.early_stopping_rounds=5",
                "seeds=[0,1]",
                "+allow_dirty=true",
                *SMALL_CONF,
                *extra,
            ],
        )
    OmegaConf.set_struct(cfg, False)
    return cfg


def _train_and_eval(cfg: DictConfig) -> dict[str, Any]:
    for s in cfg.seeds:
        cfg.seed = int(s)
        pc.train_conformal(cfg)
    if str(cfg.protocol) == "conformal":
        return pc.evaluate_conformal(cfg)
    raise AssertionError


def _check_interval_files(doc: dict[str, Any], root: Path, cmapss: bool) -> None:
    """Every saved file exists with the recorded rows and reproduces the JSON coverage."""
    for block in doc["per_seed"]:
        for m, files in block["interval_files"].items():
            for split, rec in files.items():
                if rec["path"] is None:
                    assert m == "ens_uncal" and split == "dev_oof" and rec["reason"]
                    continue
                df = pd.read_parquet(root / rec["path"])
                assert len(df) == rec["rows"] > 0
                assert {"unit", "cycle", "y_capped", "y_uncapped", "lo", "med", "hi"} <= set(df)
                assert {"alpha", "alpha_lo", "alpha_hi", "draw", "dataset"} <= set(df)
                assert not df[["med", "y_capped", "y_uncapped"]].isna().any().any()
                assert not df[["lo", "hi"]].isna().any().any()  # +-inf allowed, never NaN
                if split != "test":
                    continue
                for akey, ms in block["methods"][m].items():
                    sub = df[np.isclose(df["alpha"], float(akey))]
                    if cmapss:
                        sub = sub[sub["is_last"]]
                    for r, met in enumerate(ms):
                        d = sub[sub["draw"] == r]
                        cov = interval_metrics(d["y_capped"], d["lo"], d["hi"]).coverage
                        assert cov == pytest.approx(met["capped"]["coverage"], abs=1e-12)


def test_cmapss_cv_plus_end_to_end(synthetic_root: Path) -> None:
    cfg = _cmapss_cfg()
    doc = _train_and_eval(cfg)
    root = get_paths().root
    # 30 synthetic train units < 60 -> symmetric split; quantile levels follow it
    assert doc["n_cal_units"] == 30 and (doc["alpha_lo"], doc["alpha_hi"]) == (0.05, 0.05)
    assert doc["quantile_levels"] == [0.05, 0.5, 0.95]
    folds = doc["folds"]
    held = [u for f in folds for u in f["held_units"]]
    assert sorted(held) == list(range(1, 31)) and len(held) == len(set(held))
    for f in folds:
        assert not set(f["held_units"]) & (set(f["train_units"]) | set(f["val_units"]))
        assert not set(f["train_units"]) & set(f["val_units"])
    rd = run_dir(get_paths(), str(cfg.name), 0)
    for k, f in enumerate(folds):  # preprocessing fit on the fold's training units only
        with (rd / f"fold_{k}_pre.pkl").open("rb") as fh:
            assert pickle.load(fh).fit_units == f["train_units"]
    assert doc["n_headline_test_rows"] == 12  # last cycle of each synthetic test unit
    assert set(doc["summary"]) == {"cqr_unit", "cqr_split", "qr_uncal", "ens_uncal"}
    assert set(doc["summary"]["cqr_unit"]) == {"0.05", "0.10", "0.20"}
    assert set(doc["summary"]["qr_uncal"]) == {"0.10"}
    _check_interval_files(doc, root, cmapss=True)
    test = pd.read_parquet(root / doc["per_seed"][0]["interval_files"]["cqr_split"]["test"]["path"])
    assert test["is_last"].sum() == 12 * 3  # one per unit per alpha
    t = test[test["is_last"] & np.isclose(test["alpha"], 0.1)]
    assert len(t) == 12 and (t["y_capped"] <= 125).all()


def test_cmapss_test_truth_counts_back_from_the_last_cycle(synthetic_root: Path) -> None:
    cfg = _cmapss_cfg("seeds=[0]")
    doc = _train_and_eval(cfg)
    df = pd.read_parquet(
        get_paths().root / doc["per_seed"][0]["interval_files"]["qr_uncal"]["test"]["path"]
    )
    for _, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        last = g[g["is_last"]].iloc[0]
        np.testing.assert_allclose(
            g["y_uncapped"], last["y_uncapped"] + (last["cycle"] - g["cycle"])
        )


@pytest.fixture(scope="module")
def pooled_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pooled")
    build_store(root, "DS01")
    build_store(root, "DS02")
    return root


def test_pooled_ncmapss_end_to_end(pooled_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(pooled_root))
    cfg = small_cfg(
        "ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10",
        "data.subsets=[DS01,DS02]",
        "conformal.k_folds=3",
        *SMALL_CONF,
    )
    doc = _train_and_eval(cfg)
    keys = [u for f in doc["folds"] for u in f["held_units"]]
    assert sorted(keys) == sorted(
        [100 + u for u in (2, 5, 10, 16, 18, 20)] + [200 + u for u in (2, 5, 10, 16, 18, 20)]
    )
    for f in doc["folds"]:  # stratified: every fold holds out units of both subsets
        assert {k // 100 for k in f["held_units"]} == {1, 2}
    assert doc["n_cal_units"] == 12
    assert set(doc["summary"]) == {"cqr_unit", "cqr_split", "cqr_cycle", "qr_uncal", "ens_uncal"}
    _check_interval_files(doc, pooled_root, cmapss=False)
    rd = run_dir(get_paths(), str(cfg.name), 0)
    meta = json.loads((rd / "train_meta.json").read_text())
    assert set(meta["input_names"]) <= ALLOWED
    with np.load(rd / "oof_per_window.npz") as z:
        q, fold, unit = z["q"], z["fold"], z["unit"]
        cycle = z["cycle"]
    assert (np.diff(q, axis=1) >= 0).all()  # no crossing
    assert cycle.min() >= 6
    for f in doc["folds"]:  # every OOF window came from a model that never saw its unit
        m = np.isin(unit, f["held_units"])
        assert (fold[m] == f["fold"]).all()
    dev = pd.read_parquet(
        pooled_root / doc["per_seed"][0]["interval_files"]["cqr_cycle"]["dev_oof"]["path"]
    )
    assert set(dev["dataset"]) == {"DS01", "DS02"} and dev["unit"].max() < 100


def test_ds02_rotation_is_window_level_only(
    pooled_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AEROSENTINEL_ROOT", str(pooled_root))
    cfg = small_cfg("ncmapss-ds02_lgbm_cqr-single-full-res-cap48-ds10-a10", *SMALL_CONF)
    doc = _train_and_eval(cfg)
    assert set(doc["summary"]) == {"cqr_split", "qr_uncal", "ens_uncal"}
    assert doc["caveat"] == pc.DS02_CAVEAT and doc["k_folds"] == 6
    assert (doc["alpha_lo"], doc["alpha_hi"]) == (0.05, 0.05)
    _check_interval_files(doc, pooled_root, cmapss=False)


def test_leave_unit_out_dev_ignores_the_units_own_scores() -> None:
    rng = np.random.default_rng(0)
    unit = np.repeat([1, 2, 3, 4, 5], 8)
    q = np.sort(rng.normal(20, 3, size=(1, len(unit), 3)), axis=2)
    y = rng.normal(20, 5, size=len(unit))
    dev = pc.Cycles(unit, np.tile(np.arange(8), 5), y, y, q, fold=np.zeros(len(unit), int))
    s = pc.scores_of(q[0], y, np.zeros(len(unit), int), unit)
    base = pc.leave_unit_out_dev(dev, s.lo, s.hi, s.unit, 0.1, 0.1)
    lo2 = s.lo.copy()
    lo2[unit == 3] += 100.0  # perturb unit 3's own scores
    again = pc.leave_unit_out_dev(dev, lo2, s.hi, s.unit, 0.1, 0.1)
    m = unit == 3
    np.testing.assert_array_equal(base.lo[m], again.lo[m])  # unit 3 never sees its own scores
    assert not np.array_equal(base.lo[~m], again.lo[~m])  # the other units do


def test_stratified_folds_cover_each_group_evenly() -> None:
    groups = {"DS01": list(range(101, 107)), "DS03": list(range(301, 310))}
    folds = pc.stratified_unit_folds(groups, 5, seed=0)
    flat = [u for f in folds for u in f]
    assert sorted(flat) == sorted(groups["DS01"] + groups["DS03"])
    assert max(map(len, folds)) - min(map(len, folds)) <= 1
    for g in groups.values():
        per = [len(set(f) & set(g)) for f in folds]
        assert max(per) - min(per) <= 1


@pytest.mark.slow  # trains 2 x 6 tiny TCNs (~8 min on a busy CPU)
def test_mc_dropout_on_trained_tcn_end_to_end(
    pooled_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from aerosentinel.pipelines import ncmapss as pipe

    monkeypatch.setenv("AEROSENTINEL_ROOT", str(pooled_root))
    src = small_cfg("ncmapss-ds02_tcn_multi-full-res-cap48-ds10")
    for s in src.seeds:
        src.seed = int(s)
        pipe.train_ncmapss(src)
    cfg = small_cfg(
        "ncmapss-ds02_tcn_mcdropout-multi-full-res-cap48-ds10-a10",
        "mc.passes=5",
        "conformal.n_boot=50",
    )
    doc = pc.evaluate_mc_dropout(cfg)
    assert set(doc["summary"]) == {"mc_dropout", "ens_uncal", "ens_all_uncal"}
    assert doc["caveat"] == pc.DS02_CAVEAT and doc["n_cal_units"] == 6
    e = doc["summary"]["ens_all_uncal"]["0.10"]
    assert e["n_members"] == 12 and (e["alpha_lo"], e["alpha_hi"]) == (0.05, 0.05)
    for a in ("0.05", "0.10", "0.20"):
        assert 0.0 <= doc["summary"]["mc_dropout"][a]["coverage"]["mean"] <= 1.0
    _check_interval_files(doc, pooled_root, cmapss=False)
    rec = doc["all_seed_interval_files"]["ens_all_uncal"]["test"]
    df = pd.read_parquet(pooled_root / rec["path"])
    assert len(df) == rec["rows"] == 3 * doc["n_headline_test_rows"]
    assert (df["lo"] <= df["med"]).all() and (df["med"] <= df["hi"]).all()
    d = df[np.isclose(df["alpha"], 0.1)]
    cov = interval_metrics(d["y_capped"], d["lo"], d["hi"]).coverage
    assert cov == pytest.approx(e["coverage"]["mean"], abs=1e-12)
    dev = pd.read_parquet(
        pooled_root / doc["per_seed"][0]["interval_files"]["mc_dropout"]["dev_oof"]["path"]
    )
    assert sorted(dev["unit"].unique()) == [2, 5, 10, 16, 18, 20]


def test_upper_quantile_booster_learns_under_a_capped_target() -> None:
    """Regression test: 40% of targets at the cap must not freeze the upper booster at the cap.

    With LightGBM's default ``boost_from_average`` the start is the marginal 0.92 quantile
    (= the cap), every row gets the same pinball gradient and boosting stops at once.
    """
    rng = np.random.default_rng(0)

    def table(n: int) -> pc.Table:
        x = rng.uniform(0, 1, size=(n, 3)).astype(np.float32)
        y = 200.0 * x[:, 0] + rng.normal(0, 3, n)
        cap = np.minimum(y, 125.0)
        keys = np.arange(n, dtype=np.int64)
        return pc.Table(x, y, cap, keys, keys, ["a", "b", "c"])

    tr, va = table(3000), table(1000)
    params = {"n_estimators": 2000, "learning_rate": 0.05, "num_leaves": 15}
    lo, med, hi = pc.fit_quantile_boosters(tr, va, [0.02, 0.5, 0.92], params, 0, 50)
    assert np.mean(tr.y_cap >= 125.0) > 0.3
    assert hi.best_iteration > 50
    low = va.y_cap < 40
    assert np.median(hi.predict(va.x[low])) < 60  # far below the cap of 125

"""Serving engine: per-cycle CV+ interval, decision rule, attributions, Phase 4 reproduction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aerosentinel.serve.engine import InputRangeError, ServingModel, status_of
from aerosentinel.uncertainty.conformal import cv_plus_bounds
from serve_synth import ENGINES, build_model_dir, raw_windows

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "serve"


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> tuple[ServingModel, dict]:
    out = tmp_path_factory.mktemp("serve") / "model"
    pieces = build_model_dir(out)
    return ServingModel(out), pieces


def test_status_rule() -> None:
    assert status_of(5.0, 5) == ("remove", "pull_now")
    assert status_of(5.01, 5) == ("continue", "plan")
    assert status_of(15.0, 5) == ("continue", "plan")
    assert status_of(15.01, 5) == ("continue", "ok")


def test_interval_is_cv_plus_on_per_cycle_medians(synth: tuple[ServingModel, dict]) -> None:
    m, pieces = synth
    rows = pieces["engines"][ENGINES[0]]
    win = raw_windows(rows, 8)
    sess = m.engine_baseline(ENGINES[0])
    res = m.residuals(sess, win)
    fq = m.fold_quantiles(np.concatenate([win, res], axis=2))
    assert fq.shape == (len(win), 5, 3)
    assert np.all(np.diff(fq, axis=2) >= 0)  # sorted per window, as in Phase 4
    per_cycle = np.median(fq, axis=0)
    cal = pieces["cal"]
    lo, hi = cv_plus_bounds(
        per_cycle[:, :1], per_cycle[:, 2:], cal["s_lo"], cal["s_hi"], cal["fold"], 0.05, 0.05
    )
    r = m.predict_cycle(win, sess, 0.10)
    assert (r.alpha_lo, r.alpha_hi) == (0.05, 0.05)  # 45 calibration units < 60
    assert r.lower == pytest.approx(lo[0]) and r.upper == pytest.approx(hi[0])
    assert r.median == pytest.approx(per_cycle[:, 1].mean())
    assert r.lower <= r.median <= r.upper
    assert r.decision == ("remove" if r.lower <= m.lead else "continue")
    wider = m.predict_cycle(win, sess, 0.05, attribute=False)
    assert wider.lower <= r.lower and wider.upper >= r.upper


def test_attributions_find_the_degraded_sensor(synth: tuple[ServingModel, dict]) -> None:
    m, pieces = synth
    rows = pieces["engines"][ENGINES[1]]
    r = m.predict_cycle(raw_windows(rows, 8), m.engine_baseline(ENGINES[1]), 0.10)
    assert len(r.attributions) == 14
    assert r.attributions[0][0] == "T48"
    assert r.attributions[0][1] > 0  # resetting T48 to healthy raises the predicted RUL
    assert sum(s for _, _, s in r.attributions) == pytest.approx(1.0)


def test_ranges_and_shapes_are_enforced(synth: tuple[ServingModel, dict]) -> None:
    m, pieces = synth
    win = raw_windows(pieces["engines"][ENGINES[0]], 6)
    sess = m.engine_baseline(ENGINES[0])
    bad = win.copy()
    bad[0, 0, 1] = 5.0  # Mach 5
    with pytest.raises(InputRangeError, match="Mach"):
        m.predict_cycle(bad, sess)
    with pytest.raises(ValueError, match="windows must be"):
        m.predict_cycle(win[:, :32], sess)


def test_tampered_model_dir_is_rejected(tmp_path: Path, synth: tuple[ServingModel, dict]) -> None:
    import shutil

    m, _ = synth
    d = tmp_path / "copy"
    shutil.copytree(m.dir, d)
    with (d / "calibration.json").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="checksum"):
        ServingModel(d)


@pytest.mark.slow
@pytest.mark.skipif(not (MODEL_DIR / "manifest.json").is_file(), reason="no exported model")
def test_served_model_reproduces_phase4_intervals() -> None:
    """Engine output = Phase 4 cqr_unit test intervals (seed 0, draw 0, alpha 0.10)."""
    pd = pytest.importorskip("pandas")
    from aerosentinel.serve.replay import EngineRef, cycle_windows, experiment_cfg

    parquet = (
        ROOT / "outputs/runs/ncmapss-pooled_lgbm_cqr-single-full-res-caphs-ds10-a10/seed_0"
        "/intervals/cqr_unit_test.parquet"
    )
    if not parquet.is_file():
        pytest.skip("Phase 4 intervals not available")
    d = pd.read_parquet(parquet)
    d = d[(d.draw == 0) & np.isclose(d.alpha, 0.10)].set_index(["unit_key", "cycle"])
    m = ServingModel(MODEL_DIR)
    cfg = experiment_cfg(m.manifest["experiment"])
    for ref in (EngineRef("DS02", 11), EngineRef("DS05", 7)):
        sess = m.engine_baseline(ref.engine_id)
        for c, win in cycle_windows(cfg, ref):
            r = m.predict_cycle(win, sess, 0.10, attribute=False)
            row = d.loc[(ref.unit_key, c)]
            assert abs(r.lower - row.lo) < 1e-2 and abs(r.upper - row.hi) < 1e-2
            assert abs(r.median - row.med) < 1e-2

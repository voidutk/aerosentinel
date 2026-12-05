"""Torch-free baseline refit (POST /baseline) and the baseline artifact."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from pydantic import ValidationError

from aerosentinel.data.baseline_residuals import BaselineConfig, fit_engine_baseline, residuals
from aerosentinel.serve.baseline_fit import FitConfig, fit_baseline
from aerosentinel.serve.schemas import BaselineArtifact
from serve_synth import engine_rows


def test_fit_config_matches_training_config() -> None:
    train = dataclasses.asdict(BaselineConfig())
    for k, v in dataclasses.asdict(FitConfig()).items():
        assert train[k] == v, k


def test_fit_reads_only_the_first_five_cycles() -> None:
    rows = engine_rows(0)
    cfg = FitConfig(steps=50)
    a = fit_baseline(rows["w"], rows["x_s"], rows["cycle"], cfg)
    later = rows["cycle"] > 5
    xs = rows["x_s"].copy()
    xs[later] = 1e6  # garbage after the baseline cycles
    b = fit_baseline(rows["w"], xs, rows["cycle"], cfg)
    assert a.cycles == b.cycles == [1, 2, 3, 4, 5]
    assert a.n_fit_rows == int((~later).sum())
    for (wa, ba), (wb, bb) in zip(a.weights.layers, b.weights.layers, strict=True):
        assert np.array_equal(wa, wb) and np.array_equal(ba, bb)


def test_fit_quality_is_comparable_to_torch() -> None:
    rows = engine_rows(1)
    steps = 400
    ours = fit_baseline(rows["w"], rows["x_s"], rows["cycle"], FitConfig(steps=steps))
    ref = fit_engine_baseline(rows["w"], rows["x_s"], rows["cycle"], BaselineConfig(steps=steps))
    assert ours.fit_mse <= 2.0 * ref.fit_mse + 1e-3
    late = rows["cycle"] > 5  # the T48 drift shows up in both residuals
    t48 = 2
    r_ours = ours.weights.forward(rows["w"][late], rows["x_s"][late])[:, t48]
    r_ref = residuals(ref, rows["w"][late], rows["x_s"][late])[:, t48]
    assert np.corrcoef(r_ours, r_ref)[0, 1] > 0.95


def test_artifact_round_trip_and_validation() -> None:
    rows = engine_rows(2)
    fit = fit_baseline(rows["w"], rows["x_s"], rows["cycle"], FitConfig(steps=20))
    art = BaselineArtifact.from_weights(
        fit.weights, source="numpy-fit", cycles=fit.cycles, n_fit_rows=fit.n_fit_rows,
        fit_mse=fit.fit_mse,
    )  # fmt: skip
    back = BaselineArtifact.model_validate_json(art.model_dump_json()).to_weights()
    x = fit.weights.forward(rows["w"], rows["x_s"])
    assert np.abs(back.forward(rows["w"], rows["x_s"]) - x).max() < 1e-5

    bad = art.model_dump()
    bad["layers"][1]["weight"] = bad["layers"][1]["weight"][:10]  # breaks the chain
    with pytest.raises(ValidationError):
        BaselineArtifact.model_validate(bad)
    bad = art.model_dump()
    bad["x_std"][0] = -1.0
    with pytest.raises(ValidationError):
        BaselineArtifact.model_validate(bad)
    bad = art.model_dump()
    bad["format"] = "something-else/9"
    with pytest.raises(ValidationError):
        BaselineArtifact.model_validate(bad)

"""Attributions (SPEC §8): component map, TreeSHAP additivity, IG completeness and scope."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from aerosentinel.explain import attributions as at
from aerosentinel.models.heads import build_net
from aerosentinel.pipelines.explain import subsample_per_cycle
from synth_ncmapss import XS_VAR


def test_component_map_covers_every_measured_sensor_once() -> None:
    assert sorted(at.SENSOR_COMPONENT) == sorted(XS_VAR)
    assert set(at.TURBINE_SECTION) <= set(at.SENSOR_COMPONENT)
    assert {at.SENSOR_COMPONENT[s] for s in at.TURBINE_SECTION} == {"HPT", "LPT"}


def test_treeshap_channel_contributions_sum_to_the_prediction() -> None:
    rng = np.random.default_rng(0)
    names = [f"{c}__{s}" for s in ("last", "mean") for c in ("alt", "T48", "r_T48")]
    x = rng.normal(size=(300, len(names))).astype(np.float32)
    y = 3 * x[:, 2] - x[:, 5] + rng.normal(0, 0.1, 300)
    b = lgb.train(
        {"objective": "regression", "verbosity": -1, "num_leaves": 7},
        lgb.Dataset(x, y, feature_name=names),
        30,
    )
    contrib, chans = at.shap_channel_contributions(b, x[:20], names)
    assert chans == ["alt", "T48", "r_T48"] and contrib.shape == (20, 3)
    full = b.predict(x[:20], pred_contrib=True)
    np.testing.assert_allclose(contrib.sum(1) + full[:, -1], b.predict(x[:20]), atol=1e-6)


def test_integrated_gradients_complete_and_only_on_residual_channels() -> None:
    torch.manual_seed(0)
    c, t = 6, 16
    net = build_net(
        "tcn",
        {"hidden": 8, "kernel": 3, "dilations": [1, 2], "dropout": 0.0},
        np.zeros(c, np.float32),
        np.ones(c, np.float32),
        t,
        False,
        0,
    )
    x = np.random.default_rng(0).normal(size=(10, t, c)).astype(np.float32)
    res = [3, 4, 5]
    attr, gap = at.integrated_gradients(net, x, res, n_steps=64, batch=4)
    assert attr.shape == (10, 3)
    assert np.abs(gap).max() < 1e-3  # completeness: sum(attr) = f(x) - f(baseline)
    # channels outside `res` are identical in input and baseline -> no attribution at all
    x2 = x.copy()
    x2[:, :, :3] += 5.0
    with torch.no_grad():
        base = torch.from_numpy(x2.copy())
        base[:, :, res] = 0
        diff = net(torch.from_numpy(x2)) - net(base)
    attr2, _ = at.integrated_gradients(net, x2, res, n_steps=64)
    np.testing.assert_allclose(attr2.sum(1), diff.numpy(), atol=1e-3)


def test_shares_and_turbine_hypothesis() -> None:
    sensors = list(at.SENSOR_COMPONENT)
    mag = pd.DataFrame(
        [[1.0] * 14 + [5.0], [1.0] * 14 + [5.0]],
        columns=[f"r_{s}" for s in sensors] + ["alt"],
        index=[11, 14],
    )
    mag.loc[11, "r_T50"] = 10.0
    sens = at.residual_sensor_shares(mag)
    assert list(sens.columns) == sensors
    np.testing.assert_allclose(sens.sum(axis=1), 1.0)
    h = at.turbine_hypothesis(sens)
    assert h["per_unit"]["11"]["top_sensor"] == "T50" and h["per_unit"]["11"]["top_is_turbine"]
    assert h["chance_share"] == 3 / 14
    assert not h["holds_for_every_unit"]  # unit 14 is flat: top sensor is the first one, P2
    comp = at.component_shares(sens)
    np.testing.assert_allclose(comp.sum(axis=1), 1.0)


def test_per_unit_magnitude_is_mean_of_cycle_medians() -> None:
    attr = np.array([[1.0], [-3.0], [2.0], [10.0]])
    unit = np.array([1, 1, 1, 1])
    cycle = np.array([6, 6, 6, 7])
    m = at.per_unit_magnitude(attr, unit, cycle, ["r_T48"])
    assert m.loc[1, "r_T48"] == (2.0 + 10.0) / 2  # cycle 6 median |.| = 2, cycle 7 = 10


def test_subsample_per_cycle_keeps_at_most_k_spread_windows() -> None:
    unit = np.repeat([1, 2], [20, 3])
    cycle = np.r_[np.repeat([6, 7], 10), [6, 6, 6]]
    idx = subsample_per_cycle(unit, cycle, 4)
    assert len(idx) == 4 + 4 + 3
    first = idx[idx < 10]
    assert first[0] == 0 and first[-1] == 9  # spread from the first to the last window

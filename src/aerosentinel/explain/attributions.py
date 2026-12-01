"""Sensor attributions mapped to engine components (SPEC §8).

- LightGBM: TreeSHAP contributions (LightGBM's own ``pred_contrib``), summed over the
  engineered statistics of each input channel.
- Nets: integrated gradients (captum) on the healthy-baseline **residual** channels. The
  baseline is the same window with the residual channels set to 0, i.e. the engine's own
  healthy baseline, so W and raw X_s receive no attribution and each residual channel's
  attribution measures what its deviation from healthy contributes to the prediction.

Attributions are signed per window and channel (summed over time steps or statistics). For an
ensemble of fold models the signed attributions are averaged first (attribution is linear in
the model), then the magnitude is taken, the per-cycle median over the cycle's windows, and
the per-unit mean over cycles.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from aerosentinel.data.windows import aggregate_per_cycle

F64 = NDArray[np.float64]

#: Measured sensors of N-CMAPSS (Arias Chao et al. 2021, Table 2) and the engine component
#: each one observes. Nc (core speed) is the high-pressure spool, which the HPT drives.
SENSOR_COMPONENT: dict[str, str] = {
    "P2": "fan / inlet",  # total pressure at fan inlet
    "P21": "fan / inlet",  # total pressure at fan outlet
    "P15": "fan / inlet",  # total pressure in bypass duct
    "Nf": "fan / inlet",  # physical fan speed
    "T24": "LPC",  # total temperature at LPC outlet
    "P24": "LPC",  # total pressure at LPC outlet
    "T30": "HPC",  # total temperature at HPC outlet
    "Ps30": "HPC",  # static pressure at HPC outlet
    "P40": "combustor",  # total pressure at burner outlet
    "Wf": "combustor",  # fuel flow
    "Nc": "HP spool",  # physical core speed
    "T48": "HPT",  # total temperature at HPT outlet
    "T50": "LPT",  # total temperature at LPT outlet
    "P50": "LPT",  # total pressure at LPT outlet
}
#: SPEC §8 "turbine section": HPT and LPT outlet temperatures and LPT outlet pressure.
TURBINE_SECTION: tuple[str, ...] = ("T48", "T50", "P50")
RESIDUAL_PREFIX = "r_"


def feature_channel(name: str) -> str:
    """Input channel of an engineered feature: ``"r_T48__slope"`` -> ``"r_T48"``."""
    return name.split("__", 1)[0]


def channel_group(channel: str, w_names: Sequence[str]) -> str:
    """``"W"``, ``"X_s"`` or ``"residuals"``."""
    if channel.startswith(RESIDUAL_PREFIX):
        return "residuals"
    return "W" if channel in w_names else "X_s"


def shap_channel_contributions(
    booster: lgb.Booster, x: NDArray[np.float32], names: Sequence[str]
) -> tuple[F64, list[str]]:
    """TreeSHAP contributions per input channel, ``[N, n_channels]`` (signed).

    Each row plus the expected value (dropped here) sums to the booster's prediction.
    """
    contrib = np.asarray(booster.predict(x, pred_contrib=True), dtype=np.float64)[:, :-1]
    chans = list(dict.fromkeys(feature_channel(n) for n in names))
    pos = {c: i for i, c in enumerate(chans)}
    out = np.zeros((len(x), len(chans)))
    for j, n in enumerate(names):
        out[:, pos[feature_channel(n)]] += contrib[:, j]
    return out, chans


def integrated_gradients(
    net: torch.nn.Module,
    x: NDArray[np.float32],
    attr_channels: Sequence[int],
    n_steps: int = 32,
    batch: int = 256,
) -> tuple[F64, F64]:
    """Integrated gradients of the net's output on ``attr_channels``, summed over time.

    The baseline equals the input except that ``attr_channels`` are 0, so only those channels
    receive attribution.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Attributions ``[N, len(attr_channels)]`` (in the net's output units) and the
        completeness gap ``f(x) - f(baseline) - sum(attr)`` per window.
    """
    from captum.attr import IntegratedGradients

    net.eval()
    ig = IntegratedGradients(net)
    idx = list(attr_channels)
    attrs, gaps = [], []
    for b0 in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[b0 : b0 + batch]))
        base = xb.clone()
        base[:, :, idx] = 0.0
        a = ig.attribute(xb, baselines=base, n_steps=n_steps, method="gausslegendre")
        a_sum = a.sum(dim=1)[:, idx].double()
        with torch.no_grad():
            gap = (net(xb) - net(base)).double() - a_sum.sum(dim=1)
        attrs.append(a_sum.detach().numpy())
        gaps.append(gap.numpy())
    return np.concatenate(attrs), np.concatenate(gaps)


def per_unit_magnitude(
    attr: F64, unit: NDArray[np.int64], cycle: NDArray[np.int64], channels: Sequence[str]
) -> pd.DataFrame:
    """Per-unit mean over cycles of the per-cycle median of ``|attr|`` (rows: units)."""
    u, _, med = aggregate_per_cycle(np.abs(attr), unit, cycle)
    df = pd.DataFrame(np.asarray(med), columns=list(channels))
    df.insert(0, "unit", u)
    return df.groupby("unit").mean()


def shares(mag: pd.DataFrame) -> pd.DataFrame:
    """Rows normalized to sum 1 (share of each channel in a unit's total magnitude)."""
    total = mag.sum(axis=1)
    return mag.div(total.where(total > 0, 1.0), axis=0)


def residual_sensor_shares(mag: pd.DataFrame) -> pd.DataFrame:
    """Shares among the residual channels only, columns renamed to sensor names."""
    res = mag[[c for c in mag.columns if c.startswith(RESIDUAL_PREFIX)]]
    res = res.rename(columns=lambda c: c[len(RESIDUAL_PREFIX) :])
    return shares(res)


def component_shares(sensor_shares: pd.DataFrame) -> pd.DataFrame:
    """Sensor shares summed per component (:data:`SENSOR_COMPONENT`)."""
    comp = sensor_shares.T.groupby(lambda s: SENSOR_COMPONENT[s]).sum().T
    return comp


def turbine_hypothesis(sensor_shares: pd.DataFrame) -> dict[str, Any]:
    """H18 check per unit: the top residual sensor is turbine-section and the turbine group's
    share exceeds its channel share (3 of 14)."""
    chance = len(TURBINE_SECTION) / len(SENSOR_COMPONENT)
    per_unit = {}
    for u, row in sensor_shares.iterrows():
        top = str(row.idxmax())
        tshare = float(row[list(TURBINE_SECTION)].sum())
        per_unit[str(u)] = {
            "top_sensor": top,
            "top_share": float(row.max()),
            "top_is_turbine": top in TURBINE_SECTION,
            "turbine_share": tshare,
            "turbine_share_above_chance": tshare > chance,
            "ranking": [str(s) for s in row.sort_values(ascending=False).index],
        }
    held = all(v["top_is_turbine"] and v["turbine_share_above_chance"] for v in per_unit.values())
    return {"chance_share": chance, "per_unit": per_unit, "holds_for_every_unit": held}

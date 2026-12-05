"""Engineered window features (SPEC §5.1 item 1), in pure numpy.

Kept free of lightgbm and torch so the serving image (onnxruntime only) computes exactly
the features the boosters were trained on. :mod:`aerosentinel.models.lgbm` re-exports them.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
STATS: tuple[str, ...] = ("last", "mean", "std", "slope", "min", "max")


def feature_names(channels: list[str], regime: bool = True) -> list[str]:
    """Feature names, ``<channel>__<stat>`` for each stat and channel, then ``regime_id``.

    ``regime=False`` (N-CMAPSS, which has no operating regimes) omits ``regime_id``.
    """
    names = [f"{c}__{s}" for s in STATS for c in channels]
    return [*names, "regime_id"] if regime else names


def window_features(x: F32, regime_last: NDArray[np.int64] | None = None) -> NDArray[np.float32]:
    """Per-window last, mean, std, slope (least squares), min, max of each channel (+ regime).

    Parameters
    ----------
    x : numpy.ndarray
        Windows [B, T, C].
    regime_last : numpy.ndarray or None
        Regime id at the window end [B] (C-MAPSS); None on N-CMAPSS.

    Returns
    -------
    numpy.ndarray
        Features [B, 6C (+ 1)] in :func:`feature_names` order.
    """
    t = np.arange(x.shape[1], dtype=np.float64)
    tc = t - t.mean()
    xd = x.astype(np.float64)
    slope = np.einsum("t,btc->bc", tc, xd - xd.mean(axis=1, keepdims=True)) / (tc @ tc)
    feats = [xd[:, -1], xd.mean(1), xd.std(1), slope, xd.min(1), xd.max(1)]
    if regime_last is not None:
        feats.append(regime_last[:, None].astype(np.float64))
    return np.concatenate(feats, axis=1).astype(np.float32)

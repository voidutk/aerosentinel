"""Torch-free refit of a per-engine healthy baseline (``POST /baseline``).

A numpy port of :func:`aerosentinel.data.baseline_residuals.fit_engine_baseline`: same rows
(the engine's first 5 distinct cycles, evenly subsampled to at most 20 000), same
standardization, same MLP (4-64-64-14, SiLU), same full-batch Adam with L2 weight decay and
cosine learning-rate decay over 2 000 steps, Kaiming-uniform weights and zero biases.

It is **not bit-identical** to the torch fit: the initial weights come from a numpy
generator and the floating-point order differs, so the fitted function differs slightly.
The effect on predictions is measured by ``scripts/benchmark_serving.py`` and reported in
the README, not assumed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from aerosentinel.serve.onnx_graphs import BaselineWeights

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class FitConfig:
    """Same values as :class:`aerosentinel.data.baseline_residuals.BaselineConfig` (tested)."""

    n_cycles: int = 5
    hidden: int = 64
    max_rows: int = 20_000
    steps: int = 2_000
    lr: float = 3e-3
    weight_decay: float = 1e-5
    seed: int = 0


@dataclass(frozen=True)
class FitResult:
    """Fitted weights plus what the artifact records about the fit."""

    weights: BaselineWeights
    cycles: list[int]
    n_fit_rows: int
    fit_mse: float


def _silu(z: F32) -> tuple[F32, F32]:
    s = (1.0 / (1.0 + np.exp(-z))).astype(np.float32)
    return z * s, s


def _train(x: F32, y: F32, cfg: FitConfig) -> tuple[list[F32], float]:
    rng = np.random.default_rng(cfg.seed)
    sizes = [x.shape[1], cfg.hidden, cfg.hidden, y.shape[1]]
    params: list[F32] = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        bound = 1.0 / np.sqrt(n_in)  # kaiming_uniform_(a=sqrt(5)), torch's Linear default
        params.append(rng.uniform(-bound, bound, size=(n_out, n_in)).astype(np.float32))
        params.append(np.zeros(n_out, np.float32))
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    scale = np.float32(2.0 / y.size)

    def forward(ps: list[F32]) -> tuple[F32, list[F32]]:
        z0 = x @ ps[0].T + ps[1]
        a0, s0 = _silu(z0)
        z1 = a0 @ ps[2].T + ps[3]
        a1, s1 = _silu(z1)
        out = a1 @ ps[4].T + ps[5]
        return out, [z0, a0, s0, z1, a1, s1]

    for step in range(cfg.steps):
        out, (z0, a0, s0, z1, a1, s1) = forward(params)
        d_out = (out - y) * scale
        d_a1 = d_out @ params[4]
        d_z1 = d_a1 * (s1 * (1.0 + z1 * (1.0 - s1)))
        d_a0 = d_z1 @ params[2]
        d_z0 = d_a0 * (s0 * (1.0 + z0 * (1.0 - s0)))
        grads = [d_z0.T @ x, d_z0.sum(0), d_z1.T @ a0, d_z1.sum(0), d_out.T @ a1, d_out.sum(0)]
        lr = 0.5 * cfg.lr * (1.0 + np.cos(np.pi * step / cfg.steps))
        t = step + 1
        bc1, bc2 = 1.0 - b1**t, 1.0 - b2**t
        for i, (p, g) in enumerate(zip(params, grads, strict=True)):
            g = (g + cfg.weight_decay * p).astype(np.float32)
            m[i] = b1 * m[i] + (1.0 - b1) * g
            v[i] = b2 * v[i] + (1.0 - b2) * g * g
            denom = np.sqrt(v[i]) / np.sqrt(bc2) + eps
            params[i] = (p - (lr / bc1) * m[i] / denom).astype(np.float32)
    out, _ = forward(params)
    return params, float(np.mean((out.astype(np.float64) - y) ** 2))


def fit_baseline(
    w: NDArray[np.floating],
    x_s: NDArray[np.floating],
    cycle: NDArray[np.integer],
    cfg: FitConfig | None = None,
) -> FitResult:
    """Fit one engine's baseline on its own first ``cfg.n_cycles`` distinct cycles.

    Parameters
    ----------
    w, x_s : numpy.ndarray
        Flight descriptors ``[N, 4]`` and sensors ``[N, 14]`` of one engine.
    cycle : numpy.ndarray
        Cycle of each row ``[N]``; only the first ``n_cycles`` distinct cycles are used.
    cfg : FitConfig or None
        Settings (training-time defaults if None).

    Returns
    -------
    FitResult
        Weights and fit summary.
    """
    cfg = cfg or FitConfig()
    cyc_arr = np.asarray(cycle)
    cycles = [int(c) for c in np.unique(cyc_arr)[: cfg.n_cycles]]
    rows = np.flatnonzero(np.isin(cyc_arr, cycles))
    if rows.size == 0:
        raise ValueError("engine has no rows")
    if rows.size > cfg.max_rows:
        rows = rows[np.linspace(0, rows.size - 1, cfg.max_rows).round().astype(np.int64)]
    wf = np.asarray(w, np.float64)[rows]
    xf = np.asarray(x_s, np.float64)[rows]
    w_mean, w_std = wf.mean(0), np.maximum(wf.std(0), 1e-6)
    x_mean, x_std = xf.mean(0), np.maximum(xf.std(0), 1e-6)
    params, mse = _train(
        ((wf - w_mean) / w_std).astype(np.float32), ((xf - x_mean) / x_std).astype(np.float32), cfg
    )
    bw = BaselineWeights(
        w_mean,
        w_std,
        x_mean,
        x_std,
        ((params[0], params[1]), (params[2], params[3]), (params[4], params[5])),  # fmt: skip
    )
    return FitResult(bw, cycles, int(rows.size), mse)

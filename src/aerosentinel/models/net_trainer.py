"""Training loop for the N-CMAPSS neural nets (SPEC §5.3, §5.4).

- AdamW, linear warmup + cosine decay over the whole step budget, gradient clipping.
- Budget in optimizer steps: an "epoch" is ``steps_per_epoch`` batches drawn from a running
  permutation of the training windows (the window stride itself is unchanged). Every model
  and setting gets the same budget.
- Early stopping on the validation unit's **per-cycle** RMSE (median of each cycle's window
  predictions, capped truth); the best weights are restored.
- Multi-task loss ``MSE(rul) + lambda_hs * BCE(hs) + lambda_theta * MSE(theta_std)``; hs and
  theta are targets only.
- Mixed precision (autocast + GradScaler) only on CUDA; CPU runs in float32.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.nn import functional as F

from aerosentinel.data.ncmapss_windows import WindowSource
from aerosentinel.data.windows import aggregate_per_cycle
from aerosentinel.metrics import rmse
from aerosentinel.models.trainer import cosine_with_warmup


@dataclass
class NetTrainConfig:
    """Neural-net training budget and optimizer settings."""

    lr: float = 3e-4
    weight_decay: float = 1e-2
    batch_size: int = 256
    steps_per_epoch: int = 50
    max_epochs: int = 40
    patience: int = 10
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    eval_batch_size: int = 2048


@dataclass
class MultiTask:
    """Multi-task switch and loss weights (SPEC §5.4)."""

    enabled: bool = False
    lambda_hs: float = 1.0
    lambda_theta: float = 1.0


def pick_device() -> torch.device:
    """CUDA if available (Kaggle), else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ThetaScaler:
    """Standardizes the theta columns that vary on the training units; drops the rest."""

    keep: NDArray[np.int64]
    mean: NDArray[np.float32]
    std: NDArray[np.float32]

    @classmethod
    def fit(cls, theta: NDArray[np.float32], min_std: float = 1e-6) -> ThetaScaler:
        """Fit on training-window theta ``[N, K]``."""
        std = theta.std(0)
        keep = np.flatnonzero(std > min_std).astype(np.int64)
        return cls(keep, theta[:, keep].mean(0), theta[:, keep].std(0))

    def transform(self, theta: NDArray[np.float32]) -> NDArray[np.float32]:
        """Standardized kept columns."""
        out: NDArray[np.float32] = ((theta[:, self.keep] - self.mean) / self.std).astype(np.float32)
        return out


@torch.no_grad()
def predict_source(
    net: nn.Module, src: WindowSource, scale: float, batch: int = 2048, device: str = "cpu"
) -> dict[str, NDArray[np.float32]]:
    """RUL (in cycles) and, for multi-task nets, P(hs = 1) for every window of ``src``."""
    net.eval()
    rul, hs = [], []
    for b0 in range(0, len(src), batch):
        sel = np.arange(b0, min(b0 + batch, len(src)))
        out = net.outputs(torch.from_numpy(src.gather(sel)).to(device))  # type: ignore[operator]
        rul.append(out["rul"].float().cpu().numpy() * scale)
        if "hs_logit" in out:
            hs.append(torch.sigmoid(out["hs_logit"].float()).cpu().numpy())
    res = {"rul": np.concatenate(rul).astype(np.float32) if rul else np.zeros(0, np.float32)}
    if hs:
        res["hs_prob"] = np.concatenate(hs).astype(np.float32)
    return res


def per_cycle_rmse(
    pred: NDArray[np.float32], y_capped: NDArray[np.float32], unit: Any, cycle: Any
) -> float:
    """RMSE of per-cycle medians (predictions and capped truth, aggregated the same way)."""
    _, _, p = aggregate_per_cycle(pred.astype(np.float64), unit, cycle)
    _, _, y = aggregate_per_cycle(y_capped.astype(np.float64), unit, cycle)
    return rmse(y, p)


def fit_net(
    net: nn.Module,
    train: WindowSource,
    val: WindowSource,
    cap: float,
    cfg: NetTrainConfig,
    mt: MultiTask,
    seed: int,
    theta_scaler: ThetaScaler | None = None,
) -> dict[str, Any]:
    """Train ``net`` in place on ``train``; early-stop on ``val`` per-cycle RMSE.

    Parameters
    ----------
    net : RULNet
        Network (input norm already fit on ``train``).
    train, val : WindowSource
        Training and validation windows (validation needs only ``y``).
    cap : float
        RUL cap: targets are ``min(y, cap) / cap``.
    cfg : NetTrainConfig
    mt : MultiTask
    seed : int
        Seeds the batch order.
    theta_scaler : ThetaScaler or None
        Required when ``mt.enabled`` and theta has kept columns.

    Returns
    -------
    dict
        ``best_epoch`` (0-based), ``best_val_rmse``, ``epochs_run``, ``hit_max_epochs``,
        ``steps``, ``train_seconds``, ``device``, ``amp``, ``history`` (val RMSE per epoch).
    """
    device = pick_device()
    amp = device.type == "cuda"
    net.to(device)
    rng = np.random.default_rng(seed)
    y_tr = np.minimum(train.y, cap) / cap
    hs_tr = train.hs if mt.enabled else None
    th_tr = None
    if mt.enabled and theta_scaler is not None and train.theta is not None:
        th_tr = theta_scaler.transform(train.theta) if len(theta_scaler.keep) else None
    yva_cap = np.minimum(val.y, cap).astype(np.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.max_epochs * cfg.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_with_warmup(total, int(cfg.warmup_frac * total))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    perm, pos = rng.permutation(len(train)), 0
    best, best_epoch, best_state = math.inf, -1, copy.deepcopy(net.state_dict())
    history: list[float] = []
    t0 = time.perf_counter()
    epoch, stopped = 0, False
    for epoch in range(cfg.max_epochs):
        net.train()
        for _ in range(cfg.steps_per_epoch):
            if pos + cfg.batch_size > len(perm):
                perm, pos = rng.permutation(len(train)), 0
            sel = np.sort(perm[pos : pos + cfg.batch_size])
            pos += cfg.batch_size
            xb = torch.from_numpy(train.gather(sel)).to(device)
            yb = torch.from_numpy(y_tr[sel].astype(np.float32)).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = net.outputs(xb)  # type: ignore[operator]
            loss = F.mse_loss(out["rul"].float(), yb)
            if hs_tr is not None:
                hb = torch.from_numpy(hs_tr[sel]).to(device)
                loss = loss + mt.lambda_hs * F.binary_cross_entropy_with_logits(
                    out["hs_logit"].float(), hb
                )
            if th_tr is not None and "theta" in out:
                tb = torch.from_numpy(th_tr[sel]).to(device)
                loss = loss + mt.lambda_theta * F.mse_loss(out["theta"].float(), tb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
        pred = predict_source(net, val, cap, cfg.eval_batch_size, str(device))["rul"]
        v = per_cycle_rmse(pred, yva_cap, val.unit, val.cycle)
        history.append(v)
        if v < best:
            best, best_epoch = v, epoch
            best_state = copy.deepcopy(net.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            stopped = True
            break
    net.load_state_dict(best_state)
    net.to("cpu")
    epochs_run = epoch + 1
    return {
        "best_epoch": best_epoch,
        "best_val_rmse": float(best),
        "epochs_run": epochs_run,
        "hit_max_epochs": not stopped,  # ran the whole budget without early stopping
        "steps": epochs_run * cfg.steps_per_epoch,
        "train_seconds": time.perf_counter() - t0,
        "device": device.type,
        "amp": amp,
        "history": history,
    }

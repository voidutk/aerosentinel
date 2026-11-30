"""Prediction heads on a window encoder: RUL, plus hs and theta for the multi-task variant.

SPEC §5.4: shared encoder, three heads. hs (health state) and theta (health parameters) are
auxiliary *targets* only; the network's input is always the window of allowed channels.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from aerosentinel.models.tcn import TCNEncoder
from aerosentinel.models.transformer import PatchTransformerEncoder
from aerosentinel.models.tsmixer import TSMixerEncoder

NET_NAMES: tuple[str, ...] = ("tcn", "tsmixer", "transformer")


class InputNorm(nn.Module):
    """Per-channel standardization with statistics fit on the fold's training units."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, mean: NDArray[np.float32], std: NDArray[np.float32]) -> None:
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean, np.float32)))
        self.register_buffer("std", torch.as_tensor(np.maximum(np.asarray(std, np.float32), 1e-6)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standardize [B, T, C] along C."""
        out: torch.Tensor = (x - self.mean) / self.std
        return out


class RULNet(nn.Module):
    """Input norm, encoder and heads.

    ``forward`` returns the RUL output only (target-scaled), so the served/exported graph is
    single-output; :meth:`outputs` adds the hs logit and theta when ``n_theta`` / ``hs``
    heads exist (multi-task training).
    """

    def __init__(
        self, norm: InputNorm, encoder: nn.Module, out_dim: int, multitask: bool, n_theta: int
    ) -> None:
        super().__init__()
        self.norm = norm
        self.encoder = encoder
        self.rul = nn.Linear(out_dim, 1)
        self.multitask = multitask
        self.hs = nn.Linear(out_dim, 1) if multitask else None
        self.theta = nn.Linear(out_dim, n_theta) if multitask and n_theta > 0 else None

    def outputs(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """All head outputs for windows [B, T, C]."""
        z = self.encoder(self.norm(x))
        out = {"rul": self.rul(z).squeeze(-1)}
        if self.hs is not None:
            out["hs_logit"] = self.hs(z).squeeze(-1)
        if self.theta is not None:
            out["theta"] = self.theta(z)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """RUL (target-scaled) for windows [B, T, C]."""
        return self.outputs(x)["rul"]


def build_encoder(name: str, n_channels: int, window: int, arch: Mapping[str, Any]) -> nn.Module:
    """Instantiate an encoder by model name (``tcn``, ``tsmixer``, ``transformer``)."""
    kw = dict(arch)
    if name == "tcn":
        return TCNEncoder(n_channels, window, **kw)
    if name == "tsmixer":
        return TSMixerEncoder(n_channels, window, **kw)
    if name == "transformer":
        return PatchTransformerEncoder(n_channels, window, **kw)
    raise ValueError(f"unknown net {name!r}; expected one of {NET_NAMES}")


def build_net(
    name: str,
    arch: Mapping[str, Any],
    mean: NDArray[np.float32],
    std: NDArray[np.float32],
    window: int,
    multitask: bool,
    n_theta: int,
) -> RULNet:
    """Input norm + encoder + heads for ``len(mean)`` input channels."""
    enc = build_encoder(name, len(mean), window, arch)
    return RULNet(InputNorm(mean, std), enc, int(enc.out_dim), multitask, n_theta)  # type: ignore[arg-type]


def n_params(net: nn.Module) -> int:
    """Trainable parameter count."""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

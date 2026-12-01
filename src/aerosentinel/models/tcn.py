"""Temporal convolutional network encoder (SPEC §5.2): dilated causal convs, residual blocks."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    """Two causal dilated convolutions with GELU and dropout, plus a residual connection."""

    def __init__(self, channels: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map [B, H, T] to [B, H, T]; output at t sees inputs <= t only."""
        h = self.drop(F.gelu(self.conv1(F.pad(x, (self.pad, 0)))))
        h = self.drop(F.gelu(self.conv2(F.pad(h, (self.pad, 0)))))
        out: torch.Tensor = x + h
        return out


class TCNEncoder(nn.Module):
    """Causal TCN; the window embedding is the last time step's hidden state.

    Parameters
    ----------
    n_channels, window : int
        Input channels C and window length T.
    hidden : int, default 32
        Hidden channels.
    kernel : int, default 3
        Kernel size.
    dilations : sequence of int, default (1, 2, 4, 8)
        One residual block per dilation. Receptive field ``1 + 2 (k-1) sum(d)`` (61 for the
        defaults, about T = 64).
    dropout : float, default 0.1
    """

    def __init__(
        self,
        n_channels: int,
        window: int,
        hidden: int = 32,
        kernel: int = 3,
        dilations: Sequence[int] = (1, 2, 4, 8),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.inp = nn.Conv1d(n_channels, hidden, 1)
        self.blocks = nn.Sequential(*[CausalBlock(hidden, kernel, d, dropout) for d in dilations])
        self.out_dim = hidden
        self.receptive_field = 1 + 2 * (kernel - 1) * sum(dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map windows [B, T, C] to embeddings [B, hidden]."""
        h: torch.Tensor = self.blocks(self.inp(x.transpose(1, 2)))
        return h[:, :, -1]

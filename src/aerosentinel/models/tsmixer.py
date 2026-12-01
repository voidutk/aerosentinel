"""TSMixer encoder (SPEC §5.2): alternating time-mixing and feature-mixing MLP blocks."""

from __future__ import annotations

import torch
from torch import nn


class MixerBlock(nn.Module):
    """Time-mixing (shared across channels) then feature-mixing (shared across time)."""

    def __init__(self, window: int, n_channels: int, ff: int, dropout: float) -> None:
        super().__init__()
        self.norm_t = nn.LayerNorm(n_channels)
        self.time = nn.Sequential(nn.Linear(window, window), nn.GELU(), nn.Dropout(dropout))
        self.norm_f = nn.LayerNorm(n_channels)
        self.feat = nn.Sequential(
            nn.Linear(n_channels, ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff, n_channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map [B, T, C] to [B, T, C]."""
        x = x + self.time(self.norm_t(x).transpose(1, 2)).transpose(1, 2)
        out: torch.Tensor = x + self.feat(self.norm_f(x))
        return out


class TSMixerEncoder(nn.Module):
    """TSMixer; the mixed [T, C] map is flattened and projected to ``out_dim``.

    Parameters
    ----------
    n_channels, window : int
        Input channels C and window length T.
    n_blocks : int, default 4
    ff : int, default 64
        Feature-mixing hidden width.
    out_dim : int, default 64
    dropout : float, default 0.1
    """

    def __init__(
        self,
        n_channels: int,
        window: int,
        n_blocks: int = 4,
        ff: int = 64,
        out_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[MixerBlock(window, n_channels, ff, dropout) for _ in range(n_blocks)]
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(window * n_channels, out_dim), nn.GELU())
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map windows [B, T, C] to embeddings [B, out_dim]."""
        out: torch.Tensor = self.proj(self.blocks(x))
        return out

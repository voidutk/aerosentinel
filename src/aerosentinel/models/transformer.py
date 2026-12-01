"""Patch Transformer encoder (SPEC §5.2), PatchTST-style patches with channel mixing.

Each channel is cut into patches (length 16, stride 8) and every patch is embedded by one
linear map shared across channels (channel-independent embedding), plus a learned channel
embedding. **Deviation from PatchTST:** PatchTST also runs the encoder on each channel
separately; here the channel embeddings of a patch are concatenated and projected to one
token per patch before the 3-layer encoder. On this project's CPU budget the
channel-independent encoder costs about 18x more per step (measured: 644 vs 35 ms at
d_model = 32, 32 channels, batch 256), so it could not run the full grid (decision recorded
in the README).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class EncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer using ``scaled_dot_product_attention``."""

    def __init__(self, d_model: int, heads: int, ff: int, dropout: float) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.heads = heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d_model)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map tokens [B, N, D] to [B, N, D]."""
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, n, d)))
        out: torch.Tensor = x + self.drop(self.ff(self.norm2(x)))
        return out


class PatchTransformerEncoder(nn.Module):
    """Patch Transformer with channel-independent patch embedding and channel mixing.

    Parameters
    ----------
    n_channels, window : int
        Input channels C and window length T (T >= patch).
    patch, patch_stride : int, default 16, 8
    d_model, heads, ff, layers : int, default 32, 4, 64, 3
    out_dim : int, default 64
    dropout : float, default 0.1
    """

    def __init__(
        self,
        n_channels: int,
        window: int,
        patch: int = 16,
        patch_stride: int = 8,
        d_model: int = 32,
        heads: int = 4,
        ff: int = 64,
        layers: int = 3,
        out_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if window < patch:
            raise ValueError(f"window {window} < patch {patch}")
        self.patch, self.patch_stride, self.d_model = patch, patch_stride, d_model
        self.n_patches = (window - patch) // patch_stride + 1
        self.embed = nn.Linear(patch, d_model)  # shared by all channels
        self.channel = nn.Parameter(torch.zeros(n_channels, d_model))
        self.mix = nn.Linear(n_channels * d_model, d_model)
        self.pos = nn.Parameter(torch.zeros(self.n_patches, d_model))
        nn.init.normal_(self.channel, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        self.layers = nn.Sequential(
            *[EncoderLayer(d_model, heads, ff, dropout) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(nn.Linear(self.n_patches * d_model, out_dim), nn.GELU())
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map windows [B, T, C] to embeddings [B, out_dim]."""
        b, _, c = x.shape
        p = x.transpose(1, 2).unfold(2, self.patch, self.patch_stride)  # [B, C, N, P]
        z = self.embed(p) + self.channel[None, :, None, :]  # [B, C, N, D]
        z = self.mix(z.permute(0, 2, 1, 3).reshape(b, self.n_patches, c * self.d_model))
        z = self.norm(self.layers(z + self.pos))
        out: torch.Tensor = self.proj(z.flatten(1))
        return out

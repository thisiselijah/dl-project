"""
Transformer blocks shared by the ResTrans* models.

    sine_pos_2d     fixed 2D sine-cosine positional encoding (DETR style)
    TinyTransformer global self-attention over the C5 feature map; the attention
                    layers are PyTorch's nn.TransformerEncoderLayer (pre-norm, GELU)
"""

import math

import torch
from torch import nn


def sine_pos_2d(h, w, dim, device=None):
    """Fixed 2D sine-cosine positional encoding -> (h * w, dim).

    Half of the channels encode y, the other half encode x (as in DETR).
    """
    assert dim % 4 == 0, "dim must be divisible by 4"
    half = dim // 2
    freqs = torch.exp(
        torch.arange(0, half, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / half)
    )  # (half/2,)

    def encode(n):
        pos = torch.arange(n, device=device, dtype=torch.float32)[:, None] * freqs
        return torch.cat([pos.sin(), pos.cos()], dim=1)  # (n, half)

    ey = encode(h)[:, None, :].expand(h, w, half)
    ex = encode(w)[None, :, :].expand(h, w, half)
    return torch.cat([ey, ex], dim=-1).reshape(h * w, dim)


class TinyTransformer(nn.Module):
    """Global context on the C5 feature map: (B, in_ch, h, w) -> (B, dim, h, w)."""

    def __init__(self, in_ch=2048, dim=256, depth=3, heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=1)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        self.dim = dim

    def forward(self, x):
        x = self.proj(x)  # (B, dim, h, w)
        B, C, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, h*w, dim)
        tokens = tokens + sine_pos_2d(h, w, C, device=x.device).to(tokens.dtype)
        tokens = self.encoder(tokens)
        return tokens.transpose(1, 2).reshape(B, C, h, w)

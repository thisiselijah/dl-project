"""
ResTransFPN: ResNet50 -> Tiny Transformer (on C5) -> FPN -> HeatmapHead.

Input : (B, 3, H, W) image in [0, 1] (ImageNet normalization is done inside forward)
Output: (B, num_kpts, H/4, W/4) heatmaps
"""

import math

import torch
from torch import nn

from .fpn import FPN
from .heatmap import HeatmapHead
from .resnet50 import ResNet50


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


class ResTransFPN(nn.Module):
    def __init__(
        self,
        num_kpts=8,
        pretrained=True,
        tf_dim=256,
        tf_depth=3,
        tf_heads=8,
        fpn_channels=256,
    ):
        super().__init__()
        self.backbone = ResNet50(pretrained=pretrained)
        c2_ch, c3_ch, c4_ch, c5_ch = self.backbone.out_channels
        self.transformer = TinyTransformer(
            in_ch=c5_ch, dim=tf_dim, depth=tf_depth, heads=tf_heads
        )
        self.fpn = FPN([c2_ch, c3_ch, c4_ch, tf_dim], fpn_channels)
        self.head = HeatmapHead(fpn_channels, num_kpts)

        # ImageNet normalization (buffers move with .to(device) and are saved in state_dict)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        c2, c3, c4, c5 = self.backbone(x)
        c5 = self.transformer(c5)
        p2 = self.fpn([c2, c3, c4, c5])
        return self.head(p2)


if __name__ == "__main__":
    model = ResTransFPN(pretrained=False).eval()
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {n:.2f} M")
    with torch.no_grad():
        y = model(torch.rand(1, 3, 768, 1024))
    print("output", tuple(y.shape))
    assert tuple(y.shape) == (1, 8, 192, 256)
    print("Shape check passed.")

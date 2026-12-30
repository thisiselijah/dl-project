"""
PyramidRefiner: stage 2 with context (see dl_project/pyramid.py for patches and iterations).

PatchRefiner sees one 56 px window per keypoint and treats the 8 keypoints separately.
Here each keypoint is seen at several scales and the 8 keypoints exchange information:

    patches (B, 8, L, P, P): level k covers a window 2^k times larger, same P pixels
      -> shared ResNet50 stem + layer1..3 (ImageNet) + U-Net decoder, one stride-4 feature
         map per level, plus a learned level embedding
      -> coarse to fine: the centre half of level k + 1 covers the same area as level k, so
         it is the low band of a wavelet synthesis whose high bands come from level k
      -> point attention: one token per keypoint (its features, type and position relative
         to the other 7) -> Transformer -> scales / shifts the features of that keypoint
      -> HeatmapHead on the finest level -> logits (B, 8, P/4, P/4)
"""

import math

import torch
from torch import nn

from .heatmap import HeatmapHead
from .resnet50 import ResNet50
from .u_net import Up
from .wavelet import WaveletUp


class PointAttention(nn.Module):
    """(features of the 8 keypoints, type, position) -> per-keypoint channel scale, shift."""

    def __init__(self, in_ch, out_ch, num_kpts=8, dim=256, depth=2, heads=8, freqs=8):
        super().__init__()
        # 4 x 4 grid instead of a global average: keeps where things are in the patch
        self.token = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=1), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.LayerNorm(64 * 16), nn.Linear(64 * 16, dim),
        )  # fmt: skip
        self.kind = nn.Embedding(num_kpts, dim)
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(freqs), False)
        self.pos = nn.Linear(4 * freqs, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout=0.1, activation="gelu", batch_first=True,
            norm_first=True,
        )  # fmt: skip
        self.encoder = nn.TransformerEncoder(
            layer, depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        self.film = nn.Linear(dim, 2 * out_ch)
        nn.init.zeros_(self.film.weight)  # starts as the identity
        nn.init.zeros_(self.film.bias)

    def forward(self, feat, kidx, pos):
        """feat (B * K, C, h, w), kidx (B, K), pos (B, K, 2) about -1..1"""
        B, K = kidx.shape
        a = (pos[..., None] * self.freqs).flatten(2)  # (B, K, 2 * freqs)
        t = self.token(feat).view(B, K, -1) + self.kind(kidx)
        t = t + self.pos(torch.cat([a.sin(), a.cos()], dim=-1))
        scale, shift = self.film(self.encoder(t)).flatten(0, 1).chunk(2, dim=-1)
        return scale[..., None, None], shift[..., None, None]


class PyramidRefiner(nn.Module):
    def __init__(self, num_kpts=8, levels=3, point_attn=True, pretrained=True, ch=128):
        super().__init__()
        self.levels = levels
        self.stride = 4
        bb = ResNet50(pretrained=pretrained)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1, self.layer2, self.layer3 = bb.layer1, bb.layer2, bb.layer3
        c2, c3, c4 = bb.out_channels[:3]
        self.up1 = Up(c4, c3, 256)  # stride 16 -> 8
        self.up2 = Up(256, c2, ch)  # stride 8 -> 4
        self.level_emb = nn.Parameter(torch.zeros(levels, ch, 1, 1))
        self.fuse = nn.ModuleList(WaveletUp(ch, ch, ch) for _ in range(levels - 1))
        self.points = PointAttention(c4 * levels, ch, num_kpts) if point_attn else None
        # x, y maps: let the modulated head prefer a side of the patch
        self.coord = nn.Conv2d(ch + 2, ch, kernel_size=1)
        self.head = HeatmapHead(ch, num_kpts)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, patches, kidx, pos):
        """patches (B, K, L, P, P) in [0, 1], kidx (B, K) keypoint types, pos (B, K, 2)
        relative positions -> logits (B, K, P/4, P/4)"""
        B, K, L, P, _ = patches.shape
        x = patches.reshape(-1, 1, P, P).expand(-1, 3, -1, -1)
        c2 = self.layer1(self.stem((x - self.mean) / self.std))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        f = self.up2(self.up1(c4, c3), c2).unflatten(0, (B * K, L)) + self.level_emb

        y = f[:, -1]
        for k in range(L - 2, -1, -1):
            q = y.shape[-1] // 4
            y = self.fuse[k](y[..., q:-q, q:-q], f[:, k])

        u = torch.linspace(-1, 1, y.shape[-1], device=y.device, dtype=y.dtype)
        gy, gx = torch.meshgrid(u, u, indexing="ij")
        grid = torch.stack([gx, gy]).expand(B * K, -1, -1, -1)
        if self.points is not None:
            ctx = c4.unflatten(0, (B * K, L)).flatten(1, 2)
            scale, shift = self.points(ctx, kidx, pos)
            y = y * (1 + scale) + shift
        y = self.coord(torch.cat([y, grid], dim=1))
        out = self.head(y)
        idx = torch.arange(B * K, device=out.device)
        return out[idx, kidx.flatten()].unflatten(0, (B, K))


if __name__ == "__main__":
    for levels, attn in ((1, False), (3, False), (3, True)):
        m = PyramidRefiner(levels=levels, point_attn=attn, pretrained=False).eval()
        n = sum(p.numel() for p in m.parameters()) / 1e6
        with torch.no_grad():
            y = m(torch.rand(2, 8, levels, 128, 128), torch.arange(8).expand(2, 8),
                  torch.zeros(2, 8, 2))  # fmt: skip
        print(f"levels {levels} attention {attn}: {n:.2f} M params  {tuple(y.shape)}")
        assert tuple(y.shape) == (2, 8, 32, 32)

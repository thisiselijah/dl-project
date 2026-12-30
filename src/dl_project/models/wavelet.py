"""
Orthonormal Haar wavelet as fixed, differentiable tensor ops, and an upsampling block.

    dwt        (B, C, H, W) -> low (B, C, H/2, W/2), high (B, 3C, H/2, W/2)
    iwt        exact inverse of dwt
    WaveletUp  x2 upsampling: the low band comes from the coarse features, the three high
               bands (edges) from the fine ones. Same interface as u_net.Up.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .u_net import DoubleConv


def dwt(x):
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    high = torch.cat([a - b + c - d, a + b - c - d, a - b - c + d], dim=1)
    return (a + b + c + d) / 2, high / 2


def iwt(low, high):
    h, v, d = high.chunk(3, dim=1)
    y = [low + h + v + d, low - h + v - d, low + h - v - d, low - h - v + d]
    return F.pixel_shuffle(torch.stack(y, dim=2).flatten(1, 2) / 2, 2)


class WaveletUp(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.low = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.high = nn.Conv2d(3 * skip_ch, 3 * out_ch, kernel_size=1, groups=3)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        _, high = dwt(skip)
        x = iwt(self.low(x), self.high(high))
        return self.conv(torch.cat([skip, x], dim=1))

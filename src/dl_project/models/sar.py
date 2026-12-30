"""
SARHead: Spatial-Aware Regression head (Wang & Zhang, CVPR 2024), after the authors' code
(github.com/kennethwdk/SAR). Every cell of the feature map votes for every keypoint:

    conf        confidence logit of the cell
    offset x, y keypoint = cell location - offset (fractions of the map side)
    heatmap     logits of an auxiliary heatmap, only used by the training loss

Output (B, K, 4, H, W). Loss and decoding: dl_project/losses.py (sar_loss, sar_decode).
`conv` has the same shape as HeatmapHead's, so its weights can be reused; `out` cannot.
"""

import math

import torch
from torch import nn


class SARHead(nn.Module):
    FIELDS = 4  # conf, offset x, offset y, auxiliary heatmap

    def __init__(self, in_channels=256, num_kpts=8):
        super().__init__()
        self.num_kpts = num_kpts
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(in_channels, num_kpts * self.FIELDS, kernel_size=1)

        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():  # confidence starts at 0.01, as in the paper's code
            self.out.bias[:: self.FIELDS] = -math.log(0.99 / 0.01)

    def forward(self, x):
        x = self.conv(x)
        with torch.autocast(x.device.type, enabled=False):  # fp32, as in HeatmapHead
            y = self.out(x.float())
        return y.unflatten(1, (self.num_kpts, self.FIELDS))

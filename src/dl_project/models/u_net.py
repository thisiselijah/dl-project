"""
UNet: classic encoder-decoder with skip connections (Ronneberger et al., 2015), trained
from scratch, with the same HeatmapHead as ResTransFPN.

Input : (B, 3, H, W) image in [0, 1] (ImageNet normalization is done inside forward)
Output: (B, num_kpts, H / out_stride, W / out_stride) heatmaps

out_stride picks where the decoder stops: 4 matches the default Codec (--stride 4);
2 or 1 give finer heatmaps (set --stride to match) at a higher memory cost.
H and W must be divisible by 2 ** depth (16 for depth 4).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .heatmap import HeatmapHead


class DoubleConv(nn.Sequential):
    """(conv 3x3 -> BN -> ReLU) x 2"""

    def __init__(self, in_ch, out_ch):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    """max-pool /2 -> DoubleConv"""

    def __init__(self, in_ch, out_ch):
        super().__init__(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))


class Up(nn.Module):
    """bilinear x2 -> concat the skip -> DoubleConv"""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self, num_kpts=8, base=32, depth=4, out_stride=4):
        super().__init__()
        assert out_stride in [2**i for i in range(depth + 1)], out_stride
        chs = [base * 2**i for i in range(depth + 1)]  # 32, 64, 128, 256, 512

        self.stem = DoubleConv(3, chs[0])  # stride 1
        self.downs = nn.ModuleList(Down(chs[i], chs[i + 1]) for i in range(depth))

        # decode from the bottom (stride 2**depth) up to out_stride only
        n_up = depth - int(math.log2(out_stride))
        self.ups = nn.ModuleList(
            Up(chs[depth - i], chs[depth - i - 1], chs[depth - i - 1])
            for i in range(n_up)
        )
        self.head = HeatmapHead(chs[depth - n_up], num_kpts)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        feats = [self.stem(x)]  # strides 1, 2, 4, ..., 2**depth
        for down in self.downs:
            feats.append(down(feats[-1]))

        y = feats[-1]
        for i, up in enumerate(self.ups):
            y = up(y, feats[-2 - i])
        return self.head(y)


if __name__ == "__main__":
    for s in (4, 2):
        model = UNet(out_stride=s).eval()
        n = sum(p.numel() for p in model.parameters()) / 1e6
        with torch.no_grad():
            y = model(torch.rand(1, 3, 768, 1024))
        print(f"out_stride {s}: params {n:.2f} M  output {tuple(y.shape)}")
        assert tuple(y.shape) == (1, 8, 768 // s, 1024 // s)
    print("Shape check passed.")

import torch.nn.functional as F
from torch import nn


class FPN(nn.Module):
    def __init__(self, in_channels, out_channels=256) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels]
        )
        self.smooth = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        lat = [conv(f) for conv, f in zip(self.lateral, x)]
        
        p = lat[-1]
        for i in range(len(lat) - 2, -1, -1):
            p = lat[i] + F.interpolate(p, size=lat[i].shape[-2:], mode="nearest")
        return self.smooth(p)

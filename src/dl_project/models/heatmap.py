from torch import nn


class HeatmapHead(nn.Module):
    def __init__(self, in_channels=256, num_kpts=8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d (in_channels, num_kpts, kernel_size=1)
        
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.constant_(self.out.bias, 0) # pyright: ignore

    def forward(self, x):
        return self.out(self.conv(x))

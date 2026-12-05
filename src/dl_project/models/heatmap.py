from torch import nn


class HeatmapHead(nn.Module):
    def __init__(self, ci=256, num_kpts=8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ci, ci, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ci),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(ci, num_kpts, kernel_size=1)
        
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.constant_(self.out.bias, 0) # pyright: ignore

    def forward(self, x):
        return self.out(self.conv(x))

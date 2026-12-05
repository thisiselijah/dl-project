"""
ResNet backbone that returns multi-scale features [C2, C3, C4, C5] for the FPN.

Layout follows torchvision's ResNet (7x7 stride-2 stem, stride on the 3x3 conv,
downsample = conv + BN), so ImageNet weights from torchvision load directly.

cfg lists the output channels of the stem conv and of the three convs in every
Bottleneck, in order (kept from the pruning version so the channels stay configurable).
"""

import torch
from torch import nn


# ----------------------
# Bottleneck Block
# ----------------------
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, downsample=None, stride=1):
        super().__init__()
        assert len(out_channels) == 3, "Bottleneck requires out_channels of length 3"

        self.conv1 = nn.Conv2d(in_channels, out_channels[0], kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels[0])

        self.conv2 = nn.Conv2d(
            out_channels[0],
            out_channels[1],
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels[1])

        self.conv3 = nn.Conv2d(out_channels[1], out_channels[2], kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels[2])

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(identity)

        out += identity
        return self.relu(out)


# ----------------------
# ResNet backbone
# ----------------------
class ResNet(nn.Module):
    def __init__(self, block, layers, cfg, in_channels=3):
        super().__init__()
        self.current_cfg_idx = 0

        # Stem: 7x7 stride 2 + maxpool stride 2 -> stride 4
        stem_ch = cfg[0]
        self.conv1 = nn.Conv2d(
            in_channels, stem_ch, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(stem_ch)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.current_cfg_idx += 1
        self.inplanes = stem_ch

        # Layer1~Layer4 -> C2 (stride 4), C3 (8), C4 (16), C5 (32)
        self.layer1 = self._make_layer(block, layers[0], cfg)
        self.layer2 = self._make_layer(block, layers[1], cfg, stride=2)
        self.layer3 = self._make_layer(block, layers[2], cfg, stride=2)
        self.layer4 = self._make_layer(block, layers[3], cfg, stride=2)

        # channels of [C2, C3, C4, C5], used to build the FPN
        self.out_channels = [
            layer[-1].bn3.num_features
            for layer in (self.layer1, self.layer2, self.layer3, self.layer4)
        ]

    def _make_layer(self, block, blocks, cfg, stride=1):
        layer = []

        for i in range(blocks):
            out_channels = cfg[self.current_cfg_idx : self.current_cfg_idx + 3]
            self.current_cfg_idx += 3

            if i == 0:
                downsample = nn.Sequential(
                    nn.Conv2d(
                        self.inplanes, out_channels[2], 1, stride=stride, bias=False
                    ),
                    nn.BatchNorm2d(out_channels[2]),
                )
                layer.append(
                    block(self.inplanes, out_channels, downsample=downsample, stride=stride)
                )
            else:
                layer.append(block(self.inplanes, out_channels))

            self.inplanes = out_channels[2]

        return nn.Sequential(*layer)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]


RESNET50_CFG = (
    [64]
    + [64, 64, 256] * 3
    + [128, 128, 512] * 4
    + [256, 256, 1024] * 6
    + [512, 512, 2048] * 3
)


def ResNet50(pretrained=False, in_channels=3, cfg=None):
    """pretrained=True loads torchvision's ImageNet weights (default cfg only)."""
    model = ResNet(Bottleneck, [3, 4, 6, 3], cfg or RESNET50_CFG, in_channels=in_channels)

    if pretrained:
        assert cfg is None and in_channels == 3, "pretrained weights need the default cfg"
        from torchvision.models import ResNet50_Weights, resnet50

        state = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).state_dict()
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        model.load_state_dict(state, strict=True)

    return model


if __name__ == "__main__":
    # Sanity check: cfg fully consumed and [C2, C3, C4, C5] shapes for a 1024x768 input
    x = torch.randn(2, 3, 768, 1024)
    expected = [
        (2, 256, 192, 256),
        (2, 512, 96, 128),
        (2, 1024, 48, 64),
        (2, 2048, 24, 32),
    ]

    model = ResNet50().eval()
    assert model.current_cfg_idx == len(RESNET50_CFG)
    assert model.out_channels == [256, 512, 1024, 2048]

    with torch.no_grad():
        feats = model(x)
    for name, f, shape in zip(["C2", "C3", "C4", "C5"], feats, expected):
        print(f"{name} {tuple(f.shape)}")
        assert tuple(f.shape) == shape, f"{name}: expected {shape}"

    print("All shape checks passed.")

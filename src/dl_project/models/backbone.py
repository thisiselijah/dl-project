"""Backbone factory: every backbone returns [C2, C3, C4, C5] (strides 4, 8, 16, 32)
and exposes .out_channels."""

from .convnext import CONFIGS as CONVNEXT_CONFIGS
from .convnext import ConvNeXtBackbone
from .resnet50 import ResNet50

BACKBONES = ("resnet50", *CONVNEXT_CONFIGS)


def build_backbone(name="resnet50", pretrained=True, drop_path=0.1):
    if name == "resnet50":
        return ResNet50(pretrained=pretrained)
    if name in CONVNEXT_CONFIGS:
        return ConvNeXtBackbone(name, pretrained=pretrained, drop_path_rate=drop_path)
    raise ValueError(f"unknown backbone {name!r}, choose from {BACKBONES}")

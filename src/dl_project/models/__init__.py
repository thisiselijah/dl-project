"""Model registry shared by train.py and evaluate.py."""

from .backbone import BACKBONES
from .convnext_trans_unet import ConvNeXtTransUNet
from .res_trans_fpn import ResTransFPN
from .res_trans_unet import ResTransUNet
from .u_net import UNet

MODELS = ("convnexttransunet", "restransunet", "restransfpn", "unet")
# backbone used when --backbone is not given (unet has none)
DEFAULT_BACKBONE = {
    "convnexttransunet": "convnext_t",
    "restransunet": "resnet50",
    "restransfpn": "resnet50",
}
__all__ = ["BACKBONES", "DEFAULT_BACKBONE", "MODELS", "build_model"]


def build_model(cfg, pretrained=False):
    """cfg: train.py args as a dict. Checkpoints without "model" are ResTransFPN runs."""
    name = cfg.get("model", "restransfpn")
    backbone = cfg.get("backbone") or DEFAULT_BACKBONE.get(name)
    # ConvNeXtTransUNet used to be ResTransUNet with --backbone convnext_*
    if name == "restransunet" and backbone != "resnet50":
        name = "convnexttransunet"
    stride = cfg.get("stride", 4)
    tf = {
        "tf_dim": cfg.get("tf_dim", 256),
        "tf_depth": cfg.get("tf_depth", 3),
        "tf_heads": cfg.get("tf_heads", 8),
    }
    drop_path = cfg.get("drop_path", 0.1)
    # options removed after their ablations (see git history to reproduce those runs)
    if cfg.get("pos_enc", "sine") != "sine":
        raise ValueError(
            "2D RoPE was removed (last in commit 2bee3e0): check it out to load this checkpoint"
        )
    if name == "convnexttransunet":
        assert stride == 4, (
            "ConvNeXtTransUNet outputs stride-4 heatmaps (stride 1/2 removed)"
        )
        if backbone == "resnet50":
            raise ValueError("ConvNeXtTransUNet needs a convnext_* backbone; use restransunet")
        return ConvNeXtTransUNet(
            pretrained=pretrained, backbone=backbone, drop_path=drop_path, **tf
        )
    if name == "restransunet":
        assert stride == 4, (
            "ResTransUNet outputs stride-4 heatmaps (stride 1/2 removed)"
        )
        return ResTransUNet(pretrained=pretrained, **tf)
    if name == "restransfpn":
        assert stride == 4, "ResTransFPN outputs stride-4 heatmaps (use --stride 4)"
        return ResTransFPN(
            pretrained=pretrained, backbone=backbone, drop_path=drop_path, **tf
        )
    if name == "unet":
        return UNet(out_stride=stride)  # trained from scratch
    raise ValueError(f"unknown model {name!r}, choose from {MODELS}")

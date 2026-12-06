"""
ResTransFPN: ResNet50 (or ConvNeXt) -> Tiny Transformer (on C5) -> FPN -> HeatmapHead.

Input : (B, 3, H, W) image in [0, 1] (ImageNet normalization is done inside forward)
Output: (B, num_kpts, H/4, W/4) heatmaps
"""

import torch
from torch import nn

from .backbone import build_backbone
from .fpn import FPN
from .heatmap import HeatmapHead
from .transformer import TinyTransformer


class ResTransFPN(nn.Module):
    def __init__(
        self,
        num_kpts=8,
        pretrained=True,
        tf_dim=256,
        tf_depth=3,
        tf_heads=8,
        pos_enc="sine",
        fpn_channels=256,
        backbone="resnet50",
        drop_path=0.1,
    ):
        super().__init__()
        self.backbone = build_backbone(backbone, pretrained, drop_path)
        c2_ch, c3_ch, c4_ch, c5_ch = self.backbone.out_channels
        self.transformer = TinyTransformer(
            in_ch=c5_ch, dim=tf_dim, depth=tf_depth, heads=tf_heads, pos=pos_enc
        )
        self.fpn = FPN([c2_ch, c3_ch, c4_ch, tf_dim], fpn_channels)
        self.head = HeatmapHead(fpn_channels, num_kpts)

        # ImageNet normalization (buffers move with .to(device) and are saved in state_dict)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        c2, c3, c4, c5 = self.backbone(x)
        c5 = self.transformer(c5)
        p2 = self.fpn([c2, c3, c4, c5])
        return self.head(p2)


if __name__ == "__main__":
    model = ResTransFPN(pretrained=False).eval()
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {n:.2f} M")
    with torch.no_grad():
        y = model(torch.rand(1, 3, 768, 1024))
    print("output", tuple(y.shape))
    assert tuple(y.shape) == (1, 8, 192, 256)
    print("Shape check passed.")

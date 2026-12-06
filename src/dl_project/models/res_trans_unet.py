"""
ResTransUNet: ResNet50 (or ConvNeXt) -> Tiny Transformer (on C5) -> U-Net decoder -> HeatmapHead.

Same encoder as ResTransFPN (ImageNet ResNet50 + Transformer on C5); the FPN (1x1 laterals
added together, one 3x3 conv) is replaced by a U-Net decoder: at every scale, upsample x2,
concatenate the encoder feature of that scale and refine with two 3x3 convs.

Input : (B, 3, H, W) image in [0, 1] (ImageNet normalization is done inside forward)
Output: (B, num_kpts, H/4, W/4) heatmaps
"""

import torch
from torch import nn

from .backbone import build_backbone
from .heatmap import HeatmapHead
from .transformer import TinyTransformer
from .u_net import Up

# decoder width at strides 16, 8, 4
DEC_CH = (256, 128, 128)


class ResTransUNet(nn.Module):
    def __init__(
        self,
        num_kpts=8,
        pretrained=True,
        tf_dim=256,
        tf_depth=3,
        tf_heads=8,
        backbone="resnet50",
        drop_path=0.1,
    ):
        super().__init__()
        self.backbone = build_backbone(backbone, pretrained, drop_path)
        c2_ch, c3_ch, c4_ch, c5_ch = self.backbone.out_channels
        self.transformer = TinyTransformer(
            in_ch=c5_ch, dim=tf_dim, depth=tf_depth, heads=tf_heads
        )

        # stride 32 -> 16 -> 8 -> 4, joining C4, C3, C2
        skips = (c4_ch, c3_ch, c2_ch)
        ups, in_ch = [], tf_dim
        for skip_ch, out_ch in zip(skips, DEC_CH):
            ups.append(Up(in_ch, skip_ch, out_ch))
            in_ch = out_ch
        self.decoder = nn.ModuleList(ups)
        self.head = HeatmapHead(in_ch, num_kpts)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        c2, c3, c4, c5 = self.backbone(x)
        y = self.transformer(c5)
        for up, skip in zip(self.decoder, (c4, c3, c2)):
            y = up(y, skip)
        return self.head(y)


if __name__ == "__main__":
    model = ResTransUNet(pretrained=False).eval()
    n = sum(p.numel() for p in model.parameters()) / 1e6
    with torch.no_grad():
        y = model(torch.rand(1, 3, 768, 1024))
    print(f"params: {n:.2f} M  output {tuple(y.shape)}")
    assert tuple(y.shape) == (1, 8, 192, 256)
    print("Shape check passed.")

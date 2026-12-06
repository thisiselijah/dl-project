"""
ResTransUNet: ResNet50 (or ConvNeXt) -> Tiny Transformer (on C5) -> U-Net decoder -> HeatmapHead.

Same encoder as ResTransFPN (ImageNet ResNet50 + Transformer on C5); the FPN (1x1 laterals
added together, one 3x3 conv) is replaced by a U-Net decoder: at every scale, upsample x2,
concatenate the encoder feature of that scale and refine with two 3x3 convs. The decoder
can go below stride 4 using the ResNet stem (stride 2) and a light conv on the image
(stride 1), for finer heatmaps.

Input : (B, 3, H, W) image in [0, 1] (ImageNet normalization is done inside forward)
Output: (B, num_kpts, H / out_stride, W / out_stride) heatmaps, out_stride in {1, 2, 4}
        (the Codec stride must match: --stride in train.py)
"""

import torch
from torch import nn

from .backbone import build_backbone
from .heatmap import HeatmapHead
from .transformer import TinyTransformer
from .u_net import DoubleConv, Up

# decoder width at strides 16, 8, 4, 2, 1
DEC_CH = (256, 128, 128, 64, 32)


class ResTransUNet(nn.Module):
    def __init__(
        self,
        num_kpts=8,
        pretrained=True,
        tf_dim=256,
        tf_depth=3,
        tf_heads=8,
        pos_enc="sine",
        out_stride=4,
        backbone="resnet50",
        drop_path=0.1,
    ):
        super().__init__()
        assert out_stride in (1, 2, 4), out_stride
        self.out_stride = out_stride
        self.is_resnet = backbone == "resnet50"
        if not self.is_resnet:
            assert out_stride == 4, (
                f"{backbone} has no stride-2 feature: use --stride 4"
            )
        self.backbone = build_backbone(backbone, pretrained, drop_path)
        c2_ch, c3_ch, c4_ch, c5_ch = self.backbone.out_channels
        # stride-2 skip only exists for ResNet (stem output before the max-pool)
        stem_ch = self.backbone.bn1.num_features if self.is_resnet else 0
        self.transformer = TinyTransformer(
            in_ch=c5_ch, dim=tf_dim, depth=tf_depth, heads=tf_heads, pos=pos_enc
        )

        # (skip channels, output channels) from stride 16 down to out_stride
        skips = [c4_ch, c3_ch, c2_ch, stem_ch, DEC_CH[4]]
        n_up = {4: 3, 2: 4, 1: 5}[out_stride]
        ups, in_ch = [], tf_dim
        for i in range(n_up):
            ups.append(Up(in_ch, skips[i], DEC_CH[i]))
            in_ch = DEC_CH[i]
        self.decoder = nn.ModuleList(ups)
        # stride-1 skip: full-resolution edges the ResNet stem has already pooled away
        self.shallow = DoubleConv(3, DEC_CH[4]) if out_stride == 1 else None
        self.head = HeatmapHead(in_ch, num_kpts)

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x - self.mean) / self.std
        bb = self.backbone
        if self.is_resnet:
            s2 = bb.relu(bb.bn1(bb.conv1(x)))  # stride 2 (before the max-pool)
            c2 = bb.layer1(bb.maxpool(s2))  # 4
            c3 = bb.layer2(c2)  # 8
            c4 = bb.layer3(c3)  # 16
            c5 = bb.layer4(c4)  # 32
        else:
            (c2, c3, c4, c5), s2 = bb(x), None  # out_stride 4: s2 is never used
        c5 = self.transformer(c5)

        skips = [c4, c3, c2, s2]
        if self.shallow is not None:
            skips.append(self.shallow(x))
        y = c5
        for up, skip in zip(self.decoder, skips):
            y = up(y, skip)
        return self.head(y)


if __name__ == "__main__":
    for s in (4, 2):
        model = ResTransUNet(pretrained=False, out_stride=s).eval()
        n = sum(p.numel() for p in model.parameters()) / 1e6
        with torch.no_grad():
            y = model(torch.rand(1, 3, 768, 1024))
        print(f"out_stride {s}: params {n:.2f} M  output {tuple(y.shape)}")
        assert tuple(y.shape) == (1, 8, 768 // s, 1024 // s)
    print("Shape check passed.")

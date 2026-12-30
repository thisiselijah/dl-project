"""
PatchRefiner: stage 2 of the coarse-to-fine pipeline (see dl_project/refine.py).

Stage 1 (e.g. ConvNeXtTransUNet) sees the whole letterboxed image and finds the 8 keypoints
roughly. Stage 2 only looks at a small patch around each of them, cut from the
original image at about 2.3x the stage-1 resolution, and predicts the keypoint again
inside the patch. Computation is spent only where the keypoints are.

    patch (B, 1, P, P) grayscale in [0, 1]
      -> ResNet50 stem + layer1..3 (ImageNet), features at strides 4, 8, 16
      -> U-Net decoder 16 -> 8 -> 4 (bilinear x2, concat skip, two 3x3 convs)
      -> head="heatmap": HeatmapHead -> (B, 8, P/4, P/4) logits, one channel per keypoint
         head="sar":     SARHead -> (B, 8, 4, P/4, P/4) votes (models/sar.py)

The caller reads only the channel of the keypoint the patch was cut for, so one network
serves all 8 keypoints. The heatmap head is trained with the same KL + soft-argmax
coordinate loss as stage 1, the SAR head with sar_loss.
"""

import torch
from torch import nn

from .heatmap import HeatmapHead
from .resnet50 import ResNet50
from .sar import SARHead
from .u_net import Up


HEADS = {"heatmap": HeatmapHead, "sar": SARHead}


class PatchRefiner(nn.Module):
    def __init__(self, num_kpts=8, pretrained=True, head="heatmap", sar_scale=16.0,
                 sar_aux=1.0):  # fmt: skip
        super().__init__()
        self.head_type = head
        self.sar_scale, self.sar_aux = sar_scale, sar_aux  # loss settings (head="sar")
        bb = ResNet50(pretrained=pretrained)
        # layer4 (stride 32) would be 4x4 on a 128 patch: not needed for a local fix
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1, self.layer2, self.layer3 = bb.layer1, bb.layer2, bb.layer3
        c2, c3, c4 = bb.out_channels[:3]  # 256, 512, 1024

        self.up1 = Up(c4, c3, 256)  # stride 16 -> 8
        self.up2 = Up(256, c2, 128)  # stride 8 -> 4
        self.head = HEADS[head](128, num_kpts)
        self.stride = 4

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std  # gray -> 3 channels
        c2 = self.layer1(self.stem(x))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        return self.head(self.up2(self.up1(c4, c3), c2))


if __name__ == "__main__":
    for head, shape in (("heatmap", (4, 8, 32, 32)), ("sar", (4, 8, 4, 32, 32))):
        model = PatchRefiner(pretrained=False, head=head).eval()
        n = sum(p.numel() for p in model.parameters()) / 1e6
        with torch.no_grad():
            y = model(torch.rand(4, 1, 128, 128))
        print(f"{head}: params {n:.2f} M  output {tuple(y.shape)}")
        assert tuple(y.shape) == shape
    print("Shape check passed.")

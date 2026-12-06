"""
ConvNeXt backbone (Liu et al., 2022, "A ConvNet for the 2020s") returning multi-scale
features [C2, C3, C4, C5] (strides 4, 8, 16, 32), a drop-in replacement for ResNet50.

    stem        4x4 conv, stride 4 (patchify) -> LayerNorm
    stage i     depths[i] x Block, at dims[i] channels
    downsample  LayerNorm -> 2x2 conv, stride 2 (between stages)
    Block       7x7 depthwise conv -> LayerNorm -> 1x1 (x4) -> GELU -> 1x1 -> layer scale
                -> drop path, plus the residual
    out_norms   one LayerNorm per returned feature (as in ConvNeXt's detection /
                segmentation heads; ImageNet weights do not include them, so they
                start from identity)

There is no stride-2 feature (the stem jumps straight to stride 4).
pretrained=True loads torchvision's ImageNet-1K weights (convnext_tiny / small / base)
through a key mapping; outputs then match torchvision's `features` exactly.
"""

import torch
import torch.nn.functional as F
from torch import nn

CONFIGS = {  # name: (depths, dims, torchvision builder, weights enum)
    "convnext_t": ((3, 3, 9, 3), (96, 192, 384, 768), "convnext_tiny", "ConvNeXt_Tiny_Weights"),
    "convnext_s": ((3, 3, 27, 3), (96, 192, 384, 768), "convnext_small", "ConvNeXt_Small_Weights"),
    "convnext_b": ((3, 3, 27, 3), (128, 256, 512, 1024), "convnext_base", "ConvNeXt_Base_Weights"),
}  # fmt: skip


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of a (B, C, H, W) map."""

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


def drop_path(x, p, training):
    """Stochastic depth: drop the whole residual branch per sample with probability p."""
    if p == 0.0 or not training:
        return x
    keep = torch.empty(x.shape[0], *([1] * (x.ndim - 1)), device=x.device)
    keep = keep.bernoulli_(1 - p).to(x.dtype)
    return x * keep / (1 - p)


class Block(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # 1x1 conv as Linear on channels-last
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale))
        self.drop_path = drop_path

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 3, 1)  # (B, H, W, C)
        y = self.pwconv2(F.gelu(self.pwconv1(self.norm(y))))
        y = (self.gamma * y).permute(0, 3, 1, 2)
        return x + drop_path(y, self.drop_path, self.training)


class ConvNeXt(nn.Module):
    def __init__(self, depths, dims, drop_path_rate=0.1, out_norm=True):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0], eps=1e-6),
        )
        self.downsamples = nn.ModuleList(
            nn.Sequential(
                LayerNorm2d(dims[i], eps=1e-6),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            for i in range(3)
        )
        # drop-path rate grows linearly from 0 to drop_path_rate over all blocks
        rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.stages, k = nn.ModuleList(), 0
        for depth, dim in zip(depths, dims):
            self.stages.append(
                nn.Sequential(*(Block(dim, rates[k + j]) for j in range(depth)))
            )
            k += depth
        self.out_norms = nn.ModuleList(
            LayerNorm2d(d, eps=1e-6) if out_norm else nn.Identity() for d in dims
        )
        self.out_channels = list(dims)  # channels of [C2, C3, C4, C5]

        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        feats = []
        x = self.stem(x)
        for i, (stage, norm) in enumerate(zip(self.stages, self.out_norms)):
            if i > 0:
                x = self.downsamples[i - 1](x)
            x = stage(x)
            feats.append(norm(x))
        return feats  # [C2, C3, C4, C5]


def torchvision_to_ours(state):
    """Rename torchvision convnext keys (features.*) to this module's names."""
    out = {}
    for k, v in state.items():
        p = k.split(".")
        if p[0] != "features":
            continue  # classifier
        i = int(p[1])
        if i == 0:  # stem: features.0.{0,1}
            out[f"stem.{p[2]}.{p[3]}"] = v
        elif i % 2 == 0:  # downsample: features.{2,4,6}.{0,1}
            out[f"downsamples.{i // 2 - 1}.{p[2]}.{p[3]}"] = v
        else:  # stage: features.{1,3,5,7}.{block}...
            pre = f"stages.{i // 2}.{p[2]}"
            if p[3] == "layer_scale":
                out[f"{pre}.gamma"] = v.flatten()  # (C, 1, 1) -> (C,)
            else:
                name = {"0": "dwconv", "2": "norm", "3": "pwconv1", "5": "pwconv2"}[
                    p[4]
                ]
                out[f"{pre}.{name}.{p[5]}"] = v
    return out


def ConvNeXtBackbone(name="convnext_t", pretrained=False, drop_path_rate=0.1):
    """pretrained=True loads torchvision's ImageNet-1K weights (out_norms stay fresh)."""
    depths, dims, tv_name, tv_weights = CONFIGS[name]
    model = ConvNeXt(depths, dims, drop_path_rate=drop_path_rate)
    if pretrained:
        import torchvision.models as tvm

        weights = getattr(tvm, tv_weights).IMAGENET1K_V1
        state = torchvision_to_ours(getattr(tvm, tv_name)(weights=weights).state_dict())
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith("out_norms.") for k in missing), missing
    return model


if __name__ == "__main__":
    model = ConvNeXtBackbone("convnext_t").eval()
    n = sum(p.numel() for p in model.parameters()) / 1e6
    with torch.no_grad():
        feats = model(torch.rand(1, 3, 768, 1024))
    print(f"params: {n:.2f} M")
    for f in feats:
        print(tuple(f.shape))
    assert [f.shape[-1] for f in feats] == [256, 128, 64, 32]
    print("Shape check passed.")

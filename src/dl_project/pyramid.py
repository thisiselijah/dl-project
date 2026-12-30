"""
Patches, iterations and inference for the PyramidRefiner (models/pyramid_refiner.py).

Every keypoint has a patch frame: the P x P patch around its starting point, as in
refine.py (M maps it to the original image). Level k covers a window 2^k times larger
around the same centre with the same P pixels.

Iterating means cutting the patches again around the new estimate. To do that without the
original image, the dataset stores one larger canvas per level (P plus a margin for
shifts up to P / 2 = 28 input px); recrop() cuts the patches out of it on the GPU.
Before a level is sampled the image is low-pass filtered to that level's pixel size
(Gaussian pyramid), otherwise the coarse levels would alias.

Unlike RefineDataset, rotation / zoom / flip are shared by the 8 keypoints of an image:
point attention needs them in one common frame.
"""

import contextlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import INTENSITY_MODES, load_ordered_gt, normalize_intensity
from .losses import kl_coord_loss, soft_argmax
from .refine import FLIP_PERM, _uniform, crop, letterbox_scale, patch_to_orig, transform


def lowpass(image, ratio):
    """Gaussian blur of (H, W) before sampling it every `ratio` pixels (none if <= 1)."""
    if ratio <= 1.0:
        return image
    sigma = 0.5 * (ratio**2 - 1) ** 0.5
    r = max(1, int(np.ceil(3 * sigma)))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float32) ** 2) / (2 * sigma**2))
    k = k / k.sum()
    x = F.pad(image[None, None], (r, r, r, r), mode="replicate")
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))[0, 0]


class PyramidDataset(Dataset):
    """One item = one image. centers: None (GT + jitter) or {file name: (8, 2) orig px}."""

    def __init__(
        self, img_dir, size=(1024, 768), intensity="none", window=56.0, patch=128,
        levels=3, centers=None, jitter=5.0, max_offset=18.0, augment=False, rotate=15.0,
        zoom=0.15, gamma=0.2, gain=0.2, flip=True, limit=None,
    ):  # fmt: skip
        assert intensity in INTENSITY_MODES, intensity
        assert patch % 2**levels == 0, "patch must be divisible by 2 ** levels"
        self.paths = sorted(
            list(Path(img_dir).glob("*.jpg")) + list(Path(img_dir).glob("*.png"))
        )[:limit]
        if centers is not None:
            self.paths = [p for p in self.paths if p.name in centers]
        self.size, self.intensity = size, intensity
        self.window, self.patch, self.levels = window, patch, levels
        self.centers, self.jitter, self.max_offset = centers, jitter, max_offset
        self.augment, self.rotate, self.zoom = augment, rotate, zoom
        self.gamma, self.gain, self.flip = gamma, gain, flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        img = Image.open(path).convert("L")
        W, H = img.size
        kpts, vis, _ = load_ordered_gt(path, H, W)
        scale = letterbox_scale(W, H, self.size)
        img = normalize_intensity(img, self.intensity)
        image = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)

        if self.centers is not None:
            centers = np.asarray(self.centers[path.name], dtype=np.float64)
        else:
            off = torch.randn(8, 2).numpy() * self.jitter
            off = np.clip(off, -self.max_offset, self.max_offset)
            centers = kpts + off / scale

        angle, zoom, flip = 0.0, 1.0, False
        if self.augment:
            angle = np.radians(_uniform(-self.rotate, self.rotate, 1)[0])
            zoom = _uniform(1 - self.zoom, 1 + self.zoom, 1)[0]
            flip = self.flip and torch.rand(1).item() < 0.5
            g = _uniform(1 - self.gamma, 1 + self.gamma, 1)[0]
            k = _uniform(1 - self.gain, 1 + self.gain, 1)[0]
            image = (image**g * k).clamp(0, 1)
        P, side = self.patch, self.window / scale
        M = patch_to_orig(centers, side, P, np.full(8, angle), np.full(8, zoom),
                          np.full(8, flip))  # fmt: skip

        item = {}
        for lv in range(self.levels):
            step = 2**lv  # patch-frame px per canvas px
            n = P + 2 * (P // 2) // step
            to_frame = np.array(
                [[step, 0, P / 2 - step * n / 2], [0, step, P / 2 - step * n / 2], [0, 0, 1]]
            )
            smooth = lowpass(image, side * zoom / P * step)
            item[f"canvas{lv}"] = crop(smooth, M @ to_frame, n)[:, 0]  # (8, n, n)

        # layout of the 8 centres in the common (rotated, flipped) frame, patch px
        inv = np.linalg.inv(M[0, :2, :2])
        kidx = FLIP_PERM if flip else np.arange(8)
        return {
            **item,
            "layout": torch.from_numpy((centers - centers.mean(0)) @ inv.T).float(),
            "target": torch.from_numpy(transform(np.linalg.inv(M), kpts)).float(),
            "kidx": torch.from_numpy(kidx.copy()).long(),
            "vis": torch.from_numpy(vis > 0),
            "M": torch.from_numpy(M),
            "path": str(path),
        }


def recrop(canvases, shift, patch):
    """canvases: list of (B, 8, n, n); shift (B, 8, 2) patch-frame px from the starting
    centre -> patches (B, 8, L, P, P)."""
    B, K = shift.shape[:2]
    u = torch.arange(patch, device=shift.device, dtype=torch.float32) + 0.5 - patch / 2
    vv, uu = torch.meshgrid(u, u, indexing="ij")
    base = torch.stack([uu, vv], dim=-1)  # (P, P, 2), 0 = patch centre
    out = []
    for lv, c in enumerate(canvases):
        n = c.shape[-1]
        grid = (base + shift.reshape(-1, 1, 1, 2) / 2**lv) * 2 / n
        out.append(
            F.grid_sample(c.reshape(-1, 1, n, n), grid, mode="bilinear",
                          padding_mode="zeros", align_corners=False)
        )  # fmt: skip
    return torch.cat(out, dim=1).view(B, K, len(canvases), patch, patch)


def mirror(batch, patch):
    """The same batch seen in a mirror (flip TTA)."""
    b = {k: v.flip(-1) if k.startswith("canvas") else v for k, v in batch.items()}
    b["kidx"] = torch.from_numpy(FLIP_PERM)[batch["kidx"]]
    b["layout"] = batch["layout"] * torch.tensor([-1.0, 1.0])
    b["target"] = batch["target"].clone()
    b["target"][..., 0] = patch - batch["target"][..., 0]
    return b


def pyramid_step(
    model, batch, device, patch=128, window=56.0, iters=3, sigma=2.0, coord_weight=0.1,
    gamma=0.8, amp_ctx=contextlib.nullcontext, backward=None,
):  # fmt: skip
    """Refine `iters` times -> (loss, coords (B, 8, 2) in the starting patch frame).

    loss = weighted mean over the iterations, weights gamma^(iters - 1 - t). The estimate is
    detached between iterations, so backward (if given) runs once per iteration and the
    memory does not grow with iters.
    """
    canvases = [
        batch[f"canvas{k}"].to(device, non_blocking=True) for k in range(model.levels)
    ]
    kidx, layout = batch["kidx"].to(device), batch["layout"].to(device)
    target, vis = batch["target"].to(device), batch["vis"].to(device)
    w_it = torch.tensor([gamma ** (iters - 1 - t) for t in range(iters)])
    w_it = (w_it / w_it.sum()).tolist()
    limit, stride = patch / 2, model.stride

    shift = torch.zeros_like(target)
    total = 0.0
    for t in range(iters):
        pos = layout + shift
        pos = (pos - pos.mean(1, keepdim=True)) * (window / patch) / 512  # input px / 512
        with amp_ctx():
            logits = model(recrop(canvases, shift, patch), kidx, pos)
        logits = logits.float()
        goal = target - shift  # GT in the current patch
        weight = (vis & ((goal >= 0) & (goal < patch)).all(-1)).float()
        g = goal / stride
        h, w = logits.shape[-2:]
        xs = torch.arange(w, device=device, dtype=torch.float32)
        ys = torch.arange(h, device=device, dtype=torch.float32)[:, None]
        d2 = (xs - g[..., 0, None, None]) ** 2 + (ys - g[..., 1, None, None]) ** 2
        hm = torch.exp(-d2 / (2 * sigma**2))
        loss = w_it[t] * kl_coord_loss(logits, hm, weight, g, coord_weight)
        if backward is not None:
            backward(loss)
        total += loss.detach()
        coords = shift + soft_argmax(logits.detach())[0] * stride
        shift = (coords - patch / 2).clamp(-limit, limit)
    return total, coords


@torch.no_grad()
def refine_pyramid(
    model, img_dir, centers, device, size=(1024, 768), intensity="none", window=56.0,
    patch=128, inner_iters=3, flip=False, batch=8, workers=2, amp_ctx=None, progress=None,
):  # fmt: skip
    """Same contract as refine.refine(): (refined centers dict, mean loss)."""
    ds = PyramidDataset(img_dir, size, intensity, window, patch, model.levels, centers)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    kw = {"patch": patch, "window": window, "iters": inner_iters,
          "amp_ctx": amp_ctx or contextlib.nullcontext}  # fmt: skip
    model.eval()
    out, loss_sum, n = {}, 0.0, 0
    for b in loader if progress is None else progress(loader):
        loss, coords = pyramid_step(model, b, device, **kw)
        if flip:
            _, fc = pyramid_step(model, mirror(b, patch), device, **kw)
            fc[..., 0] = patch - fc[..., 0]
            coords = (coords + fc) / 2
        loss_sum += loss.item() * len(b["path"])
        n += len(b["path"])
        c = coords.cpu().double().numpy()
        for i, p in enumerate(b["path"]):
            out[Path(p).name] = transform(b["M"][i].numpy(), c[i])
    return out, loss_sum / max(n, 1)

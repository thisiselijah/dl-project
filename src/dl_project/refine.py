"""
Coarse-to-fine keypoint refinement ("sparse" computation: only around the 8 points).

Stage 1 predicts the 8 keypoints on the letterboxed image (1024 x 768). For images that
were shrunk a lot to fit (scale < 0.55, mostly large dataset2 images) the error in
original pixels is about 2x larger, because fine detail was lost in the downscale.
Stage 2 cuts one small patch per keypoint from the ORIGINAL image and predicts the
keypoint again inside it (models/refiner.py).

Patch geometry (all coordinates continuous, pixel j spans [j, j + 1)):
    window  side of the patch in letterbox-input pixels (default 56, i.e. +/- 28 px;
            stage-1 errors are a few px, the PCK threshold is ~5 px)
    patch   side of the patch in patch pixels (default 128): 128 / 56 = 2.3x the
            stage-1 resolution, about the native resolution of a 0.45-scale image
    A 3x3 matrix M maps patch coords -> original-image coords (rotation / zoom /
    horizontal flip for training augmentation); patches are sampled with grid_sample.

Training: patches are centred on the GT plus Gaussian jitter (simulating stage-1
errors), so stage 1 is not needed. Validation / inference: centred on the stage-1
predictions. A horizontally flipped patch shows the mirrored keypoint, so its target
channel is swapped left <-> right (FLIP_PERM), as in flip TTA.
"""

from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import INTENSITY_MODES, load_ordered_gt, normalize_intensity
from .losses import kl_coord_loss, sar_decode, sar_loss, soft_argmax

# keypoint index after a horizontal mirror (left <-> right, same type)
FLIP_PERM = np.array([2, 3, 0, 1, 6, 7, 4, 5])


def letterbox_scale(W, H, size=(1024, 768)):
    """Same scale as MTDDH_Dataset's letterbox: input px = original px * scale."""
    return min(size[0] / W, size[1] / H)


def patch_to_orig(centers, side, patch, angle=None, zoom=None, flip=None):
    """Affine maps patch coords -> original-image coords, one per patch.

    centers (N, 2) original px, side scalar or (N,) original px covered by the patch,
    angle (N,) radians, zoom (N,) (> 1 = see more), flip (N,) bool -> M (N, 3, 3)
    orig = centre + R(angle) @ (side * zoom / patch) * [fx * (u - P/2), v - P/2]
    """
    centers = np.asarray(centers, dtype=np.float64)
    N = len(centers)
    side = np.broadcast_to(np.asarray(side, dtype=np.float64), (N,))
    angle = np.zeros(N) if angle is None else np.asarray(angle, dtype=np.float64)
    zoom = np.ones(N) if zoom is None else np.asarray(zoom, dtype=np.float64)
    fx = np.where(np.zeros(N, bool) if flip is None else flip, -1.0, 1.0)

    s = side * zoom / patch  # original px per patch px
    cos, sin = np.cos(angle), np.sin(angle)
    M = np.zeros((N, 3, 3))
    M[:, 0, 0], M[:, 0, 1] = cos * s * fx, -sin * s
    M[:, 1, 0], M[:, 1, 1] = sin * s * fx, cos * s
    M[:, :2, 2] = centers - M[:, :2, :2] @ np.array([patch / 2, patch / 2])
    M[:, 2, 2] = 1.0
    return M


def transform(M, pts):
    """M (N, 3, 3), pts (N, 2) -> (N, 2)"""
    return np.einsum("nij,nj->ni", M[:, :2, :2], pts) + M[:, :2, 2]


def crop(image, M, patch):
    """image (H, W) float tensor, M (N, 3, 3) patch -> orig -> patches (N, 1, P, P).
    Bilinear; outside the image is 0 (like the letterbox padding)."""
    H, W = image.shape
    N = len(M)
    u = torch.arange(patch, dtype=torch.float64) + 0.5  # pixel centres
    vv, uu = torch.meshgrid(u, u, indexing="ij")
    pts = torch.stack([uu, vv], dim=-1).reshape(-1, 2)  # (P*P, 2) as (x, y)
    Mt = torch.from_numpy(M)
    q = pts @ Mt[:, :2, :2].transpose(1, 2) + Mt[:, None, :2, 2]  # (N, P*P, 2)
    # align_corners=False: -1 / +1 are the outer edges of the image
    grid = torch.stack([2 * q[..., 0] / W - 1, 2 * q[..., 1] / H - 1], dim=-1)
    grid = grid.float().view(1, N * patch, patch, 2)
    out = F.grid_sample(
        image[None, None], grid, mode="bilinear", padding_mode="zeros",
        align_corners=False,
    )  # fmt: skip
    return out.view(N, 1, patch, patch)


def _uniform(low, high, n):
    return torch.empty(n).uniform_(low, high).numpy()


class RefineDataset(Dataset):
    """One item = one image -> its 8 patches.

    centers: None (training: GT + jitter) or {image file name: (8, 2) original px}
    (stage-1 predictions). jitter / max_offset / window are in letterbox-input px.
    """

    def __init__(
        self,
        img_dir,
        size=(1024, 768),
        intensity="none",
        window=56.0,
        patch=128,
        centers=None,
        jitter=5.0,
        max_offset=18.0,
        augment=False,
        rotate=15.0,
        zoom=0.15,
        gamma=0.2,
        gain=0.2,
        flip=True,
        limit=None,
    ):
        assert intensity in INTENSITY_MODES, intensity
        self.paths = sorted(
            list(Path(img_dir).glob("*.jpg")) + list(Path(img_dir).glob("*.png"))
        )[:limit]
        if centers is not None:  # only the images that have a stage-1 prediction
            self.paths = [p for p in self.paths if p.name in centers]
        self.size, self.intensity = size, intensity
        self.window, self.patch = window, patch
        self.centers = centers
        self.jitter, self.max_offset = jitter, max_offset
        self.augment = augment
        self.rotate, self.zoom, self.gamma, self.gain = rotate, zoom, gamma, gain
        self.flip = flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        img = Image.open(path).convert("L")
        W, H = img.size
        kpts, vis, _ = load_ordered_gt(path, H, W)
        scale = letterbox_scale(W, H, self.size)
        img = normalize_intensity(img, self.intensity)  # same as stage 1
        image = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)

        if self.centers is not None:
            centers = np.asarray(self.centers[path.name], dtype=np.float64)
        else:
            off = torch.randn(8, 2).numpy() * self.jitter
            off = np.clip(off, -self.max_offset, self.max_offset)
            centers = kpts + off / scale

        angle = zoom = flip = None
        if self.augment:
            angle = np.radians(_uniform(-self.rotate, self.rotate, 8))
            zoom = _uniform(1 - self.zoom, 1 + self.zoom, 8)
            if self.flip:
                flip = torch.rand(8).numpy() < 0.5
        M = patch_to_orig(centers, self.window / scale, self.patch, angle, zoom, flip)
        patches = crop(image, M, self.patch)
        if self.augment:
            g = torch.empty(8, 1, 1, 1).uniform_(1 - self.gamma, 1 + self.gamma)
            k = torch.empty(8, 1, 1, 1).uniform_(1 - self.gain, 1 + self.gain)
            patches = (patches.clamp_min(0) ** g * k).clamp(0, 1)

        target = transform(np.linalg.inv(M), kpts)  # GT in patch px
        kidx = np.arange(8) if flip is None else np.where(flip, FLIP_PERM, np.arange(8))
        inside = ((target >= 0) & (target < self.patch)).all(-1)
        return {
            "patch": patches,  # (8, 1, P, P)
            "target": torch.from_numpy(target).float(),  # (8, 2) patch px
            "kidx": torch.from_numpy(kidx).long(),  # (8,) channel to read
            "weight": torch.from_numpy((vis > 0) & inside).float(),  # (8,)
            "M": torch.from_numpy(M),  # (8, 3, 3) float64 patch -> orig
            "gt": torch.from_numpy(kpts).double(),  # (8, 2) orig px
            "path": str(path),
        }


def patch_loss_and_coords(model, batch, device, sigma=2.0, coord_weight=0.1):
    """Forward the patches of a batch -> (loss, coords (B, 8, 2) in patch px).

    Only the channel of each patch's own keypoint (kidx) is used. The loss and decoding
    follow the model's head; coord_weight only applies to the heatmap head.
    """
    patches = batch["patch"].to(device, non_blocking=True).flatten(0, 1)
    kidx = batch["kidx"].to(device).flatten()
    target = batch["target"].to(device).flatten(0, 1)
    weight = batch["weight"].to(device).flatten()

    out = model(patches)  # (N, 8, h, w), or (N, 8, 4, h, w) for the SAR head
    out = out[torch.arange(len(kidx), device=device), kidx]
    stride = model.stride if hasattr(model, "stride") else model.module.stride
    h, w = out.shape[-2:]
    t = target / stride  # heatmap px, same convention as Codec.encode
    xs = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, w)
    ys = torch.arange(h, device=device, dtype=torch.float32).view(1, h, 1)
    hm = torch.exp(
        -((xs - t[:, 0, None, None]) ** 2 + (ys - t[:, 1, None, None]) ** 2)
        / (2 * sigma**2)
    )  # (N, h, w)
    if model.head_type == "sar":
        loss = sar_loss(out, hm, weight, t, model.sar_scale, model.sar_aux)
        coords = sar_decode(out)
    else:
        logits = out[:, None]  # (N, 1, h, w)
        loss = kl_coord_loss(logits, hm[:, None], weight[:, None], t[:, None], coord_weight)
        coords = soft_argmax(logits)[0][:, 0]
    B = batch["patch"].shape[0]
    return loss, (coords * stride).view(B, 8, 2)


@torch.no_grad()
def refine(
    model, img_dir, centers, device, size=(1024, 768), intensity="none", window=56.0,
    patch=128, flip=False, batch=8, workers=2, amp_ctx=None, progress=None,
):  # fmt: skip
    """Refine stage-1 predictions.

    centers {image file name: (8, 2) original px} -> (refined dict of the same form,
    mean patch loss). flip=True also runs the mirrored patch (left/right channel
    swapped) and averages the two coordinates.
    """
    import contextlib

    ds = RefineDataset(
        img_dir, size, intensity, window, patch, centers=centers, augment=False
    )
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    amp_ctx = amp_ctx or contextlib.nullcontext
    model.eval()
    out, loss_sum, n = {}, 0.0, 0
    for b in loader if progress is None else progress(loader):
        with amp_ctx():
            loss, coords = patch_loss_and_coords(model, b, device)
            if flip:
                fb = dict(b)
                fb["patch"] = b["patch"].flip(-1)
                fb["kidx"] = torch.from_numpy(FLIP_PERM)[b["kidx"]]
                fb["target"] = b["target"].clone()
                fb["target"][..., 0] = patch - b["target"][..., 0]
                _, fc = patch_loss_and_coords(model, fb, device)
                fc[..., 0] = patch - fc[..., 0]  # mirror back
                coords = (coords + fc) / 2
        loss_sum += loss.item() * len(b["path"])
        n += len(b["path"])
        M = b["M"].numpy()
        c = coords.float().cpu().double().numpy()
        for i, p in enumerate(b["path"]):
            out[Path(p).name] = transform(M[i], c[i])
    return out, loss_sum / max(n, 1)


def refine_predictions(res, model, img_dir, device, cfg, iters=1, mix=None, **kw):
    """evaluate.predict() result -> a copy with refined res["pred"] (stage-1 maxvals kept).

    cfg: the refiner checkpoint args (window, patch, intensity, size, mix).
    mix: final pred = (1 - mix) * stage 1 + mix * refined. The two stages make roughly
    independent errors, so averaging (0.5) beats either alone: val PCK 0.822 (stage 1),
    0.831 (refined), 0.834 (mix 0.5). Default: the checkpoint's mix, else 0.5.
    """
    mix = cfg.get("mix", 0.5) if mix is None else mix
    names = [Path(p).name for p in res["paths"]]
    centers = dict(zip(names, res["pred"]))
    loss = res["loss"]
    run = refine
    if cfg.get("refiner", "patch") == "pyramid":
        from .pyramid import refine_pyramid

        run = partial(refine_pyramid, inner_iters=cfg["iters"])
    for _ in range(iters):
        centers, loss = run(
            model, img_dir, centers, device, size=tuple(cfg["size"]),
            intensity=cfg["intensity"], window=cfg["window"], patch=cfg["patch"], **kw,
        )  # fmt: skip
    out = dict(res)
    out["pred_refined"] = np.stack([centers[n] for n in names])  # without stage 1
    out["pred"] = (1 - mix) * res["pred"] + mix * out["pred_refined"]
    out["loss"] = loss
    return out


def build_refiner(cfg, pretrained=False):
    if cfg.get("refiner", "patch") == "pyramid":
        from .models.pyramid_refiner import PyramidRefiner

        return PyramidRefiner(
            levels=cfg["levels"], point_attn=cfg["point_attn"], pretrained=pretrained
        )
    from .models.refiner import PatchRefiner

    return PatchRefiner(
        pretrained=pretrained,
        head=cfg.get("head", "heatmap"),  # checkpoints saved before --head existed
        sar_scale=cfg.get("sar_scale", 16.0),
        sar_aux=cfg.get("sar_aux", 1.0),
    )


if __name__ == "__main__":
    # geometry self-check: patch <-> original round trip, and the sampled pixel
    rng = np.random.default_rng(0)
    c = rng.uniform(50, 150, (8, 2))
    M = patch_to_orig(c, 40.0, 128, rng.uniform(-0.3, 0.3, 8), rng.uniform(0.8, 1.2, 8),
                      rng.random(8) < 0.5)  # fmt: skip
    assert np.allclose(transform(M, np.full((8, 2), 64.0)), c)  # patch centre -> centre
    p = rng.uniform(0, 128, (8, 2))
    assert np.allclose(transform(np.linalg.inv(M), transform(M, p)), p)
    img = torch.zeros(200, 200)
    img[100, 120] = 1.0  # pixel centre (120.5, 100.5)
    # the patch centre (16, 16) is the corner shared by patch pixels 15 and 16, so the
    # bright pixel centred on it is split evenly over those 2 x 2 patch pixels
    P = crop(img, patch_to_orig(np.array([[120.5, 100.5]]), 32.0, 32), 32)[0, 0]
    assert torch.allclose(P[15:17, 15:17], torch.full((2, 2), 0.25), atol=1e-3), P[
        14:18, 14:18
    ]
    assert torch.isclose(P.sum(), torch.tensor(1.0), atol=1e-3)
    print("geometry ok")

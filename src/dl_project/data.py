"""
Description: data.py is used to define the MTDDH dataset object.
Author: Hsu, Chao-Lin
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .utils import load_gt

INTENSITY_MODES = ("none", "zscore", "equalize")
# zscore target: dataset1 / dataset2 differ mostly in brightness (mean ~92 vs ~142 of 255)
TARGET_MEAN, TARGET_STD = 128.0, 64.0


def normalize_intensity(img, mode):
    """img: PIL grayscale image (before letterbox padding) -> same, with
    none     unchanged
    zscore   per-image mean / std matched to TARGET_MEAN / TARGET_STD, clipped to 0..255
    equalize global histogram equalization (PIL ImageOps.equalize)
    """
    if mode == "none":
        return img
    if mode == "equalize":
        return ImageOps.equalize(img)
    if mode == "zscore":
        a = np.asarray(img, dtype=np.float32)
        a = (a - a.mean()) / (a.std() + 1e-6) * TARGET_STD + TARGET_MEAN
        return Image.fromarray(np.clip(a, 0, 255).round().astype(np.uint8))
    raise ValueError(f"unknown intensity mode {mode!r}, choose from {INTENSITY_MODES}")


def load_ordered_gt(path, H, W):
    """GT of one image in the fixed keypoint order used everywhere:
    the 2 pelvis objects, then the 2 femur objects, each pair sorted left to right
    (by box cx), 2 keypoints per object.
    -> kpts (8, 2) original pixels, vis (8,), boxes (4, 4) cxcywh original pixels
    """
    gt = load_gt(path, H=H, W=W)
    assert gt is not None, f"no label for {path}"
    cls, box, kpts, vis = gt

    order = []
    for c in (0, 1):
        idx = np.where(cls == c)[0]  # indices of objects whose class is c
        idx = idx[np.argsort(box[idx, 0])]  # sort them by box cx (left to right)
        order.extend(idx)
    return kpts[order].reshape(8, 2), vis[order].reshape(8), box[order]


class MTDDH_Dataset(Dataset):
    """
    TODO: This is for the training with my model
    """

    def __init__(
        self, img_dir, size=(1024, 768), transform=None, intensity="none"
    ) -> None:
        """transform: optional callable (canvas uint8 (H, W), kpts (8, 2)) ->
        (canvas float32 in [0, 1], kpts), applied after letterbox (e.g. TrainAugment).
        intensity: per-image brightness normalization, see normalize_intensity."""
        assert intensity in INTENSITY_MODES, intensity
        self.intensity = intensity
        self.paths = sorted(
            list(Path(img_dir).glob("*.jpg")) + list(Path(img_dir).glob("*.png"))
        )
        self.size = size
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        img = Image.open(path).convert("L")
        W, H = img.size
        kpts8, vis, boxes = load_ordered_gt(path, H, W)

        tw, th = self.size
        scale = min(tw / W, th / H)
        new_w, new_h = round(W * scale), round(H * scale)
        pad_x, pad_y = (tw - new_w) // 2, (th - new_h) // 2

        canvas = np.zeros((th, tw), dtype=np.uint8)
        resized = img.resize((new_w, new_h), Image.BILINEAR)
        # normalize the image itself, so the letterbox padding stays 0
        resized = normalize_intensity(resized, self.intensity)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = np.array(resized)

        kpts_in = kpts8 * scale + np.array([pad_x, pad_y])

        if self.transform is not None:
            # meta (scale, pad, kpts_orig) still describes the un-augmented letterbox
            canvas, kpts_in = self.transform(canvas, kpts_in)
            image = torch.from_numpy(np.ascontiguousarray(canvas, dtype=np.float32))
        else:
            image = torch.from_numpy(canvas).float().div(255)
        image = image.unsqueeze(0).repeat(3, 1, 1)
        kpts_t = torch.from_numpy(kpts_in).float()

        return {
            "image": image,  # (3, th, tw)
            "kpts": kpts_t,  # (8, 2) input-image coords
            "vis": torch.from_numpy(vis).float(),  # (8,)
            "meta": {
                "path": str(path),  # str, not Path; default collate can't handle Path
                "orig_size": torch.tensor([H, W]),
                "scale": scale,
                "pad": torch.tensor([pad_x, pad_y]),
                "boxes": torch.from_numpy(boxes).float(),  # (4, 4) original pixels
                "kpts_orig": torch.from_numpy(
                    kpts8
                ).float(),  # (8, 2) original pixels, handy for evaluation
            },
        }

"""
Training-time data augmentation for MTDDH_Dataset.

Applied after letterbox, on the (H, W) grayscale canvas in input-image coordinates:
    - geometric: random rotation, scale and translation around the canvas centre
      (one affine warp; the keypoints get the same matrix)
    - intensity: random gamma and gain (multiplicative, so the black padding stays 0)

No horizontal flip: it would swap the patient's left and right hips.
"""

import math

import numpy as np
import torch
from PIL import Image


def _uniform(low, high):
    # torch RNG: seeded per DataLoader worker (and per DDP rank via the base seed)
    return torch.empty(1).uniform_(low, high).item()


class TrainAugment:
    def __init__(
        self,
        rotate=10.0,  # max degrees, either direction
        scale=0.15,  # zoom factor in [1 - scale, 1 + scale]
        translate=0.05,  # max shift as a fraction of the canvas size
        gamma=0.2,  # gamma in [1 - gamma, 1 + gamma]
        gain=0.2,  # intensity multiplied by [1 - gain, 1 + gain]
    ):
        self.rotate = rotate
        self.scale = scale
        self.translate = translate
        self.gamma = gamma
        self.gain = gain

    def affine_matrix(self, w, h):
        """Random forward affine (2, 3): p' = A @ p + b, in pixel coords."""
        angle = math.radians(_uniform(-self.rotate, self.rotate))
        s = _uniform(1 - self.scale, 1 + self.scale)
        tx = _uniform(-self.translate, self.translate) * w
        ty = _uniform(-self.translate, self.translate) * h

        A = s * np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        )
        c = np.array([w / 2, h / 2])
        b = c + np.array([tx, ty]) - A @ c
        return np.concatenate([A, b[:, None]], axis=1)

    def __call__(self, canvas, kpts):
        """canvas (H, W) uint8, kpts (K, 2) -> canvas (H, W) float32 in [0, 1], kpts (K, 2)"""
        h, w = canvas.shape

        # geometric: PIL wants the inverse map (output pixel -> input pixel)
        M = self.affine_matrix(w, h)
        A, b = M[:, :2], M[:, 2]
        Ai = np.linalg.inv(A)
        bi = -Ai @ b
        coeffs = (Ai[0, 0], Ai[0, 1], bi[0], Ai[1, 0], Ai[1, 1], bi[1])
        warped = Image.fromarray(canvas).transform(
            (w, h), Image.AFFINE, coeffs, resample=Image.BILINEAR, fillcolor=0
        )
        kpts = kpts @ A.T + b

        # intensity
        img = np.asarray(warped, dtype=np.float32) / 255.0
        img = img ** _uniform(1 - self.gamma, 1 + self.gamma)
        img = np.clip(img * _uniform(1 - self.gain, 1 + self.gain), 0.0, 1.0)
        return img, kpts

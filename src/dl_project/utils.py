from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


def load_gt(image_path, H, W):
    """
    Purpose: Loading the ground truth
    cls : classes
    box : bounding box of an object
    kpts: keypoint coordinates
    vis : visibility of each keypoint
    ---
    The format would be <cls> <cx> <cy> <w> <h> <kx0> <ky0> <v0> <kx1> <ky1> <v1>
    """
    p = Path(image_path)
    label_path = Path(f"{p.parent.parent}/labels/{p.stem}.txt")

    if label_path.exists():
        data = np.loadtxt(label_path).reshape(
            -1, 11
        )  # -1 means this dim is automatically determined by NumPy
        cls = data[:, 0].astype(int)
        box = data[:, 1:5]
        box[:, [0, 2]] *= W
        box[:, [1, 3]] *= H
        kp = data[:, 5:].reshape(-1, 2, 3)
        kpts = kp[..., :2]  # recap: In NumPy, `...` means multiple `:`
        kpts[..., 0] *= W
        kpts[..., 1] *= H
        vis = kp[:, :, 2]
        return cls, box, kpts, vis

    return None


def match(g_box, p_box):
    """g_box(M, 4), p_box(P, 4), both cxcywh pixel, already filtered to one class
    match pairs each ground-truth box with at most one predicted box of the same 
    class, using the minimum total center distance and rejecting any pair farther 
    apart than the GT box's long side; GT boxes left without a pair count as missed 
    detections.
    Returns: pairs list of (i, j)
             unmatched list of i
    """
    g_c = g_box[:, :2]
    p_c = p_box[:, :2]
    D = np.linalg.norm(g_c[:, None, :] - p_c[None, :, :], axis=-1)

    rows, cols = linear_sum_assignment(D)

    pairs = []

    for i, j in zip(rows, cols):
        if D[i, j] <= g_box[i, 2:].max():
            pairs.append((i, j))
    matched = {i for i, _ in pairs}
    unmatched = [i for i in range(len(g_box)) if i not in matched]
    return pairs, unmatched

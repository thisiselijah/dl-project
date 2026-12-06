"""
Pose mAP50-95 (OKS-based), following Ultralytics' PoseValidator so ResTransFPN and YOLO
are scored the same way (ultralytics 8.4: utils/metrics.py kpt_iou / ap_per_class /
compute_ap, engine/validator.py match_predictions).

    OKS(gt, pred) = sum_k v_k * exp(-d_k^2 / (2 * (2 sigma_k)^2 * area)) / sum_k v_k
        area   = GT box w * h * 0.53            (0.53 from xtcocotools cocoeval)
        sigma  = 1 / K for every keypoint       (Ultralytics' default for non-COCO keypoints;
                                                 K = 2 here, so sigma = 0.5)
    per image: predictions in descending score order greedily claim the unclaimed GT of
    the same class with the highest OKS, separately at each threshold 0.50:0.05:0.95
    per class: AP = area under the precision envelope, 101-point interpolation (COCO)
    mAP50-95 = mean over classes and the 10 thresholds; mAP50 = threshold 0.50 only

OKS is scale-invariant, so any coordinate frame works as long as keypoints and boxes
share it (original-image pixels in evaluate.py).
"""

import numpy as np

THRESHOLDS = np.linspace(0.5, 0.95, 10)
AREA_SCALE = 0.53
_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 has only trapz


def oks(gt_kpts, gt_vis, pred_kpts, area, sigma, eps=1e-7):
    """gt_kpts (N, K, 2), gt_vis (N, K), pred_kpts (M, K, 2), area (N,) -> (N, M)"""
    d = ((gt_kpts[:, None] - pred_kpts[None]) ** 2).sum(-1)  # (N, M, K)
    e = d / ((2 * sigma) ** 2 * (area[:, None, None] + eps) * 2)
    mask = (gt_vis != 0)[:, None, :]  # (N, 1, K)
    return (np.exp(-e) * mask).sum(-1) / (mask.sum(-1) + eps)


def match(pred_cls, gt_cls, iou, thresholds=THRESHOLDS):
    """Greedy matching; predictions must be sorted by descending score.

    pred_cls (M,), gt_cls (N,), iou (N, M) -> correct (M, T) bool
    """
    T = len(thresholds)
    correct = np.zeros((len(pred_cls), T), dtype=bool)
    iou = iou * (gt_cls[:, None] == pred_cls[None])  # zero out the wrong classes
    claimed = np.zeros((len(gt_cls), T), dtype=bool)
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(claimed, 0, iou[:, j, None])  # (N, T)
        k = available.argmax(0)  # best unclaimed GT at each threshold
        correct[j] = available[k, range(T)] >= thresholds
        claimed[k, range(T)] |= correct[j]
    return correct


def compute_ap(recall, precision):
    """COCO 101-point interpolated AP of one precision-recall curve."""
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))  # precision envelope
    x = np.linspace(0, 1, 101)
    return _trapz(np.interp(x, mrec, mpre), x)


def ap_per_class(tp, conf, pred_cls, target_cls, eps=1e-16):
    """tp (P, T), conf (P,), pred_cls (P,), target_cls (G,) -> classes, ap (C, T)"""
    order = np.argsort(-conf, kind="stable")
    tp, pred_cls = tp[order], pred_cls[order]
    classes, n_gt = np.unique(target_cls, return_counts=True)
    ap = np.zeros((len(classes), tp.shape[1]))
    for ci, c in enumerate(classes):
        sel = pred_cls == c
        if not sel.any():
            continue
        tpc = tp[sel].cumsum(0)
        fpc = (1 - tp[sel]).cumsum(0)
        recall = tpc / (n_gt[ci] + eps)
        precision = tpc / (tpc + fpc)
        for t in range(tp.shape[1]):
            ap[ci, t] = compute_ap(recall[:, t], precision[:, t])
    return classes, ap


def pose_map(images, num_kpts=None, sigma=None):
    """Pose mAP over a dataset.

    images: iterable of dicts, one per image, with numpy arrays
        pred_kpts (M, K, 2), pred_scores (M,), pred_cls (M,)
        gt_kpts (N, K, 2), gt_vis (N, K), gt_boxes (N, 4) cxcywh, gt_cls (N,)
    Returns {"map50_95", "map50", "ap50_95_per_class": {cls: ap}}
    """
    tps, confs, pcls, tcls = [], [], [], []
    for im in images:
        K = num_kpts or im["gt_kpts"].shape[1]
        s = np.full(K, 1.0 / K) if sigma is None else np.asarray(sigma)
        order = np.argsort(-im["pred_scores"], kind="stable")
        pk, ps, pc = (
            im["pred_kpts"][order],
            im["pred_scores"][order],
            im["pred_cls"][order],
        )
        gc = np.asarray(im["gt_cls"])
        tcls.append(gc)
        if len(pc) == 0:
            continue
        if len(gc) == 0:
            tps.append(np.zeros((len(pc), len(THRESHOLDS)), dtype=bool))
        else:
            area = im["gt_boxes"][:, 2] * im["gt_boxes"][:, 3] * AREA_SCALE
            iou = oks(im["gt_kpts"], im["gt_vis"], pk, area, s)
            tps.append(match(pc, gc, iou))
        confs.append(ps)
        pcls.append(pc)

    target_cls = np.concatenate(tcls)
    if not tps:
        return {"map50_95": 0.0, "map50": 0.0, "ap50_95_per_class": {}}
    classes, ap = ap_per_class(
        np.concatenate(tps).astype(float),
        np.concatenate(confs),
        np.concatenate(pcls),
        target_cls,
    )
    return {
        "map50_95": float(ap.mean()),
        "map50": float(ap[:, 0].mean()),
        "ap50_95_per_class": {int(c): float(a) for c, a in zip(classes, ap.mean(1))},
    }

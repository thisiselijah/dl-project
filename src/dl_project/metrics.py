import numpy as np
from mmpose.evaluation.functional import keypoint_nme, keypoint_pck_accuracy


def bbox_norm_factor(bbox: np.ndarray, xyxy: bool = False):
    """ """
    if xyxy:
        w = bbox[:, 2] - bbox[:, 0]
        h = bbox[:, 3] - bbox[:, 1]
    else: 
        w = bbox[:, 2]
        h = bbox[:, 3]
    
    
    return np.tile(np.maximum(w, h)[:, None], (1, 2))


def nme(pred, gt, mask, bbox, xyxy=False):
    """ """
    return keypoint_nme(
        pred, gt, mask, normalize_factor=bbox_norm_factor(bbox, xyxy)
    )


def pck05(pred, gt, mask, bbox, thr=0.05, xyxy=False):
    """ """
    _, pck05, _ = keypoint_pck_accuracy(
        pred, gt, mask, thr=0.05, norm_factor=bbox_norm_factor(bbox, xyxy)
    )
    return pck05

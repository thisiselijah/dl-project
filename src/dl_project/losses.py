"""
Heatmap losses for ResTransFPN.

    mse : weighted per-pixel MSE against the Gaussian target (SimpleBaseline / HRNet)
    kl  : the head outputs logits; softmax over the H*W pixels of each keypoint gives a
          distribution p. Loss = KL(q || p) + coord_weight * L1(soft-argmax(p), GT)
          q = the Gaussian target normalized to sum to 1, coordinates in heatmap pixels.
          The KL term shapes the distribution, the coordinate term trains the soft-argmax
          read-out directly (sub-pixel, differentiable), cf. DSNT / integral regression.

Everything is computed in fp32, whatever the autocast dtype of the model.
"""

import torch

EPS = 1e-12


def soft_argmax(logits):
    """logits (B, K, H, W) -> coords (B, K, 2) in heatmap pixels (x, y), probs (B, K, H, W).

    Pixel (i, j) has centre (x=j, y=i), the same grid Codec.encode puts the Gaussian on.
    """
    B, K, H, W = logits.shape
    probs = logits.float().flatten(2).softmax(-1).view(B, K, H, W)
    xs = torch.arange(W, dtype=torch.float32, device=logits.device)
    ys = torch.arange(H, dtype=torch.float32, device=logits.device)
    x = (probs.sum(2) * xs).sum(-1)  # marginal over rows, then E[x]
    y = (probs.sum(3) * ys).sum(-1)
    return torch.stack([x, y], dim=-1), probs


def mse_loss(pred, target, weight):
    """Weighted MSE: (B, K, H, W) vs (B, K, H, W), weight (B, K)."""
    return (((pred.float() - target) ** 2).mean(dim=(2, 3)) * weight).mean()


def kl_coord_loss(logits, target, weight, kpts_hm, coord_weight=0.1):
    """KL(q || softmax(logits)) + coord_weight * L1 of the soft-argmax coordinates.

    logits, target (B, K, H, W); weight (B, K); kpts_hm (B, K, 2) GT in heatmap pixels.
    Both terms are averaged over the labeled keypoints (weight > 0).
    """
    log_p = logits.float().flatten(2).log_softmax(-1)  # (B, K, H*W)
    q = target.float().flatten(2)
    q = q / q.sum(-1, keepdim=True).clamp_min(EPS)
    kl = (q * (q.clamp_min(EPS).log() - log_p)).sum(-1)  # (B, K)

    coords, _ = soft_argmax(logits)
    l1 = (coords - kpts_hm.float()).abs().sum(-1)  # (B, K)

    n = weight.sum().clamp_min(1.0)
    return ((kl + coord_weight * l1) * weight).sum() / n


class KeypointLoss:
    """One callable for train.py and evaluate.py, so val loss = train loss."""

    def __init__(self, kind="mse", coord_weight=0.1, stride=4):
        assert kind in ("mse", "kl"), kind
        self.kind = kind
        self.coord_weight = coord_weight
        self.stride = stride

    def __call__(self, out, target, weight, kpts):
        """kpts (B, K, 2) in input-image pixels (only used by kl)."""
        if self.kind == "mse":
            return mse_loss(out, target, weight)
        return kl_coord_loss(
            out, target, weight, kpts.to(out.device) / self.stride, self.coord_weight
        )

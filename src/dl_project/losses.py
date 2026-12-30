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
import torch.nn.functional as F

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


def _sar_votes(out):
    """SARHead output (N, 4, H, W) -> log p (N, H*W), voted coords (N, H*W, 2) as
    fractions of the map side. p = sigmoid(conf) normalized to sum to 1 over the cells."""
    N, _, H, W = out.shape
    out = out.float()
    log_conf = F.logsigmoid(out[:, 0].flatten(1))
    log_p = log_conf - log_conf.logsumexp(-1, keepdim=True)
    ys, xs = torch.meshgrid(
        torch.arange(H, device=out.device) / H,
        torch.arange(W, device=out.device) / W,
        indexing="ij",
    )
    cells = torch.stack([xs, ys], dim=-1).view(1, H * W, 2)
    return log_p, cells - out[:, 1:3].flatten(2).transpose(1, 2)


def sar_decode(out):
    """SARHead output (N, 4, H, W) -> coords (N, 2) in heatmap pixels: the vote of the most
    confident cell (not an average, so two candidate locations are never blended)."""
    log_p, votes = _sar_votes(out)
    best = votes[torch.arange(len(out), device=out.device), log_p.argmax(-1)]
    return best * best.new_tensor([out.shape[-1], out.shape[-2]])


def sar_loss(out, target, weight, kpts_hm, scale=16.0, aux_weight=1.0):
    """-log sum_i p_i * exp(-scale * |vote_i - GT|_1)  +  aux_weight * KL(heatmap).

    out (N, 4, H, W); target (N, H, W) Gaussian; weight (N,); kpts_hm (N, 2) GT in heatmap
    pixels. scale is per map side: 16 on a 32-cell map means a decay length of 2 cells.
    """
    H, W = out.shape[-2:]
    log_p, votes = _sar_votes(out)
    gt = kpts_hm.float() / kpts_hm.new_tensor([W, H])
    l1 = (votes - gt[:, None]).abs().sum(-1)
    nll = -(log_p - scale * l1).logsumexp(-1)  # (N,)
    loss = (nll * weight).sum() / weight.sum().clamp_min(1.0)
    if aux_weight:
        aux = kl_coord_loss(
            out[:, 3:4], target[:, None], weight[:, None], kpts_hm[:, None], 0.0
        )
        loss = loss + aux_weight * aux
    return loss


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

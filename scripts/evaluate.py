"""Evaluate a trained keypoint-model checkpoint on the MTDDH dataset (Pose mAP50-95, NME, PCK@0.05).

Usage (from the repo root):
    uv run python scripts/evaluate.py --weights runs/fused/<name>/best.pt --split test
    uv run python scripts/evaluate.py --weights ... --split test --save-csv preds.csv
    # two-stage: stage-1 model + patch refiner (scripts/train_refine.py)
    uv run python scripts/evaluate.py --weights <stage1>/best.pt --refiner <refiner>/best.pt

The model always outputs 8 keypoints in a fixed order (left/right pelvis, then
left/right femur), so no matching step is needed, unlike the YOLO evaluation.
NME is normalized by the long side of each GT object box, as in the assignment.
Pose mAP follows Ultralytics' OKS definition (see dl_project/pose_map.py); each of the
4 objects is scored by the mean heatmap peak of its 2 keypoints.
"""

import argparse
import contextlib
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dl_project.codec import Codec
from dl_project.data import MTDDH_Dataset
from dl_project.losses import KeypointLoss
from dl_project.metrics import nme, pck05
from dl_project.models import build_model
from dl_project.pose_map import pose_map
from dl_project.refine import build_refiner, refine_predictions

# keypoint order produced by MTDDH_Dataset (image-left first within each class)
KPT_NAMES = [
    "pelvis_L_ASM",
    "pelvis_L_TCC",
    "pelvis_R_ASM",
    "pelvis_R_TCC",
    "femur_L_FHC",
    "femur_L_MOFM",
    "femur_R_FHC",
    "femur_R_MOFM",
]


def pick_device(device=None):
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, enabled, dtype=torch.float16):
    """Mixed precision on CUDA; a no-op elsewhere (older torch rejects autocast on MPS)."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def predict(
    model, loader, codec, device, amp=True, progress=True, amp_dtype=torch.float16,
    criterion=None,
):  # fmt: skip
    """Run the model over a loader and return predictions in original-image pixels.

    Returns a dict of numpy arrays:
        pred, gt (N, 8, 2), vis (N, 8), boxes (N, 4, 4) cxcywh, maxvals (N, 8),
        paths (list of N str), loss (mean of criterion, default weighted heatmap MSE)
    """
    criterion = criterion or KeypointLoss("mse")
    model.eval()
    use_amp = amp and device.type == "cuda"
    out = {k: [] for k in ("pred", "gt", "vis", "boxes", "maxvals", "paths")}
    loss_sum, n = 0.0, 0

    for batch in tqdm(
        loader, desc="eval", disable=not progress, leave=False, ncols=100
    ):
        images = batch["image"].to(device, non_blocking=True)
        with autocast(device, use_amp, amp_dtype):
            heatmaps = model(images)
        heatmaps = heatmaps.float().cpu()

        # loss, same definition as in training
        targets = [codec.encode(k, v) for k, v in zip(batch["kpts"], batch["vis"])]
        tgt = torch.stack([t for t, _ in targets])
        w = torch.stack([w for _, w in targets])
        loss = criterion(heatmaps, tgt, w, batch["kpts"])
        loss_sum += loss.item() * len(images)
        n += len(images)

        # heatmap -> input-image coords -> original-image coords
        coords, maxvals = codec.decode(heatmaps)
        meta = batch["meta"]
        pad = meta["pad"].double()[:, None, :]  # (B, 1, 2)
        scale = meta["scale"].double()[:, None, None]  # (B, 1, 1)
        pred = (coords.double() - pad) / scale

        out["pred"].append(pred.numpy())
        out["gt"].append(meta["kpts_orig"].double().numpy())
        out["vis"].append(batch["vis"].numpy())
        out["boxes"].append(meta["boxes"].double().numpy())
        out["maxvals"].append(maxvals.numpy())
        out["paths"].extend(meta["path"])

    res = {k: np.concatenate(v) for k, v in out.items() if k != "paths"}
    res["paths"] = out["paths"]
    res["loss"] = loss_sum / max(n, 1)
    return res


# class of each of the 4 objects, in MTDDH_Dataset order (2 pelvis, then 2 femur)
OBJ_CLS = np.array([0, 0, 1, 1])


def compute_pose_map(res):
    """Ultralytics-style Pose mAP: 4 detections per image, score = mean heatmap peak."""
    N = len(res["pred"])
    pred = res["pred"].reshape(N, 4, 2, 2)
    gt = res["gt"].reshape(N, 4, 2, 2)
    vis = res["vis"].reshape(N, 4, 2)
    score = res["maxvals"].reshape(N, 4, 2).mean(-1)
    images = (
        {
            "pred_kpts": pred[i], "pred_scores": score[i], "pred_cls": OBJ_CLS,
            "gt_kpts": gt[i], "gt_vis": vis[i], "gt_boxes": res["boxes"][i], "gt_cls": OBJ_CLS,
        }
        for i in range(N)
    )  # fmt: skip
    return pose_map(images)


def compute_metrics(res):
    """NME / PCK@0.05 over all objects, plus per-keypoint NME for error analysis."""
    N = len(res["pred"])
    # one object = 2 keypoints -> (N*4, 2, 2), matching the YOLO evaluation layout
    P = res["pred"].reshape(N * 4, 2, 2)
    G = res["gt"].reshape(N * 4, 2, 2)
    M = res["vis"].reshape(N * 4, 2) > 0
    B = res["boxes"].reshape(N * 4, 4)

    # per-keypoint normalized error (N, 8)
    L = res["boxes"][:, :, 2:].max(-1)  # (N, 4) long side of each object box
    L = np.repeat(L, 2, axis=1)  # (N, 8)
    err = np.linalg.norm(res["pred"] - res["gt"], axis=-1) / L

    pm = compute_pose_map(res)
    return {
        "loss": res["loss"],
        "map50_95": pm["map50_95"],
        "map50": pm["map50"],
        "nme": float(nme(P, G, M, B)),
        "pck05": float(pck05(P, G, M, B)),
        "nme_per_kpt": dict(zip(KPT_NAMES, err.mean(0).tolist())),
        "err": err,
    }


def load_model(weights, device):
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    cfg = ckpt.get("args", {})
    model = build_model(cfg)  # model type and stride come from the checkpoint
    model.load_state_dict(ckpt["model"])
    return model.to(device), cfg


def save_csv(path, res, err):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            ["image", "kpt", "pred_x", "pred_y", "gt_x", "gt_y", "nme", "maxval"]
        )
        for i, img in enumerate(res["paths"]):
            for j, name in enumerate(KPT_NAMES):
                px, py = res["pred"][i, j]
                gx, gy = res["gt"][i, j]
                wr.writerow(
                    [Path(img).name, name, f"{px:.2f}", f"{py:.2f}", f"{gx:.2f}",
                     f"{gy:.2f}", f"{err[i, j]:.5f}", f"{res['maxvals'][i, j]:.4f}"]
                )  # fmt: skip


def print_metrics(m, title=""):
    print(f"===== {title} =====")
    print(f"Pose mAP50-95: {m['map50_95']:.4f}  (mAP50 {m['map50']:.4f})")
    print(f"NME       : {m['nme']:.4f}")
    print(f"PCK@0.05  : {m['pck05']:.4f}")
    print(f"loss      : {m['loss']:.4e}")
    print("NME per keypoint:")
    for k, v in m["nme_per_kpt"].items():
        print(f"  {k:<14} {v:.4f}")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a keypoint model on MTDDH")
    p.add_argument("--weights", required=True, help="checkpoint saved by train.py")
    p.add_argument(
        "--data-dir", default="data", help="folder with {train,val,test}/images"
    )
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--save-csv", default=None, help="write per-keypoint predictions")
    p.add_argument(
        "--decode",
        default=None,
        choices=["argmax", "soft"],
        help="heatmap decoder (default: soft for kl-trained models, else argmax)",
    )
    p.add_argument(
        "--refiner", default=None, help="stage-2 patch refiner checkpoint (optional)"
    )
    p.add_argument("--refine-iters", type=int, default=1, help="refinement passes")
    p.add_argument(
        "--refine-mix",
        type=float,
        default=None,
        help="pred = (1 - mix) * stage 1 + mix * refined (default: the refiner's, 0.5)",
    )
    p.add_argument(
        "--refine-flip",
        action="store_true",
        help="also refine the mirrored patches and average (2x refiner cost)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    device = pick_device(args.device)
    model, cfg = load_model(args.weights, device)

    size = tuple(cfg.get("size", (1024, 768)))
    loss_kind = cfg.get("loss", "mse")
    decoder = args.decode or ("soft" if loss_kind == "kl" else "argmax")
    codec = Codec(
        input_size=size,
        stride=cfg.get("stride", 4),
        sigma=cfg.get("sigma", 2.0),
        decoder=decoder,
    )
    criterion = KeypointLoss(
        loss_kind, cfg.get("coord_weight", 0.1), cfg.get("stride", 4)
    )
    print(
        f"model {cfg.get('model', 'restransfpn')}  loss {loss_kind}  decoder {decoder}"
    )
    # same brightness normalization as in training (old checkpoints: none)
    ds = MTDDH_Dataset(
        Path(args.data_dir) / args.split / "images",
        size=size,
        intensity=cfg.get("intensity", "none"),
    )
    loader = DataLoader(
        ds, batch_size=args.batch, shuffle=False, num_workers=args.workers
    )

    res = predict(model, loader, codec, device, criterion=criterion)
    m = compute_metrics(res)

    if args.refiner:
        ref_ckpt = torch.load(args.refiner, map_location="cpu", weights_only=False)
        ref_cfg = ref_ckpt["args"]
        assert ref_cfg["intensity"] == cfg.get("intensity", "none"), (
            "refiner and stage 1 were trained with different --intensity"
        )
        refiner = build_refiner(ref_cfg).to(device)
        refiner.load_state_dict(ref_ckpt["model"])
        print(
            f"stage 1 only: NME {m['nme']:.4f}  PCK@0.05 {m['pck05']:.4f}  "
            f"mAP50-95 {m['map50_95']:.4f}"
        )
        print(
            f"refiner {args.refiner}  iters {args.refine_iters}  "
            f"mix {ref_cfg.get('mix', 0.5) if args.refine_mix is None else args.refine_mix}  "
            f"flip {'on' if args.refine_flip else 'off'}"
        )
        res = refine_predictions(
            res, refiner, Path(args.data_dir) / args.split / "images", device,
            ref_cfg, iters=args.refine_iters, flip=args.refine_flip, mix=args.refine_mix,
            workers=args.workers, amp_ctx=lambda: autocast(device, True, torch.bfloat16),
        )  # fmt: skip
        only = compute_metrics({**res, "pred": res["pred_refined"]})
        print(
            f"refined only: NME {only['nme']:.4f}  PCK@0.05 {only['pck05']:.4f}  "
            f"mAP50-95 {only['map50_95']:.4f}"
        )
        m = compute_metrics(res)
    print_metrics(m, f"{args.split} ({len(ds)} images, {len(ds) * 8} keypoints)")

    if args.save_csv:
        save_csv(args.save_csv, res, m["err"])
        print(f"saved predictions to {args.save_csv}")


if __name__ == "__main__":
    main()

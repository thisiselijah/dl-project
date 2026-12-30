"""Train the stage-2 PatchRefiner (coarse-to-fine, see dl_project/refine.py).

Training patches are cut around GT + random jitter, so stage 1 is only needed for
validation: the val split is predicted once by the stage-1 checkpoint, then every epoch
the refiner re-predicts each keypoint in a patch around that prediction, and the
refined (mixed with stage 1, --mix) val NME / PCK@0.05 is compared with stage 1
alone. best.pt = highest val PCK.

Single GPU (the refiner is small; patch loading is the bottleneck, not the GPU).

Usage (from the repo root):
    # quick smoke test
    python scripts/train_refine.py --stage1 runs/fused/<stage1>/best.pt --epochs 1 --limit 16 --name smoke_ref

    # full run
    python scripts/train_refine.py --stage1 runs/fused/<stage1>/best.pt --name refine_<stage1>

    # SAR head instead of the heatmap head (evaluate.py picks it up from the checkpoint)
    python scripts/train_refine.py --stage1 ... --head sar --name refine_sar_<stage1>

    # PyramidRefiner: several scales, attention between the keypoints, iterations
    python scripts/train_refine.py --stage1 ... --refiner pyramid --name pyr_<stage1>
    #   ablations: --levels 1, --no-point-attn, --iters 1

    # evaluate stage 1 + refiner on test
    python scripts/evaluate.py --weights runs/fused/<stage1>/best.pt --refiner runs/fused/refine_<stage1>/best.pt
"""

import argparse
import csv
import math
import sys
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import autocast, compute_metrics, load_model, pick_device, predict
from train import make_grad_scaler

from dl_project.codec import Codec
from dl_project.data import INTENSITY_MODES, MTDDH_Dataset
from dl_project.losses import KeypointLoss
from dl_project.pyramid import PyramidDataset, pyramid_step
from dl_project.refine import (
    RefineDataset,
    build_refiner,
    patch_loss_and_coords,
    refine_predictions,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train the stage-2 patch refiner")
    p.add_argument("--stage1", required=True, help="stage-1 best.pt (for validation)")
    p.add_argument("--data-dir", default="data")
    p.add_argument(
        "--limit", type=int, default=None, help="use only N train/val images"
    )
    # patches
    p.add_argument("--window", type=float, default=56.0, help="patch side, input px")
    p.add_argument("--patch", type=int, default=128, help="patch side, patch px")
    p.add_argument(
        "--jitter", type=float, default=5.0, help="sd of the training centre offset, input px"
    )  # fmt: skip
    p.add_argument("--max-offset", type=float, default=18.0, help="clip, input px")
    p.add_argument(
        "--intensity",
        default=None,
        choices=INTENSITY_MODES,
        help="brightness normalization (default: the stage-1 checkpoint's)",
    )
    # augmentation (train patches only)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aug-rotate", type=float, default=15.0, help="max degrees")
    p.add_argument("--aug-zoom", type=float, default=0.15, help="zoom in 1 +/- this")
    p.add_argument(
        "--aug-flip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mirror patches, swapping the left/right keypoint channel",
    )
    # model
    p.add_argument(
        "--refiner",
        default="patch",
        choices=["patch", "pyramid"],
        help="patch: PatchRefiner; pyramid: PyramidRefiner (heatmap head only)",
    )
    p.add_argument("--levels", type=int, default=3, help="pyramid only: 1 to 3 scales")
    p.add_argument(
        "--point-attn", action=argparse.BooleanOptionalAction, default=True,
        help="pyramid only: attention between the 8 keypoints",
    )  # fmt: skip
    p.add_argument("--iters", type=int, default=3, help="pyramid only: refinement steps")
    # head and loss
    p.add_argument(
        "--head",
        default="heatmap",
        choices=["heatmap", "sar"],
        help="heatmap: KL + soft-argmax; sar: per-cell confidence + offset (CVPR 2024)",
    )
    p.add_argument(
        "--sar-scale", type=float, default=16.0,
        help="sar only: distance decay per patch side (larger = stricter)",
    )  # fmt: skip
    p.add_argument(
        "--sar-aux", type=float, default=1.0, help="sar only: auxiliary heatmap loss weight"
    )
    p.add_argument(
        "--init",
        default=None,
        help="start from another refiner's best.pt, all weights but the output layer",
    )
    p.add_argument("--sigma", type=float, default=2.0, help="target sigma, heatmap px")
    p.add_argument("--coord-weight", type=float, default=0.1)
    p.add_argument(
        "--mix",
        type=float,
        default=0.5,
        help="val / eval pred = (1 - mix) * stage 1 + mix * refined (1 = refined only)",
    )
    # optimization
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument(
        "--batch", type=int, default=16, help="images per batch (x8 patches)"
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr-mult", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    # misc
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gpus", type=int, default=1, help="ignored: always one device")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project", default="runs/fused")
    p.add_argument("--name", default="refine")
    args = p.parse_args()
    if args.refiner == "pyramid" and (args.head != "heatmap" or args.init):
        p.error("--refiner pyramid does not support --head sar or --init")
    return args


def build_optimizer(model, args):
    """AdamW; the ImageNet ResNet layers get lr * backbone_lr_mult; no decay on 1-d params."""
    mult = args.backbone_lr_mult if args.pretrained else 1.0
    groups = {}
    for name, p in model.named_parameters():
        is_bb = name.split(".")[0] in ("stem", "layer1", "layer2", "layer3")
        groups.setdefault((is_bb, p.ndim == 1), []).append(p)
    param_groups = [
        {"params": ps, "lr": args.lr * (mult if bb else 1.0),
         "weight_decay": 0.0 if nd else args.weight_decay}
        for (bb, nd), ps in groups.items()
    ]  # fmt: skip
    return torch.optim.AdamW(param_groups)


def build_scheduler(optimizer, args, iters):
    """Linear warmup, then cosine to 1% (per iteration), as in train.py."""
    total, warm = args.epochs * iters, args.warmup_epochs * iters

    def f(it):
        if it < warm:
            return (it + 1) / warm
        t = (it - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    use_amp = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.float16
    if args.amp == "bf16" or (
        args.amp == "auto" and use_amp and torch.cuda.is_bf16_supported()
    ):
        amp_dtype = torch.bfloat16

    def amp_ctx():
        return autocast(device, use_amp, amp_dtype)

    save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # ---- stage 1 on val, once ------------------------------------------------
    stage1, cfg1 = load_model(args.stage1, device)
    args.size = list(cfg1.get("size", (1024, 768)))
    args.intensity = args.intensity or cfg1.get("intensity", "none")
    loss1 = cfg1.get("loss", "mse")
    codec = Codec(
        tuple(args.size), cfg1.get("stride", 4), cfg1.get("sigma", 2.0),
        "soft" if loss1 == "kl" else "argmax",
    )  # fmt: skip
    val_ds = MTDDH_Dataset(
        data_dir / "val" / "images", size=tuple(args.size), intensity=args.intensity
    )
    if args.limit:
        val_ds = Subset(val_ds, range(min(args.limit, len(val_ds))))
    res1 = predict(
        stage1, DataLoader(val_ds, batch_size=8, num_workers=args.workers), codec,
        device, amp=use_amp, amp_dtype=amp_dtype,
        criterion=KeypointLoss(loss1, cfg1.get("coord_weight", 0.1), cfg1.get("stride", 4)),
    )  # fmt: skip
    m1 = compute_metrics(res1)
    del stage1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- refiner ---------------------------------------------------------------
    pyramid = args.refiner == "pyramid"
    dataset = partial(PyramidDataset, levels=args.levels) if pyramid else RefineDataset
    train_ds = dataset(
        data_dir / "train" / "images", tuple(args.size), args.intensity, args.window,
        args.patch, jitter=args.jitter, max_offset=args.max_offset,
        augment=args.augment, rotate=args.aug_rotate, zoom=args.aug_zoom,
        flip=args.aug_flip, limit=args.limit,
    )  # fmt: skip
    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        drop_last=len(train_ds) > args.batch, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )  # fmt: skip
    model = build_refiner(vars(args), pretrained=args.pretrained and not args.init)
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=False)["model"]
        state = {k: v for k, v in state.items() if not k.startswith("head.out.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert set(missing) == {"head.out.weight", "head.out.bias"} and not unexpected, (
            missing, unexpected,
        )  # fmt: skip
        print(f"init from {args.init} (new output layer)")
    model = model.to(device)
    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args, len(train_loader))
    scaler = make_grad_scaler(use_amp and amp_dtype == torch.float16)

    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"train {len(train_ds)} images ({len(train_ds) * 8} patches/epoch)  "
        f"val {len(val_ds)}  device {device}  amp {str(amp_dtype)[6:] if use_amp else 'off'}"
    )
    print(
        f"refiner {args.refiner} {n_par:.1f} M params  head {args.head}  patch {args.patch} px = {args.window:g} input px "
        f"({args.patch / args.window:.2f}x)  jitter {args.jitter:g}  mix {args.mix:g}  "
        f"intensity {args.intensity}"
    )
    print(
        f"stage 1 ({args.stage1}) val: NME {m1['nme']:.4f}  PCK {m1['pck05']:.4f}  "
        f"mAP {m1['map50_95']:.4f}"
    )

    log_path = save_dir / "results.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "lr", "train_loss", "skipped", "val_loss", "val_nme",
             "val_pck05", "time_s", "val_map50_95", "val_nme_refined",
             "val_pck05_refined"]
        )  # fmt: skip

    best = (-1.0, float("inf"))  # (val PCK, -) higher PCK, then lower NME
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for batch in tqdm(
            train_loader,
            desc=f"train {epoch + 1}/{args.epochs}",
            leave=False,
            ncols=100,
        ):
            optimizer.zero_grad(set_to_none=True)
            if pyramid:
                loss, _ = pyramid_step(
                    model, batch, device, args.patch, args.window, args.iters, args.sigma,
                    args.coord_weight, amp_ctx=amp_ctx,
                    backward=lambda x: scaler.scale(x).backward(),
                )  # fmt: skip
            else:
                with amp_ctx():
                    loss, _ = patch_loss_and_coords(
                        model, batch, device, args.sigma, args.coord_weight
                    )
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tot += loss.item()
            n += 1

        res = refine_predictions(
            res1, model, data_dir / "val" / "images", device, vars(args),
            amp_ctx=amp_ctx, workers=args.workers,
        )  # fmt: skip
        m = compute_metrics(res)
        only = compute_metrics({**res, "pred": res["pred_refined"]})
        dt = time.time() - t0
        lr = max(g["lr"] for g in optimizer.param_groups)
        is_best = (m["pck05"], -m["nme"]) > (best[0], -best[1])
        if is_best:
            best = (m["pck05"], m["nme"])
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_nme": m["nme"],
                 "val_pck05": m["pck05"], "args": vars(args)},
                save_dir / "best.pt",
            )  # fmt: skip
        tqdm.write(
            f"epoch {epoch + 1:3d}/{args.epochs}  lr {lr:.2e}  train {tot / max(n, 1):.3e}  "
            f"val {m['loss']:.3e}  NME {m['nme']:.4f}  PCK {m['pck05']:.4f}  "
            f"(refined only {only['nme']:.4f} / {only['pck05']:.4f}, "
            f"stage 1 {m1['nme']:.4f} / {m1['pck05']:.4f})  {dt:.0f}s"
            f"{'  *best*' if is_best else ''}"
        )
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch + 1, f"{lr:.3e}", f"{tot / max(n, 1):.4e}", 0, f"{m['loss']:.4e}",
                 f"{m['nme']:.5f}", f"{m['pck05']:.5f}", f"{dt:.1f}", f"{m['map50_95']:.5f}",
                 f"{only['nme']:.5f}", f"{only['pck05']:.5f}"]
            )  # fmt: skip

    print(
        f"done. best val PCK {best[0]:.4f} NME {best[1]:.4f} "
        f"(stage 1 {m1['pck05']:.4f} / {m1['nme']:.4f})  weights: {save_dir / 'best.pt'}"
    )


if __name__ == "__main__":
    main()

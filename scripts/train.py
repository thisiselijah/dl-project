"""Train a heatmap keypoint model on MTDDH (default: ResTransUNet,
ResNet50 -> Tiny Transformer -> U-Net decoder -> HeatmapHead; --model restransfpn for the
FPN variant, --model unet for a plain U-Net from scratch).

Multi-GPU (DDP) is the default: `--gpus 2` spawns one process per GPU. With fewer
GPUs available it falls back to what exists (1 GPU / MPS / CPU, single process).
`--batch` is the global batch size, split evenly across GPUs.

Usage (from the repo root):
    # quick smoke test
    python scripts/train.py --epochs 1 --limit 16 --name smoke

    # full run on 2 GPUs (default)
    python scripts/train.py --name fused_1024

    # single GPU
    python scripts/train.py --gpus 1 --name fused_1024

    # launching with torchrun also works (then --gpus is ignored)
    torchrun --nproc_per_node 2 scripts/train.py --name fused_1024

    # resume after a disconnect
    python scripts/train.py --resume runs/fused/fused_1024/last.pt

Each epoch: train with weighted heatmap MSE (or --loss kl: softmax KL + soft-argmax
coordinate L1, decoded with soft-argmax), then (on rank 0) decode on the val
split and compute NME / PCK@0.05. best.pt is the epoch with the lowest val NME.
"""

import argparse
import csv
import math
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import autocast, compute_metrics, pick_device, predict

from dl_project.augment import TrainAugment
from dl_project.codec import Codec
from dl_project.data import INTENSITY_MODES, MTDDH_Dataset
from dl_project.losses import KeypointLoss
from dl_project.models import BACKBONES, MODELS, build_model


def parse_args():
    p = argparse.ArgumentParser(description="Train a keypoint model on MTDDH")
    # data
    p.add_argument(
        "--data-dir", default="data", help="folder with {train,val,test}/images"
    )
    p.add_argument("--size", type=int, nargs=2, default=[1024, 768], help="input W H")
    p.add_argument(
        "--limit", type=int, default=None, help="use only N train/val images"
    )
    # augmentation (training split only; no horizontal flip)
    p.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="random rotation/scale/translation + gamma/gain on the train split",
    )
    p.add_argument("--aug-rotate", type=float, default=10.0, help="max degrees")
    p.add_argument("--aug-scale", type=float, default=0.15, help="zoom in 1 +/- this")
    p.add_argument(
        "--aug-translate", type=float, default=0.05, help="max shift, fraction of size"
    )
    p.add_argument("--aug-gamma", type=float, default=0.2, help="gamma in 1 +/- this")
    p.add_argument("--aug-gain", type=float, default=0.2, help="gain in 1 +/- this")
    p.add_argument(
        "--intensity",
        default="none",
        choices=INTENSITY_MODES,
        help="per-image brightness normalization (all splits): zscore = match mean/std",
    )
    # codec
    p.add_argument(
        "--stride",
        type=int,
        default=4,
        help="heatmap stride = model output stride (restransunet: 1, 2 or 4)",
    )
    p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument(
        "--loss",
        default="mse",
        choices=["mse", "kl"],
        help="mse: heatmap MSE + argmax; kl: softmax KL + soft-argmax coordinate L1",
    )
    p.add_argument(
        "--coord-weight",
        type=float,
        default=0.1,
        help="kl only: weight of the L1 coordinate loss (heatmap pixels)",
    )
    # model
    p.add_argument("--model", default="restransunet", choices=MODELS)
    p.add_argument(
        "--backbone",
        default="resnet50",
        choices=BACKBONES,
        help="encoder of restransunet / restransfpn (ImageNet weights with --pretrained)",
    )
    p.add_argument(
        "--drop-path",
        type=float,
        default=0.1,
        help="ConvNeXt stochastic depth rate (max, grows linearly over the blocks)",
    )
    p.add_argument(
        "--pos-enc",
        default="sine",
        choices=["sine", "rope"],
        help="Transformer positions: added sine encoding, or 2D RoPE in attention",
    )
    p.add_argument("--tf-dim", type=int, default=256)
    p.add_argument("--tf-depth", type=int, default=3)
    p.add_argument("--tf-heads", type=int, default=8)
    p.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="init ResNet50 with ImageNet weights (--no-pretrained: random init)",
    )
    # optimization
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=8, help="global batch size")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument(
        "--backbone-lr-mult",
        type=float,
        default=None,
        help="lr x this for ResNet50 (default: 0.1 if pretrained, else 1.0)",
    )
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument(
        "--amp",
        default="auto",
        choices=["auto", "fp16", "bf16", "off"],
        help="mixed precision on CUDA; auto = bf16 if the GPU supports it, else fp16",
    )
    p.add_argument(
        "--clip-grad", type=float, default=1.0, help="max grad norm (0 = no clipping)"
    )
    p.add_argument(
        "--max-bad-steps",
        type=int,
        default=50,
        help="stop after this many consecutive steps with NaN/inf loss or gradients",
    )
    p.add_argument("--no-syncbn", action="store_true", help="keep per-GPU BatchNorm")
    p.add_argument("--seed", type=int, default=0)
    # runtime
    p.add_argument("--gpus", type=int, default=2, help="number of GPUs (DDP)")
    p.add_argument("--workers", type=int, default=4, help="dataloader workers per GPU")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--project", default="runs/fused", help="output root")
    p.add_argument("--name", default="exp", help="run name under --project")
    p.add_argument("--resume", default=None, help="path to last.pt")
    return p.parse_args()


# ----------------------
# helpers
# ----------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_grad_scaler(enabled):
    # torch.amp.GradScaler is newer; torch.cuda.amp.GradScaler covers older releases
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def build_optimizer(model, args):
    """AdamW with a smaller lr for the pretrained backbone; no weight decay on norms/biases."""
    mult = args.backbone_lr_mult
    if mult is None:
        mult = 0.1 if args.pretrained else 1.0
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_backbone = name.startswith("backbone.")
        no_decay = p.ndim == 1  # biases and norm weights
        groups.setdefault((is_backbone, no_decay), []).append(p)

    param_groups = [
        {
            "params": params,
            "lr": args.lr * (mult if is_backbone else 1.0),
            "weight_decay": 0.0 if no_decay else args.weight_decay,
        }
        for (is_backbone, no_decay), params in groups.items()
    ]
    return torch.optim.AdamW(param_groups)


def build_scheduler(optimizer, args, iters_per_epoch):
    """Linear warmup, then cosine decay to 1% of the base lr (stepped every iteration)."""
    total = args.epochs * iters_per_epoch
    warmup = args.warmup_epochs * iters_per_epoch

    def lr_lambda(it):
        if it < warmup:
            return (it + 1) / warmup
        t = (it - warmup) / max(1, total - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ActivationMonitor:
    """Keeps the max |output| of each top-level module, to locate where NaN/inf start."""

    def __init__(
        self, model, names=("backbone", "transformer", "fpn", "decoder", "head")
    ):
        self.stats = {}
        for name in names:
            module = getattr(model, name, None)
            if isinstance(module, torch.nn.ModuleList):
                module = module[-1]  # output of the last decoder stage
            if module is not None:
                module.register_forward_hook(self._hook(name))

    def _hook(self, name):
        def fn(module, inputs, output):
            outs = output if isinstance(output, (list, tuple)) else [output]
            self.stats[name] = torch.stack(
                [o.detach().abs().amax().float() for o in outs]
            ).max()

        return fn

    def report(self):
        return "  ".join(f"{k} {v.item():.3g}" for k, v in self.stats.items())


def nonfinite_params(model):
    return [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]


def train_one_epoch(
    model, raw_model, loader, codec, criterion, optimizer, scheduler, scaler, device,
    amp, args, monitor, pbar_desc, is_main, ddp,
):  # fmt: skip
    """Returns (mean loss over finite steps, number of skipped steps)."""
    use_amp, amp_dtype = amp
    model.train()
    params = [p for p in raw_model.parameters() if p.requires_grad]
    max_norm = args.clip_grad if args.clip_grad > 0 else float("inf")
    loss_sum, n, skipped, consecutive = 0.0, 0, 0, 0
    pbar = tqdm(loader, desc=pbar_desc, disable=not is_main, leave=False, ncols=110)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        targets = [codec.encode(k, v) for k, v in zip(batch["kpts"], batch["vis"])]
        tgt = torch.stack([t for t, _ in targets]).to(device, non_blocking=True)
        w = torch.stack([w for _, w in targets]).to(device, non_blocking=True)

        with autocast(device, use_amp, amp_dtype):
            out = model(images)
        loss = criterion(out, tgt, w, batch["kpts"])  # fp32

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # no-op when the scaler is disabled
        gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm)
        # grads are all-reduced by DDP, so every rank takes the same decision
        ok = bool(torch.isfinite(gnorm))
        if scaler.is_enabled():
            scaler.step(optimizer)  # skips the update itself on inf/NaN grads
            scaler.update()
        elif ok:
            optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        lr = max(g["lr"] for g in optimizer.param_groups)
        if ok and math.isfinite(loss_val):
            consecutive = 0
            loss_sum += loss_val * len(images)
            n += len(images)
        else:
            skipped += 1
            consecutive += 1
            # an occasional fp16 overflow is normal (the scaler lowers its scale);
            # report NaN losses and runs of bad steps
            if is_main and (not math.isfinite(loss_val) or consecutive in (5, 20)):
                bad = nonfinite_params(raw_model)
                tqdm.write(
                    f"[bad step] loss {loss_val:.4g}  grad_norm {gnorm.item():.4g}  "
                    f"scale {scaler.get_scale() if scaler.is_enabled() else '-'}  "
                    f"lr {lr:.2e}  consecutive {consecutive}\n"
                    f"           max|act|: {monitor.report()}\n"
                    f"           non-finite params: {len(bad)} {bad[:3]}"
                )
            if consecutive >= args.max_bad_steps:
                raise FloatingPointError(
                    f"{consecutive} consecutive steps with NaN/inf loss or gradients. "
                    "Try a lower --lr, --amp bf16 (if supported) or --amp off, "
                    "and resume from best.pt/last.pt."
                )
        pbar.set_postfix(
            loss=f"{loss_val:.6f}",
            lr=f"{lr:.2e}",
            gn=f"{gnorm.item():.2g}",
            skip=skipped,
        )

    totals = torch.tensor([loss_sum, n], dtype=torch.float64)
    if ddp:
        # average over all GPUs (NCCL needs the tensor on the GPU)
        comm_device = device if device.type == "cuda" else torch.device("cpu")
        totals = totals.to(comm_device)
        dist.all_reduce(totals)
    mean = (totals[0] / totals[1]).item() if totals[1] > 0 else float("nan")
    return mean, skipped


# ----------------------
# worker (one per GPU)
# ----------------------
def worker(rank, world_size, args, port):
    ddp = world_size > 1
    if ddp:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(port))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend, rank=rank, world_size=world_size)

    if torch.cuda.is_available() and args.device in (None, "cuda"):
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = pick_device(args.device)
    is_main = rank == 0
    use_amp = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.float16
    if use_amp and (
        args.amp == "bf16" or (args.amp == "auto" and torch.cuda.is_bf16_supported())
    ):
        amp_dtype = torch.bfloat16
    amp = (use_amp, amp_dtype)
    set_seed(args.seed + rank)

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)

    save_dir = Path(args.project) / args.name
    if is_main:
        save_dir.mkdir(parents=True, exist_ok=True)
        amp_name = str(amp_dtype).split(".")[-1] if use_amp else "off"
        gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else ""
        print(f"device: {device} {gpu}  world_size: {world_size}  amp: {amp_name}")
        print(f"save_dir: {save_dir}")

    # data
    assert args.batch % world_size == 0, "--batch must be divisible by the GPU count"
    per_gpu_batch = args.batch // world_size
    size = tuple(args.size)
    data_dir = Path(args.data_dir)
    augment = (
        TrainAugment(
            rotate=args.aug_rotate,
            scale=args.aug_scale,
            translate=args.aug_translate,
            gamma=args.aug_gamma,
            gain=args.aug_gain,
        )
        if args.augment
        else None
    )
    train_ds = MTDDH_Dataset(
        data_dir / "train" / "images",
        size=size,
        transform=augment,
        intensity=args.intensity,
    )
    val_ds = MTDDH_Dataset(
        data_dir / "val" / "images", size=size, intensity=args.intensity
    )
    if args.limit:
        train_ds = Subset(train_ds, range(min(args.limit, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.limit, len(val_ds))))

    loader_kw = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_sampler = (
        DistributedSampler(train_ds, world_size, rank, shuffle=True, seed=args.seed)
        if ddp
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=per_gpu_batch,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        drop_last=True,
        **loader_kw,
    )
    # validation runs on rank 0 only, over the whole val split
    val_loader = (
        DataLoader(val_ds, batch_size=per_gpu_batch, shuffle=False, **loader_kw)
        if is_main
        else None
    )
    if is_main:
        print(
            f"train {len(train_ds)}  val {len(val_ds)}  "
            f"batch {args.batch} ({per_gpu_batch}/GPU)  iters/epoch {len(train_loader)}  "
            f"augment {'on' if args.augment else 'off'}  intensity {args.intensity}"
        )

    decoder = "soft" if args.loss == "kl" else "argmax"
    codec = Codec(
        input_size=size, stride=args.stride, sigma=args.sigma, decoder=decoder
    )
    criterion = KeypointLoss(args.loss, args.coord_weight, args.stride)
    if is_main:
        extra = f" (coord weight {args.coord_weight})" if args.loss == "kl" else ""
        print(
            f"model {args.model} ({args.backbone}, {args.pos_enc})  loss {args.loss}{extra}  decoder {decoder}  stride {args.stride}"
        )

    # model
    model = build_model(vars(args), pretrained=args.pretrained and ckpt is None)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    model = model.to(device)
    if ddp and device.type == "cuda" and not args.no_syncbn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[rank] if device.type == "cuda" else None)

    optimizer = build_optimizer(raw_model, args)
    scheduler = build_scheduler(optimizer, args, len(train_loader))
    # loss scaling is only needed for fp16 (bf16 has the fp32 exponent range)
    scaler = make_grad_scaler(use_amp and amp_dtype == torch.float16)
    monitor = ActivationMonitor(raw_model)

    start_epoch, best_nme = 0, float("inf")
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_nme = ckpt["epoch"] + 1, ckpt["best_nme"]
        if is_main:
            print(
                f"resumed from epoch {ckpt['epoch'] + 1}  best val NME {best_nme:.4f}"
            )

    log_path = save_dir / "results.csv"
    log_cols = ["epoch", "lr", "train_loss", "skipped", "val_loss", "val_nme", "val_pck05",
                "time_s", "val_map50_95"]  # fmt: skip
    if is_main and ckpt is None:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(log_cols)
    elif is_main and log_path.exists():
        # a run started before val_map50_95 existed keeps its original columns
        with open(log_path) as f:
            log_cols = next(csv.reader(f), log_cols)

    epoch_bar = tqdm(
        range(start_epoch, args.epochs),
        desc="epochs",
        disable=not is_main,
        initial=start_epoch,
        total=args.epochs,
        ncols=100,
    )
    for epoch in epoch_bar:
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_loss, skipped = train_one_epoch(
            model, raw_model, train_loader, codec, criterion, optimizer, scheduler,
            scaler, device, amp, args, monitor, f"train {epoch + 1}/{args.epochs}",
            is_main, ddp,
        )  # fmt: skip

        if is_main:
            res = predict(
                raw_model,
                val_loader,
                codec,
                device,
                amp=use_amp,
                progress=True,
                amp_dtype=amp_dtype,
                criterion=criterion,
            )
            m = compute_metrics(res)
            dt = time.time() - t0
            lr = max(g["lr"] for g in optimizer.param_groups)
            is_best = m["nme"] < best_nme
            best_nme = min(best_nme, m["nme"])

            tqdm.write(
                f"epoch {epoch + 1:3d}/{args.epochs}  lr {lr:.2e}  "
                f"train {train_loss:.3e}  skip {skipped}  val {m['loss']:.3e}  "
                f"NME {m['nme']:.4f}  PCK {m['pck05']:.4f}  mAP {m['map50_95']:.4f}  {dt:.0f}s"
                f"{'  *best*' if is_best else ''}"
            )
            epoch_bar.set_postfix(best_nme=f"{best_nme:.4f}")
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow(
                    [epoch + 1, f"{lr:.3e}", f"{train_loss:.4e}", skipped, f"{m['loss']:.4e}",
                     f"{m['nme']:.5f}", f"{m['pck05']:.5f}", f"{dt:.1f}",
                     f"{m['map50_95']:.5f}"][: len(log_cols)]
                )  # fmt: skip

            state = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_nme": best_nme,
                "args": vars(args),
            }
            torch.save(state, save_dir / "last.pt")
            if is_best:
                # best.pt keeps only what evaluate.py / the demo needs
                torch.save(
                    {"model": state["model"], "epoch": epoch, "val_nme": m["nme"],
                     "args": vars(args)},
                    save_dir / "best.pt",
                )  # fmt: skip

        if ddp:
            dist.barrier()  # other ranks wait while rank 0 validates and saves

    if is_main:
        print(f"done. best val NME {best_nme:.4f}  weights: {save_dir / 'best.pt'}")
    if ddp:
        dist.destroy_process_group()


def main():
    args = parse_args()
    if args.resume:
        # restore the run's settings; keep runtime options from the command line
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)["args"]
        saved.setdefault("pretrained", not saved.get("no_pretrained", False))
        saved.setdefault("model", "restransfpn")  # runs saved before --model existed
        saved.setdefault("pos_enc", "sine")
        saved.setdefault("backbone", "resnet50")
        saved.setdefault("intensity", "none")
        saved.setdefault("drop_path", 0.1)
        saved.setdefault("amp", "off" if saved.get("no_amp") else "auto")
        saved.setdefault("clip_grad", 1.0)
        saved.setdefault("max_bad_steps", 50)
        # runs saved before augmentation existed keep training without it
        for k, v in {
            "loss": "mse",
            "coord_weight": 0.1,
            "augment": False,
            "aug_rotate": 10.0,
            "aug_scale": 0.15,
            "aug_translate": 0.05,
            "aug_gamma": 0.2,
            "aug_gain": 0.2,
        }.items():
            saved.setdefault(k, v)  # fmt: skip
        runtime = {k: getattr(args, k) for k in ("gpus", "workers", "device", "resume")}
        args = argparse.Namespace(**{**saved, **runtime})

    # launched by torchrun: one process per GPU already exists
    if "LOCAL_RANK" in os.environ:
        worker(int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"]), args, 0)
        return

    if args.device == "cpu":
        world_size = args.gpus  # CPU + gloo, only for debugging DDP
    elif torch.cuda.is_available():
        world_size = min(args.gpus, torch.cuda.device_count())
        if world_size < args.gpus:
            print(f"warning: asked for {args.gpus} GPUs, found {world_size}")
    else:
        world_size = 1

    if world_size > 1:
        mp.spawn(worker, args=(world_size, args, free_port()), nprocs=world_size)
    else:
        worker(0, 1, args, 0)


if __name__ == "__main__":
    main()

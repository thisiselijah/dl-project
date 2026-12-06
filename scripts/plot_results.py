"""Plot ResTransFPN training curves from results.csv, in the style of Ultralytics' results.png.

Usage (from the repo root):
    uv run python scripts/plot_results.py runs/fused/<name>/results.csv
    uv run python scripts/plot_results.py <results.csv> --out curves.png

Panels: train loss, val loss, train vs val loss (log scale, shows the overfitting gap),
val NME, val PCK@0.05, learning rate and, when logged, val Pose mAP50-95. The dashed line marks the epoch saved as best.pt
(lowest val NME, the same rule as train.py).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

PANELS = [
    ("train_loss", "train/heatmap_loss"),
    ("val_loss", "val/heatmap_loss"),
    (None, "train vs val loss (log)"),
    ("val_nme", "metrics/NME (val) ↓"),
    ("val_pck05", "metrics/PCK@0.05 (val) ↑"),
    ("lr", "lr"),
    ("val_map50_95", "metrics/Pose mAP50-95 (val) ↑"),  # only in newer results.csv
]


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def plot(res, out):
    ep = res["epoch"]
    best = int(np.argmin(res["val_nme"]))
    panels = [(k, t) for k, t in PANELS if k is None or k in res]
    ncols = (len(panels) + 1) // 2
    fig, axes = plt.subplots(2, ncols, figsize=(5 * ncols, 8), tight_layout=True)
    for ax in axes.ravel()[len(panels) :]:
        ax.axis("off")

    for ax, (key, title) in zip(axes.ravel(), panels):
        if key is None:
            for k, c in (("train_loss", "C0"), ("val_loss", "C3")):
                ax.plot(ep, res[k], ".-", color=c, label=k.split("_")[0], ms=4)
            ax.set_yscale("log")
        else:
            y = res[key]
            ax.plot(ep, y, ".-", label="results", ms=4)
            if len(y) > 3 and key != "lr":
                ax.plot(ep, gaussian_filter1d(y, sigma=3), ":", label="smooth", lw=2)
        if key != "lr":
            ax.axvline(
                ep[best],
                color="gray",
                ls="--",
                lw=1,
                label=f"best.pt (ep {int(ep[best])})",
            )
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)

    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Plot results.csv written by train.py")
    p.add_argument("csv", help="results.csv")
    p.add_argument(
        "--out", default=None, help="output png (default: results.png next to the csv)"
    )
    args = p.parse_args()

    out = args.out or Path(args.csv).with_name("results.png")
    res = load(args.csv)
    plot(res, out)
    b = int(np.argmin(res["val_nme"]))
    print(
        f"best epoch {int(res['epoch'][b])}: val NME {res['val_nme'][b]:.4f}  PCK {res['val_pck05'][b]:.4f}"
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()

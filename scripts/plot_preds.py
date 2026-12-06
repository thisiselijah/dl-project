"""Draw ResTransFPN predictions on the original images, like Ultralytics' val_batch*_pred.jpg.

Reads the per-keypoint CSV written by `evaluate.py --save-csv` and writes two grids:
    <prefix>_grid.jpg   the first N images (sorted by name), a typical sample
    <prefix>_worst.jpg  the N images with the highest mean NME, for error analysis
GT = green, prediction = red, a yellow line joins each pair (legend on top). Each tile is titled with
the image name and its mean NME.

Usage (from the repo root):
    uv run python scripts/plot_preds.py runs/fused/<name>/test_preds.csv --data-dir data
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE_W, TILE_H, BAR = 640, 480, 28
LEGEND_H = 44
GT_COLOR, PRED_COLOR, LINK_COLOR = (0, 255, 0), (255, 40, 40), (255, 220, 0)


def load(csv_path):
    rows = defaultdict(list)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows[r["image"]].append(r)
    return rows


def find_image(data_dir, split, name):
    p = Path(data_dir) / split / "images" / name
    if p.exists():
        return p
    hits = list(Path(data_dir).glob(f"*/images/{name}"))
    return hits[0] if hits else None


def draw_tile(path, rows, font):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    r = max(4, max(im.size) // 150)
    w = max(2, r // 2)
    for row in rows:
        gx, gy, px, py = (float(row[k]) for k in ("gt_x", "gt_y", "pred_x", "pred_y"))
        d.line([gx, gy, px, py], fill=LINK_COLOR, width=w)
        d.ellipse([gx - r, gy - r, gx + r, gy + r], outline=GT_COLOR, width=w)
        d.ellipse([px - r, py - r, px + r, py + r], outline=PRED_COLOR, width=w)

    # letterbox into a fixed tile, with a title bar on top
    s = min(TILE_W / im.width, (TILE_H - BAR) / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    tile = Image.new("RGB", (TILE_W, TILE_H), (40, 40, 40))
    tile.paste(im, ((TILE_W - im.width) // 2, BAR + (TILE_H - BAR - im.height) // 2))
    nme = np.mean([float(row["nme"]) for row in rows])
    ImageDraw.Draw(tile).text(
        (6, 4), f"{path.name}  NME {nme:.3f}", fill=(255, 255, 255), font=font
    )
    return tile


def draw_legend(d, x, y, font):
    """GT / prediction / error markers, drawn in a strip above the tiles."""
    r = 9
    for color, text, kind in (
        (GT_COLOR, "GT (ground truth)", "circle"),
        (PRED_COLOR, "Pred (ResTransFPN)", "circle"),
        (LINK_COLOR, "error (GT -> Pred)", "line"),
    ):
        cy = y + LEGEND_H // 2
        if kind == "circle":
            d.ellipse([x, cy - r, x + 2 * r, cy + r], outline=color, width=3)
            x += 2 * r + 8
        else:
            d.line([x, cy, x + 30, cy], fill=color, width=3)
            x += 38
        d.text((x, cy - 11), text, fill=(255, 255, 255), font=font)
        x += d.textlength(text, font=font) + 40


def save_grid(names, rows, data_dir, split, out, cols, font):
    tiles = []
    for n in names:
        p = find_image(data_dir, split, n)
        if p is None:
            print(f"warning: image {n} not found under {data_dir}")
            continue
        tiles.append(draw_tile(p, rows[n], font))
    if not tiles:
        return
    nrows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * TILE_W, LEGEND_H + nrows * TILE_H), (20, 20, 20))
    draw_legend(ImageDraw.Draw(grid), 12, 0, font)
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * TILE_W, LEGEND_H + (i // cols) * TILE_H))
    grid.save(out, quality=90)
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description="Visualize predictions from evaluate.py")
    p.add_argument("csv", help="CSV written by evaluate.py --save-csv")
    p.add_argument("--data-dir", default="data", help="folder with {split}/images")
    p.add_argument("--split", default="test")
    p.add_argument("-n", type=int, default=16, help="images per grid")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument(
        "--prefix",
        default=None,
        help="output prefix (default: <split>_pred next to the csv)",
    )
    args = p.parse_args()

    rows = load(args.csv)
    prefix = args.prefix or str(Path(args.csv).with_name(f"{args.split}_pred"))
    try:
        font = ImageFont.load_default(size=18)  # Pillow >= 10.1
    except TypeError:
        font = ImageFont.load_default()

    names = sorted(rows)
    save_grid(names[: args.n], rows, args.data_dir, args.split, f"{prefix}_grid.jpg",
              args.cols, font)  # fmt: skip

    worst = sorted(names, key=lambda n: -np.mean([float(r["nme"]) for r in rows[n]]))
    save_grid(worst[: args.n], rows, args.data_dir, args.split, f"{prefix}_worst.jpg",
              args.cols, font)  # fmt: skip


if __name__ == "__main__":
    main()

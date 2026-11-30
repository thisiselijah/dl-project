"""
Description: data.py is used to define the MTDDH dataset object.
Author: Hsu, Chao-Lin
"""

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from pathlib import Path


class MTDDH_Dataset(Dataset):
    """
    TODO: This is for the training with my model
    """

    def __init__(self, img_dir, size=(1024, 768), transform=None) -> None:
        self.paths = sorted(
            list(Path(img_dir).glob("*.jpg")) + list(Path(img_dir).glob("*.png"))
        )
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        pass


# 第 1 步：取路徑、讀影像

# ┌────────────────┬────────────────────────────────────────────────────────────────────┐
# │    要做什麼   │                                提示                                │
# ├────────────────┼────────────────────────────────────────────────────────────────────┤
# │ 取這一筆的路徑 │ 從 self.paths 用 index 取                                          │
# ├────────────────┼────────────────────────────────────────────────────────────────────┤
# │ 讀影像並轉灰階 │ Image.open(...).convert("___")。RGB 和灰階兩種影像都會統一成單通道 │
# ├────────────────┼────────────────────────────────────────────────────────────────────┤
# │ 取原圖大小     │ img.size                                                           │
# └────────────────┴────────────────────────────────────────────────────────────────────┘

# ⚠️ PIL 的 img.size 是 (W, H)，和 ultralytics 的 r.orig_shape（(H, W)）順序相反。
# <details><summary>填空</summary>

# path = self.paths[index]
# img = Image.open(path).convert("___")
# W, H = img.___
# </details>

# 第 2 步：讀 GT

# 你的 load_gt 參數順序是 (image_path, H, W)，用關鍵字參數呼叫最安全。它回傳的已經是原圖的像素座標。
# <details><summary>填空</summary>

# cls, box, kpts, vis = load_gt(path, H=___, W=___)
# </details>

# （找不到 label 時 load_gt 會回傳 None。這份資料集每張圖都有 label，可以先不處理，或加一行 assert。）

# 第 3 步：排成 8 個點

# 上次的提示：同一個類別裡，依框的 cx 排序，cx 小的在前（影像左側）。
# <details><summary>填空</summary>

# order = []
# for c in (0, 1):
#     idx = np.where(cls == c)[0]
#     idx = idx[np.argsort(box[idx, ___])]
#     order.extend(idx)

# kpts8 = kpts[order].reshape(___, 2)   # (8, 2) original pixels
# vis8  = vis[order].reshape(___)       # (8,)
# boxes = box[order]                    # (4, 4) original pixels, used for NME normalization
# </details>

# 第 4 步：letterbox

# <details><summary>填空</summary>

# tw, th = self.size
# scale = min(tw / ___, th / ___)
# new_w, new_h = round(W * scale), round(H * scale)
# pad_x, pad_y = (tw - new_w) // 2, (th - new_h) // 2

# canvas = np.zeros((th, tw), dtype=np.uint8)
# canvas[pad_y:pad_y + ___, pad_x:pad_x + ___] = np.array(img.resize((new_w, new_h), Image.BILINEAR))

# kpts_in = kpts8 * ___ + np.array([___, ___])
# </details>

# - canvas 的形狀是 (高, 寬)，numpy 的順序是先列後行，所以是 (th, tw)。
# - img.resize 吃的是 (寬, 高)，又是 PIL 的順序。
# - 明確寫出 Image.BILINEAR，不要依賴預設值。

# 進階（精度）：new_w 經過四捨五入，實際的縮放比例 new_w / W 和 scale 會有一點點差距，在影像邊緣最多差 0.5 像素。PCK 的容許範圍大約只有 7 像素，所以影響很小。如果想完全精確，x 和 y 可以各自用 new_w / W、new_h / H 當比例。

# 第 5 步：轉成 tensor

# ┌────────────────────────────────┬──────────────────────────────────────────────────────────────────┐
# │            要做什麼            │                               提示                               │
# ├────────────────────────────────┼──────────────────────────────────────────────────────────────────┤
# │ uint8 → float，0–1             │ torch.from_numpy(canvas).float() / 255                           │
# ├────────────────────────────────┼──────────────────────────────────────────────────────────────────┤
# │ 加上 channel 維度並複製成 3 份 │ .unsqueeze(0) 變成 (1, H, W)，再 .repeat(3, 1, 1) 變成 (3, H, W) │
# ├────────────────────────────────┼──────────────────────────────────────────────────────────────────┤
# │ 座標轉成 tensor                │ load_gt 回傳 float64，轉成 float32，和模型的精度一致             │
# └────────────────────────────────┴──────────────────────────────────────────────────────────────────┘

# <details><summary>填空</summary>

# image = torch.from_numpy(canvas).float().div(255).unsqueeze(___).repeat(___, 1, 1)
# kpts_t = torch.from_numpy(kpts_in).___()
# </details>

# 第 6 步：回傳 dict

# return {
#     "image": image,                         # (3, th, tw)
#     "kpts": kpts_t,                         # (8, 2) input-image coords
#     "vis": ...,                             # (8,)
#     "meta": {
#         "path": str(path),                  # str, not Path; default collate can't handle Path
#         "orig_size": torch.tensor([H, W]),
#         "scale": ...,
#         "pad": torch.tensor([pad_x, pad_y]),
#         "boxes": ...,                       # (4, 4) original pixels
#         "kpts_orig": ...,                   # (8, 2) original pixels, handy for evaluation
#     },
# }
# meta 裡全部都用 tensor 或 str。DataLoader 預設的 collate 會把同一個 key 的 tensor 疊成 batch，字串則合併成 list。

# 自己檢查

# ds = MTDDH_Dataset("data/train/images")
# s = ds[0]
# print(s["image"].shape, s["kpts"].shape, s["vis"].shape)   # (3, 768, 1024) (8, 2) (8,)
# 寫好後跟我說，我用真實資料幫你跑之前說的 4 項檢查：形狀、畫圖確認位置和左右（包含 dataset1_train_w115）、座標來回轉換、DataLoader。
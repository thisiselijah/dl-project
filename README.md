# Deep Learning @NCKU

MTDDH 小兒髖關節關鍵點偵測作業：輸入單張正位骨盆 X 光，用 YOLO-Pose 預測左右髖關節共 8 個關鍵點，並以 Pose
mAP50–95、NME、PCK@0.05 評估。

## 物件偵測基礎

物件偵測（Object
Detection）結合了影像分類（Classification）與物件定位（Localization），目標是在一張輸入影像中找出所有感興趣的目標，預測其類別並以邊界框標示位置。

> **Problem Formulation.** Given an input image tensor
> $I \in \mathbb{R}^{H \times W \times C}$ of height $H$, width $W$, and $C$
> channels, object detection is formulated as a set-valued mapping
> $f_\theta: \mathbb{R}^{H \times W \times C} \to \mathcal{P}_{\text{fin}}(\mathcal{B} \times \mathcal{C} \times \mathcal{S})$
> that predicts a finite set of $N$ object instances:
>
> $$\hat{\mathcal{D}} = \left\{ (\mathbf{b}_i, c_i, s_i) \right\}_{i=1}^{N}, \quad \mathbf{b}_i \in \mathcal{B},\; c_i \in \mathcal{C},\; s_i \in \mathcal{S}$$
>
> where
> $\mathbf{b}_i = (x_i, y_i, w_i, h_i) \in \mathcal{B} \subset \mathbb{R}^4$
> denotes the bounding box parameterized by its center coordinates $(x_i, y_i)$
> and spatial dimensions $(w_i, h_i)$ (equivalently expressed via top-left and
> bottom-right corners $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$),
> $c_i \in \mathcal{C} = \{1, 2, \dots, K\}$ represents the discrete semantic
> class index among $K$ foreground categories, and
> $s_i \in \mathcal{S} = [0, 1]$ indicates the predicted confidence score.

## Dataset

載點:
[資料集](https://drive.google.com/file/u/0/d/1RiZPit24Z-WglDqzsDT5VUzkqWlScD-Q/view?usp=sharing&pli=1)

| cls | 類別       | kpt 0                      | kpt 1                          |
| --- | ---------- | -------------------------- | ------------------------------ |
| 0   | hip_pelvis | 髖臼上外側緣 (ASM, P-line) | 三叉軟骨中心 (TCC, H-line)     |
| 1   | hip_femour | 股骨頭中心 (FHC)           | 幹骺端上緣中點 (MOFM, H-point) |

- 標註格式：`cls cx cy w h kx0 ky0 v0 kx1 ky1 v1`（座標正規化 0–1，v 為可見性）
- 每張影像通常 4 行：左右各一個 `hip_pelvis`、一個 `hip_femour`
- 切分：train 1041 / val 344 / test 347

## 指標

- NME: 越低越好，最好是 0。預測點和 GT 的平均距離，除以 GT 框的長邊，0.0392 代表平均偏差大約是框長邊的 3.9%
- PCK@0.05: 越高越好，最好是 1 。誤差小於框長邊 5% 的點佔多少比例。0.7874 代表有 78.7% 的點落在容許範圍內。

## Google Drive

```bash
MyDrive/
└─ dl-project/
   ├─ notebook/
   │  └─ train_yolo.ipynb          ← open this in Colab
   ├─ src/
   │  └─ dl_project/
   │     ├─ __init__.py            ← required, otherwise `import dl_project` fails
   │     ├─ metrics.py
   │     ├─ utils.py
   │     └─ data.py
   ├─ data/
   │  └─ mtddh_xray_2d_course_60_20_20.zip   ← zip only, no need to unzip
   └─ runs/                         ← created automatically by training, no need to make it
```

## 自建模型：ResTransFPN

架構：ResNet50 → Tiny Transformer（C5）→ FPN → HeatmapHead，輸出 8 張 heatmap。

### 遠端 GPU 機器（PrimeHub 等）一鍵訓練

`scripts/run_remote.sh` 會依序：安裝 uv → clone repo
→ 建立環境（沿用系統的 PyTorch）→ 下載資料集 → 下載 ResNet50
ImageNet 權重 → 訓練 → 在 test 評估 → 把結果存到 `SAVE_DIR`。

```bash
curl -LO https://raw.githubusercontent.com/thisiselijah/dl-project/master/scripts/run_remote.sh

# quick smoke test: 1 epoch on 16 images
EPOCHS=1 TRAIN_ARGS="--limit 16" NAME=smoke bash run_remote.sh

# full run (2 GPUs by default)
NAME=fused_1024 bash run_remote.sh
```

- 不要在 `/phfs` 底下執行 clone，程式碼和資料預設放在 `$HOME/dl-project`。
- 結果（`best.pt`、`last.pt`、`results.csv`、`train.log`、`test_metrics.txt`、`test_preds.csv`，以及圖
  `results.png`、`test_pred_grid.jpg`、`test_pred_worst.jpg`）預設存到 PrimeHub 群組空間
  `/project/<group>/runs/<NAME>/`（也就是
  `/home/jovyan/<group>/runs/<NAME>/`）。不要存到 `/phfs`（大檔案會 I/O
  error）或 `./artifacts`（上限 100 MB）。
- 同一個 `NAME` 再執行一次會從 `last.pt` 自動續訓。

常用參數（環境變數）：

| 變數         | 預設                    | 說明                                               |
| ------------ | ----------------------- | -------------------------------------------------- |
| `NAME`       | `fused_1024`            | 這次訓練的名稱                                     |
| `GPUS`       | `2`                     | GPU 數量                                           |
| `EPOCHS`     | `100`                   |                                                    |
| `BATCH`      | `8`                     | 總 batch size，平均分到每張 GPU                    |
| `PRETRAINED` | `1`                     | `1` 用 ImageNet 權重，`0` 隨機初始化               |
| `TRAIN_ARGS` |                         | 其他 `train.py` 參數，例如 `"--lr 3e-4 --sigma 3"` |
| `SAVE_DIR`   | `/project/<group>/runs` | 結果存放位置                                       |
| `SKIP_TRAIN` | `0`                     | `1` 只評估既有的 `best.pt`                         |
| `STAGE1`     |                         | 已完成的第 1 階段 run 名稱；設定後改成訓練第 2 階段的 refiner |
| `EVAL_ARGS`  |                         | 其他 `evaluate.py` 參數，例如 `"--refine-flip"`    |

完整參數列表見 `scripts/run_remote.sh` 開頭的註解。

#### 上傳結果到 Google Drive（選用）

1. 在自己的電腦取得 token（只做一次）：`brew install rclone`，再執行
   `rclone authorize "drive"`，瀏覽器登入同意後，複製終端機印出的 JSON。
2. 執行時加上 `GDRIVE_TOKEN`，結果會上傳到 Drive 的
   `dl-project/runs/fused/<NAME>/`：

```bash
GDRIVE_TOKEN='{"access_token":"...","token_type":"Bearer","refresh_token":"...","expiry":"..."}' \
NAME=fused_1024 bash run_remote.sh
```

- 預設上傳 `best.pt` 和 log；`UPLOAD_LAST=1` 會連 `last.pt`（約 330
  MB）一起上傳。
- token 等同整個 Google
  Drive 的讀寫權限，不要 commit 或貼到公開的地方；用完可在 Google 帳戶「安全性 → 第三方存取權」撤銷。

### 本機

```bash
uv run python scripts/train.py --epochs 1 --limit 16 --name smoke     # smoke test
uv run python scripts/train.py --name fused_1024                      # full run
uv run python scripts/evaluate.py --weights runs/fused/fused_1024/best.pt --split test --save-csv preds.csv
uv run python scripts/plot_results.py runs/fused/fused_1024/results.csv          # training curves -> results.png
uv run python scripts/plot_preds.py preds.csv --data-dir data                     # test_pred_grid.jpg / test_pred_worst.jpg
```

### 兩階段：先粗後細（patch refiner）

第 1 階段（ConvNeXtTransUNet）在整張縮小的影像上找出 8 個點的大概位置；第 2 階段
（`models/refiner.py`）在每個點附近，從**原圖**裁一塊 128×128 的小區塊（約 2.3 倍的解析度），
重新預測一次。計算量只花在 8 個點附近。細節見 `src/dl_project/refine.py`。

```bash
# 遠端：替已完成的第 1 階段 run 訓練 refiner（最後會評估兩階段的 test 結果）
GDRIVE_TOKEN='...' STAGE1=rtu_cnxt_zscore_e40 NAME=ref_cnxt_zscore EPOCHS=40 BATCH=16 bash run_remote.sh

# 本機
uv run python scripts/train_refine.py --stage1 runs/fused/<stage1>/best.pt --name ref_<stage1>
uv run python scripts/evaluate.py --weights runs/fused/<stage1>/best.pt --refiner runs/fused/ref_<stage1>/best.pt
```

## TODO

1. 讀資料：影像和 label 轉成模型需要的輸入和訓練目標
2. 模型：選定架構並實作
3. 訓練：loss、optimizer、存權重，先用少量資料確認模型學得起來
4. 評估：NME、PCK@0.05、Pose mAP50–95，和 YOLO 用同一套標準比較
5. 推論：輸入一張圖，輸出關鍵點
6. 實驗和報告：比較、消融實驗、錯誤分析

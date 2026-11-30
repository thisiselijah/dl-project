# Deep Learning @NCKU

MTDDH 小兒髖關節關鍵點偵測作業：輸入單張正位骨盆 X 光，用 YOLO-Pose 預測左右髖關節共 8 個關鍵點，並以 Pose mAP50–95、NME、PCK@0.05 評估。

## 物件偵測基礎
物件偵測（Object Detection）結合了影像分類（Classification）與物件定位（Localization），目標是在一張輸入影像中找出所有感興趣的目標，預測其類別並以邊界框標示位置。

> **Problem Formulation.** Given an input image tensor $I \in \mathbb{R}^{H \times W \times C}$ of height $H$, width $W$, and $C$ channels, object detection is formulated as a set-valued mapping $f_\theta: \mathbb{R}^{H \times W \times C} \to \mathcal{P}_{\text{fin}}(\mathcal{B} \times \mathcal{C} \times \mathcal{S})$ that predicts a finite set of $N$ object instances:
> 
> $$\hat{\mathcal{D}} = \left\{ (\mathbf{b}_i, c_i, s_i) \right\}_{i=1}^{N}, \quad \mathbf{b}_i \in \mathcal{B},\; c_i \in \mathcal{C},\; s_i \in \mathcal{S}$$
> 
> 
> 
> where $\mathbf{b}_i = (x_i, y_i, w_i, h_i) \in \mathcal{B} \subset \mathbb{R}^4$ denotes the bounding box parameterized by its center coordinates $(x_i, y_i)$ and spatial dimensions $(w_i, h_i)$ (equivalently expressed via top-left and bottom-right corners $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$), $c_i \in \mathcal{C} = \{1, 2, \dots, K\}$ represents the discrete semantic class index among $K$ foreground categories, and $s_i \in \mathcal{S} = [0, 1]$ indicates the predicted confidence score.

## Dataset
載點: [資料集](https://drive.google.com/file/u/0/d/1RiZPit24Z-WglDqzsDT5VUzkqWlScD-Q/view?usp=sharing&pli=1)

| cls | 類別 | kpt 0 | kpt 1 |
|---|---|---|---|
| 0 | hip_pelvis | 髖臼上外側緣 (ASM, P-line) | 三叉軟骨中心 (TCC, H-line) |
| 1 | hip_femour | 股骨頭中心 (FHC) | 幹骺端上緣中點 (MOFM, H-point) |

- 標註格式：`cls cx cy w h kx0 ky0 v0 kx1 ky1 v1`（座標正規化 0–1，v 為可見性）
- 每張影像通常 4 行：左右各一個 `hip_pelvis`、一個 `hip_femour`
- 切分：train 1041 / val 344 / test 347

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

## TODO
1. 讀資料：影像和 label 轉成模型需要的輸入和訓練目標
2. 模型：選定架構並實作
3. 訓練：loss、optimizer、存權重，先用少量資料確認模型學得起來
4. 評估：NME、PCK@0.05、Pose mAP50–95，和 YOLO 用同一套標準比較
5. 推論：輸入一張圖，輸出關鍵點
6. 實驗和報告：比較、消融實驗、錯誤分析

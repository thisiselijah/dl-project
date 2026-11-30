# MTDDH 小兒髖關節關鍵點偵測 — 實驗報告

## 1. Baseline：YOLO11n-Pose

### 1.1 執行環境

| 項目 | 內容 |
|---|---|
| 平台 | Google Colab |
| GPU | NVIDIA Tesla T4（15 GB） |
| 系統記憶體 | 12.7 GB |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 |
| Ultralytics | 8.4.222 |
| 評估套件 | mmpose 1.3.2（`keypoint_nme`、`keypoint_pck_accuracy`） |
| 訓練時間 | 0.553 小時（100 epochs） |

### 1.2 資料集

| 項目 | 內容 |
|---|---|
| 來源 | MTDDH（Science Data Bank V1, 2025），課程整理後的 YOLO-Pose 版本 |
| 切分 | Train 1041 / Validation 344 / Test 347 |
| 影像來源 | Dataset 1：JPG、RGB；Dataset 2：PNG、灰階（Test：173 / 174 張） |
| 類別 | `hip_pelvis`（kpt 0：髖臼上外側緣 ASM，kpt 1：三叉軟骨中心 TCC）<br>`hip_femour`（kpt 0：股骨頭中心 FHC，kpt 1：幹骺端上緣中點 MOFM） |
| 標註格式 | `cls cx cy w h kx0 ky0 v0 kx1 ky1 v1`（座標正規化至 0–1） |
| 每張影像 | 4 個物件（左右各一個 `hip_pelvis`、一個 `hip_femour`），共 8 個關鍵點 |
| 可見度 | `v` 僅有 1、2 兩種值，所有關鍵點皆計入評估 |

### 1.3 模型

| 項目 | 內容 |
|---|---|
| 架構 | YOLO11n-Pose（196 layers，2.66 M 參數，6.7 GFLOPs） |
| 預訓練權重 | `yolo11n-pose.pt`（COCO-Pose），轉移 499/541 個權重 |
| 輸出層調整 | 類別數 80 → 2；關鍵點 `kpt_shape` [17, 3] → [2, 3] |

### 1.4 前處理與資料增強

**前處理**：影像等比例縮放至長邊 640，不足處補邊（letterbox），像素值除以 255 正規化至 0–1。

**資料增強**（Ultralytics 預設值）：

| 增強 | 設定 |
|---|---|
| Mosaic | p = 1.0，最後 10 個 epoch 關閉（`close_mosaic=10`） |
| 水平翻轉 | p = 0.5（`flip_idx: [0, 1]`：每個物件只含單側的點，翻轉時不需交換關鍵點順序） |
| 平移 | ±10%（`translate=0.1`） |
| 縮放 | ±50%（`scale=0.5`） |
| HSV | `hsv_h=0.015`、`hsv_s=0.7`、`hsv_v=0.4` |
| Albumentations | Blur、MedianBlur、ToGray、CLAHE（各 p = 0.01） |
| 未使用 | 旋轉、剪切、透視、上下翻轉、MixUp、CutMix、Copy-Paste（皆為 0） |

### 1.5 超參數

| 項目 | 設定 |
|---|---|
| Epochs | 100（`patience=100`，未觸發 early stopping） |
| Batch size | 16（梯度累積 4 步，等效 batch 64，`nbs=64`） |
| 輸入尺寸 | 640 |
| 最佳化器 | AdamW（`optimizer=auto` 自動選擇） |
| 初始學習率 | 0.001667（由 `auto` 依類別數計算，設定的 `lr0=0.01` 被忽略） |
| 學習率排程 | 線性衰減至初始值的 1%（`lrf=0.01`），前 3 個 epoch warmup |
| Momentum（β₁） | 0.9 |
| Weight decay | 0.0005 |
| 混合精度 | AMP 開啟 |
| Seed | 0 |
| 權重選擇 | `best.pt`：驗證集 fitness（Pose mAP50–95 + Box mAP50–95）最高的 epoch |

### 1.6 損失函數

YOLO-Pose 的 `v8PoseLoss`，5 項加權相加：

| 項目 | 內容 | 權重 |
|---|---|---|
| `box_loss` | CIoU loss（1 − CIoU） | 7.5 |
| `dfl_loss` | Distribution Focal Loss（框邊界） | 1.5 |
| `cls_loss` | BCE（類別） | 0.5 |
| `pose_loss` | OKS-based keypoint loss：1 − exp(−d² / (2·(2σ)²·area)) | 12.0 |
| `kobj_loss` | BCE（關鍵點可見度） | 1.0 |

其中 d 為預測點與 GT 點的距離，area 為 GT 框面積，σ = 1 / 關鍵點數 = 0.5（非 COCO 17 點時的預設值）。

### 1.7 評估方式

所有指標皆在 **Test 集**（347 張，1388 個物件，2776 個關鍵點）上計算。

**Pose mAP50–95**：以 Ultralytics `model.val(split="test")` 計算（`conf=0.001`、NMS IoU 0.7）。OKS 的 σ = 0.5，area = GT 框面積 × 0.53，對 OKS 閾值 0.50–0.95 取平均 AP。

**NME 與 PCK@0.05**：

1. 推論：`model.predict`（`conf=0.25`、NMS IoU 0.5），取得每個預測物件的類別、框與關鍵點（原圖像素座標）。
2. 讀取 GT：將正規化座標乘上影像寬高，轉為像素座標。
3. 配對：每張影像依類別分開，以框中心距離為成本，使用匈牙利演算法（`scipy.optimize.linear_sum_assignment`）一對一配對；距離超過 GT 框長邊者視為未配對。
4. 漏偵測：未配對的 GT 物件，以 GT 點向右平移一個框長邊作為預測，使其 NME 計為 1.0、PCK 判為失敗。
5. 計算：以 mmpose 的 `keypoint_nme`、`keypoint_pck_accuracy` 對全部物件一次計算。正規化因子為 **GT 框長邊**（像素），mask 為 `v > 0`。另外報告只計入已配對物件的 NME 作為補充。

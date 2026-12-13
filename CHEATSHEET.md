# CHEATSHEET — HVI-MAR

Tài liệu một file để hiểu **thuật toán, luồng code và nguyên lý xử lý** của bài nộp
Low-Light Image Enhancement trên LOL-v2-real.

- **Đọc nhanh 5 phút:** mục 0, 1, 13.
- **Hiểu pipeline:** mục 2 → 7.
- **Đọc code:** mục 8, 9.
- **Chạy lại / debug:** mục 10 → 15.

---

## 0. TL;DR

Pipeline gồm **3 tầng**:

```text
Low ──► HVI-CIDNet (đóng băng, α=0.8) ──► I_base
     ──► RefinementHead (1.44M)         ──► ảnh enhanced
     ──► Quality guard per-image        ──► PNG 8-bit
```

- Backbone **không train**, chỉ inference và cache lại.
- Head nhỏ học phần còn thiếu: độ tương phản, chi tiết, cân bằng sáng.
- Guard chỉ can thiệp ảnh vượt budget chất lượng.

**Kết quả bản nộp (100 ảnh test):**

| MLI | CI | E | AG | z̄ | 4/4 |
|---:|---:|---:|---:|---:|:---:|
| 0.4158 | 0.2099 | 7.4281 | 0.1087 | **+2.1602** | ✅ |

Mốc beat-all: `MLI 0.3317 · CI 0.2085 · E 7.2184 · AG 0.1052`; AWF z̄ `+1.4479`.

**Điểm yếu cần nhớ:** CI chỉ hơn mốc **0.7%**, AG hơn **3.3%**; ảnh có xu hướng
sáng/nét hơn GT; một vài ảnh sát ngưỡng chất lượng.

**Chạy:**

```bash
bash src/pipeline/run_all.sh          # dùng checkpoint có sẵn, ~30 s
```

Hoặc mở `main.ipynb` → Run All (~12–15 phút, có train thật).

---

## 1. Bài toán & dữ liệu

- Dataset: **LOL-v2-real** (`data/LOL-v2/Real_captured`).
- `Train`: **689** cặp `Low` / `Normal`.
- `Test`: **100** cặp `Low` / `Normal`.
- Ảnh giữ nguyên kích thước gốc (thường 600×400), lưu PNG 8-bit.
- Tên file test: `lowXXXXX.png`; GT tương ứng `normalXXXXX.png`.

Ràng buộc:

- Chạy được trên **MacBook M1 Pro 16 GB**.
- **Không train / chọn operating point trên 100 ảnh test**.
- Metric chấm trên kênh **L\* CIELAB**, không phải grayscale Rec.601.

Code đọc dữ liệu: `src/dataset.py::list_pairs`, `src/dataset.py::split_train_val`.

---

## 2. Metric

### 2.1 Định nghĩa

Tất cả tính trên **L\* của CIELAB** (sRGB → XYZ → L\*), L\* chuẩn hoá về `[0,1]`
cho MLI/CI/AG:

```text
MLI = mean(L*)
CI  = std_population(L*)
E   = -Σ p_i · log2(p_i)      histogram 256 bins của L* 8-bit
AG  = mean sqrt(gx² + gy²)     forward differences trên L* float
```

- `CI` dùng **population SD** (`ddof=0`).
- `E` dùng histogram **8-bit đã làm tròn**, đúng như ảnh PNG sẽ bị chấm.
- `AG` tính trên vùng hợp lệ `(H-1, W-1)`.

Code: `src/metrics.py::{lab_l_float, entropy, average_gradient, compute_metrics}`.

### 2.2 Baseline và mốc beat-all

| Method | MLI | CI | E | AG |
|---|---:|---:|---:|---:|
| AWF | 0.3317 | 0.1963 | 7.2184 | 0.1052 |
| AGCWD | 0.2259 | **0.2085** | 6.8703 | 0.0793 |
| SDD | 0.2425 | 0.1192 | 6.5764 | 0.0240 |
| CLAHE | 0.1948 | 0.1273 | 6.4399 | 0.0647 |
| RRM | 0.2724 | 0.0922 | 6.2910 | 0.0207 |

`BEAT_TARGETS` = max từng cột:

```text
MLI 0.3317 · CI 0.2085 · E 7.2184 · AG 0.1052
```

Thống kê baseline (population SD):

```text
MLI: μ=0.25346  σ=0.04648
CI : μ=0.14870  σ=0.04552
E  : μ=6.67920  σ=0.33039
AG : μ=0.05878  σ=0.03247
```

Code: `src/metrics.py::{BASELINE_TABLE, BEAT_TARGETS, MU, SIGMA}`.

### 2.3 z-score

```text
z_m = (m - μ_m) / σ_m
z̄   = (z_MLI + z_CI + z_E + z_AG) / 4
```

Đóng góp của bản nộp:

| Metric | Giá trị | z |
|---|---:|---:|
| MLI | 0.4158 | **+3.49** |
| CI | 0.2099 | **+1.34** |
| E | 7.4281 | +2.27 |
| AG | 0.1087 | +1.54 |
| **z̄** | | **+2.16** |

→ z̄ chủ yếu đến từ MLI/E; CI và AG là hai cột mỏng nhất.

### 2.4 Vì sao metric khớp đề

Hàng `Input` tính bằng code này ra `0.0500 / 0.0443 / 4.5533 / 0.0129`, sai khác
tối đa **5e-5** so với đề. Đây là bằng chứng định nghĩa L\*, histogram và
gradient đã khớp.

---

## 3. Luồng tổng quát

```text
data/.../Low ──► load_rgb (uint8 RGB)
                     │
                     ▼
        HVIEnhancer (frozen, gated2=True, α=0.8)
                     │
                     ▼
        I_base float [0,1] ──► save_rgb PNG 8-bit
                     │              (output/cache/base_*)
                     ▼
   CachedPairDataset: (Low, I_base, Normal) + random crop/flip
                     │
                     ▼
        RefinementHead(base, low) ──► out, theta
                     │
                     ▼
        quality_guard(out, I_base) ──► PNG 8-bit
                     │              (output/images)
                     ▼
        compute_metrics / evaluate_folder
```

### 3.1 Vì sao cache HVI?

HVI-CIDNet là transformer, ~0.16 s/ảnh trên M1 Pro. Nếu train head mà chạy lại
backbone mỗi epoch thì rất chậm. Cache một lần:

- `output/cache/base_train/` — 689 ảnh (~130 s, ~230 MB).
- `output/cache/base_test/` — 100 ảnh (~16 s, ~38 MB).

Sai khác giữa HVI live và cache 8-bit ≤ **0.002**, nên train/infer trên cache là
nhất quán.

Code: `src/pipeline/01_cache_base.py::main`.

### 3.2 Vì sao có guard?

Metric là **no-reference, càng cao càng tốt**, nên tối ưu thuần metric rất dễ
làm cháy highlight, tăng noise, tạo halo. Guard đo lại trên **đúng ảnh 8-bit**
và chỉ kéo về base khi vượt budget.

Code: `src/guard.py::quality_guard`.

---

## 4. Backbone HVI-CIDNet (đóng băng)

File: `src/models/hvi.py`.

- Class `HVIEnhancer`.
- Load checkpoint `output/checkpoints/HVI_LOLv2_real_best_PSNR.pth`.
- Cấu hình đúng mode tác giả dùng cho LOL-v2-real:
  - `trans.gated = False`
  - `trans.gated2 = True`
  - `trans.alpha = 0.8`
- Input: `(B,3,H,W)` RGB float `[0,1]`.
- Pad reflect cho `H,W` chia hết 8, chạy `CIDNet`, crop lại, clamp `[0,1]`.

Code gốc nằm ở `src/third_party/HVI-CIDNet/net/` (MIT).

Factory dùng chung: `src/models/factory.py::build_base("hvi" | "scratch" | "retinex")`.

---

## 5. Refinement head

File: `src/models/refinement.py`, class `RefinementHead`.

![Kiến trúc RefinementHead](assets/head_architecture.svg)

### 5.1 Input

```text
concat([ I_base (3), Low (3), luma(Low) (1) ]) → 7 kênh
```

`luma` là Rec.601: `0.299R + 0.587G + 0.114B`.

### 5.2 U-Net

`ConvBlock = Conv3×3 → SiLU → Conv3×3 → SiLU`.

| Tầng | Kênh | Ghi chú |
|---|---|---|
| `enc1` | 7 → 32 | stride 1 |
| `enc2` | 32 → 64 | stride 2 |
| `enc3` | 64 → 128 | stride 2 |
| `enc4` | 128 → 128 | stride 2 |
| `bottleneck` | 128 → 128 | 2 × ConvBlock |
| `dec3` | 256 → 64 | concat upsample + skip `enc3` |
| `dec2` | 128 → 32 | concat skip `enc2` |
| `dec1` | 64 → 32 | concat skip `enc1` |

Tổng: **1.441M** tham số.

### 5.3 `map_head` — 6 kênh map (4 map không gian)

`Conv1×1(32 → 6)` trên `dec1`:

| Map | Công thức | Vai trò |
|---|---|---|
| `res` (3 kênh) | `0.06 · tanh(m[0:3])` | residual màu, giới hạn ±0.06 |
| `detail` | `4.5 · sigmoid(m[3])` | hệ số chi tiết luma |
| `gain` | `0.5 + 0.8 · sigmoid(m[4])` | local contrast ∈ 0.5…1.3 |
| `transfer` | `3.4 · sigmoid(m[5])` | hệ số đưa chi tiết từ ảnh tối |

### 5.4 `theta_head` — 5 tham số tone toàn cục

```text
AdaptiveAvgPool2d(1) trên bottleneck (128)
→ Linear(128 → 64) → SiLU → Linear(64 → 5)
```

| θ | Công thức | Khoảng |
|---|---|---|
| gamma | `0.85 + 0.35·sigmoid(θ0)` | 0.85…1.20 |
| exposure | `0.04·tanh(θ1)` | −0.04…0.04 |
| contrast | `0.95 + 0.35·sigmoid(θ2)` | 0.95…1.30 |
| saturation | `0.90 + 0.25·sigmoid(θ3)` | 0.90…1.15 |
| blend | `0.60 + 0.40·sigmoid(θ4)` | 0.60…1.00 |

`tone_forward(base, θ)`:

```text
x = (base + exposure)^gamma
x = (x - mean(luma(x))) · contrast + mean(luma(x))   # mean-preserving
x = luma(x) + saturation · (x - luma(x))
x = blend · x + (1 - blend) · base
```

**Mean-preserving contrast** là mấu chốt: tăng CI mà không kéo cả ảnh sáng lên.

### 5.5 Các bước tái tạo

```text
1. out = tone_forward(base, θ)

2. y = luma(out)
   d = y - avgpool3(y)
   d = sign(d) · relu(|d| - 0.005)        # soft-shrink noise floor
   d = 0.12 · tanh(d / 0.12)              # soft-clip, chống ring
   y = y + detail · d

3. m = avgpool15(y)
   y = m + gain · shrink(y - m)           # local contrast

4. out = out + (y - luma(out)) + res      # chỉ đổi luma, giữ chroma

5. low_hf = luma(low) - avgpool3(luma(low))
   low_hf = sign(low_hf) · relu(|low_hf| - 0.02)
   out = out + transfer · low_hf          # chi tiết thật từ ảnh tối

6. out = clamp(out, 0, 1)
   out = highlight_rolloff(out, knee=0.88, span=0.12)

7. out = exposure_projection(out, base)   # inference
```

- `highlight_rolloff`: phần >0.88 đi qua `0.88 + 0.12·tanh((x−0.88)/0.12)`,
  tiệm cận 1.0 thay vì cắt trắng.
- `project`: neo mean L\* của output vào `clamp(mean L*(base)+0.04, 0.22, 0.44)`
  bằng 4 bước gamma damped; train dùng straight-through để forward giống
  inference nhưng backward không nổ gradient.

### 5.6 Nguyên lý thiết kế

| Vấn đề | Nguyên lý | Nơi code |
|---|---|---|
| HVI output quá mượt, không có texture | `detail transfer` lấy high-frequency từ ảnh tối | `RefinementHead.forward` |
| Nhiễu cảm biến bị khuếch đại thành texture giả | soft-shrink theo noise floor trước khi nhân map | `_shrink`, `shrink_tau` |
| Tăng contrast làm cả ảnh sáng lên | mean-preserving contrast + exposure projection | `tone_forward`, `project` |
| Cháy highlight khi sharpen | highlight roll-off + band loss + guard | `highlight_rolloff`, `metric_loss` |
| Halo quanh cạnh mạnh | soft-clip detail bằng `tanh`, halo penalty, guard | `detail_sat`, `quality_penalty` |
| Head “mua điểm” bằng ảnh bị wash out | quality penalty `bright/dark` + safe gate | `quality_penalty`, `train_head` |
| Một vài ảnh vẫn lỗi | guard blend nhỏ nhất về base | `quality_guard` |

### 5.7 Khởi tạo gần identity

- `map_head` zero weight/bias.
- Bias đặt để lúc đầu: detail ≈ 0.45, gain ≈ 0.96, transfer ≈ 0.9.
- `theta_head` bias đặt gần gamma=1, contrast=1, saturation=1, blend≈0.95.

Mục đích: head bắt đầu gần như ảnh HVI base, tránh phá ảnh ngay từ epoch đầu.

---

## 6. Training

File: `src/training.py`, hàm `train_head` và `validate_head`.

### 6.1 Dữ liệu & split

```python
pairs = list_pairs(data, "Train")          # 689
train_pairs, val_pairs = split_train_val(pairs, val_every=8)
# train=602, val=87
```

- `CachedPairDataset(crop=256, train=True)`: random crop + flip ngang/dọc.
- Batch 8, AdamW, cosine scheduler.
- Validation full-resolution, không crop, batch 1.

### 6.2 Loss

```text
L_rec = L1(out, gt) + 0.3 · SSIM(out, gt)
L     = L_rec + w_d · detail_loss(out, gt)

nếu w_m > 0:
    L += w_m · metric_loss(out) + w_q · quality_penalty(out, base, gt)
```

- `detail_loss`: khớp high-frequency luma với GT (hơi exaggerated).
- `metric_loss`: `-z̄ + 1.5·hinge + band_weight·over`.
- `quality_penalty`: clip, over/under-exposure, near-clip, flat noise, colour,
  bright/dark, halo, over-detail.

Ngưỡng dùng trong train (`src/losses.py`):

```text
TARGETS   = [0.3357, 0.2125, 7.2384, 0.1092]   # beat target + margin nhỏ
BAND_HIGH = [0.4400, 0.2250, 7.4500, 0.1150]   # chặn trên, chống "mua điểm"
```

Code: `src/losses.py::{metric_loss, quality_penalty, detail_loss, SSIMLoss}`.

### 6.3 Hai giai đoạn

```text
epoch < stage1:  w_m = 0          # chỉ học tái tạo
epoch ≥ stage1:  w_m = metric_weight · min(1, (epoch - stage1 + 1)/ramp)
```

Notebook: `stage1=4`, `ramp=2`, `metric_weight=0.10`.

### 6.4 Validate & safe gate

`validate_head`:

- `model.eval()`, `project=True`.
- Chạy full-res, chuyển output sang **8-bit** rồi mới tính metric.
- Tính thêm `clip`, `clip_p95`, `ag_ratio = AG / AG_gt`.

Checkpoint chỉ được lưu khi **đồng thời**:

```text
epoch + 1 ≥ stage1
val_z > best_z
MLI ≤ 0.440
mean clip ≤ 1.5%
AG / AG_gt ≤ 2.8
```

Nếu epoch đạt `stage1`, lưu thêm snapshot `*_stage1.pth`.

### 6.5 Lịch sử & checkpoint

- Checkpoint: `{"model", "width", "epoch", "val_z", "args"}`.
- History: `output/checkpoints/*.history.json`, mỗi epoch gồm
  `train_rec`, `train_metric_loss`, `metric_weight`, `val_z`, `val_metrics`,
  `val_clip`, `val_clip_p95`, `val_ag_ratio`.

### 6.6 Schedule của bản nộp

- Checkpoint nộp: `output/checkpoints/refinement_head.pth`.
- Train dài hơn notebook, best safe epoch **13**, `val_z = 2.172` theo metadata.
- Args của checkpoint nộp: 18 epoch, `stage1=0`, `ramp=1`,
  `quality_weight=1.2`, `detail_weight=1.0`, warm-start từ
  `refinement_head_ep11.pth` (file này không còn trong repo).
- Vì vậy **không thể tái lập byte-for-byte** checkpoint nộp; notebook train lại
  từ đầu như bản minh hoạ.
- Notebook train 20 epoch (`lr=5e-5`, `quality_weight=0.1`) để minh hoạ quy
  trình; checkpoint này là `refinement_head_fresh.pth`, **không dùng** cho bản
  nộp (`USE_FRESH_HEAD=False`).

---

## 7. Quality guard

File: `src/guard.py`.

Đo trên **đúng ảnh 8-bit** so với `I_base`:

| Budget | Ngưỡng |
|---|---|
| `clip` | ≤ max(0.02, base_clip + 0.01) |
| `near` | ≤ max(0.08, base_near + 0.03) |
| `noise` | ≤ max(0.030, 2.5 × base_noise) |
| `halo` | ≤ max(0.16, 2.2 × base_halo) |
| `color` | ≤ 0.030 |
| `MLI` | ≤ 0.46 |

Thuật toán:

```text
nếu ảnh đã OK:        trả về nguyên bản, alpha = 1.0
nếu vượt budget:      thử alpha = 0.95, 0.90, ..., 0.00
                      cand = base + alpha · (rgb - base)
                      chọn alpha lớn nhất mà cand vẫn OK
nếu không có:         trả về base
```

Guard chỉ chỉnh **15/100** ảnh trên bản nộp. Code đo: `src/tto.py::_measure`
(dùng chung với TTO ablation).

---

## 8. Bản đồ code

```text
xla/
├── main.ipynb                 # notebook tổng: data → train → eval → ảnh
├── train.py                   # CLI: head | scratch | retinex
├── src/
│   ├── dataset.py             # list_pairs, split_train_val, PairedDataset, CachedPairDataset
│   ├── metrics.py             # MLI/CI/E/AG, BEAT_TARGETS, zbar, evaluate_folder
│   ├── losses.py              # metric_loss, quality_penalty, detail_loss, SSIMLoss
│   ├── training.py            # train_head, validate_head, train_scratch, train_retinex
│   ├── guard.py               # quality_guard
│   ├── models/
│   │   ├── hvi.py             # HVIEnhancer
│   │   ├── refinement.py      # RefinementHead, tone_forward
│   │   ├── scratch.py         # ScratchUNet / ScratchEnhancer
│   │   ├── retinex.py         # RetinexUNet / RetinexEnhancer (additive residual)
│   │   └── factory.py         # build_base
│   ├── pipeline/              # script CLI từng bước
│   └── third_party/           # HVI-CIDNet gốc (MIT)
└── output/
    ├── images/                # 100 ảnh nộp
    ├── checkpoints/           # HVI + head + scratch
    ├── cache/                 # base_train, base_test
    ├── reports/               # eval + quality + guard log + theta
    └── figures/               # ảnh so sánh
```

| File / hàm | Việc gì | Được gọi từ |
|---|---|---|
| `src/dataset.py::list_pairs` | liệt kê cặp Low/Normal | notebook, pipeline, training |
| `src/dataset.py::split_train_val` | chia 7/8 train – 1/8 val | `train_head` |
| `src/dataset.py::CachedPairDataset` | load Low + base + GT | `train_head`, notebook |
| `src/metrics.py::compute_metrics` | 4 metric cho 1 ảnh | validate, evaluate |
| `src/metrics.py::evaluate_folder` | metric trung bình cả folder | notebook, `05_evaluate` |
| `src/losses.py::metric_loss` | `-z̄ + hinge + band` | `train_head` |
| `src/losses.py::quality_penalty` | phạt chất lượng | `train_head` |
| `src/training.py::train_head` | vòng train head | notebook, `02_train_head` |
| `src/training.py::validate_head` | validate full-res + safe gate | `train_head`, notebook |
| `src/training.py::train_scratch` | train backbone from-scratch | `10_train_scratch` |
| `src/guard.py::quality_guard` | blend về base khi vượt budget | `03_infer_test`, notebook |
| `src/models/refinement.py::RefinementHead` | kiến trúc head | train + infer |
| `src/models/hvi.py::HVIEnhancer` | wrapper HVI frozen | cache, notebook |
| `src/models/factory.py::build_base` | chọn hvi/scratch | cache |
| `src/pipeline/01_cache_base.py` | cache base | `run_all.sh`, notebook |
| `src/pipeline/03_infer_test.py` | infer + guard | `run_all.sh` |
| `src/pipeline/05_evaluate.py` | eval + báo cáo | `run_all.sh` |
| `src/pipeline/07_quality_report.py` | quality report | `run_all.sh` |

**Thứ tự đọc code gợi ý:**

1. `src/metrics.py`
2. `src/models/refinement.py`
3. `src/losses.py`
4. `src/training.py`
5. `src/guard.py`
6. `src/pipeline/03_infer_test.py`
7. `main.ipynb`

Các script ablation: `04_tto_test.py` (CMA-ES), `06_make_comparison.py`,
`08_report_table.py`, `09_cap_sweep.py`.

---

## 9. Notebook `main.ipynb`

| Cell | Nội dung |
|---:|---|
| 0 | Giới thiệu, bảng thời gian |
| 1–2 | Cấu hình, import, helper `show_panels` |
| 3–4 | Kiểm tra dữ liệu + metric Input khớp đề |
| 5–6 | Load HVI, cache Train/Test, xem 1 ảnh |
| 7–8 | **Train head 20 epoch**, log từng epoch |
| 9–10 | Biểu đồ loss / val z̄ / 4 metric / clip |
| 11–12 | Validate 2 checkpoint trên cùng 87 ảnh, chọn bản nộp |
| 13 | In thử ảnh từ head vừa train |
| 14–15 | Infer 100 ảnh test + guard → `output/images` |
| 16–17 | Bảng metric + z̄, ghi `eval_submission.json` |
| 18–19 | Quality 8-bit, ghi `quality_submission.json` |
| 20–21 | In panel **Input / Ours / Normal** |
| 22–23 | Lưu 6 figure 4 khung vào `output/figures/` |
| 24 | Nhánh from-scratch (markdown + CLI) |
| 25–26 | Tổng kết + kết quả cuối |

---

## 10. Hợp đồng dữ liệu

| Thành phần | Định dạng |
|---|---|
| `load_rgb` | `uint8`, RGB, `(H,W,3)` |
| `save_rgb` | nhận float `[0,1]` hoặc uint8; ghi PNG RGB |
| Model input | `float32`, RGB `[0,1]`, NCHW |
| Cache | PNG 8-bit, cùng tên file |
| Metric | uint8 RGB → L\* float / L\* 8-bit |
| Luma xử lý | Rec.601, không phải L\* |
| Clip / near | grayscale Rec.601 |
| Ảnh nộp | PNG 8-bit, `lowXXXXX.png` |

Lỗi thường gặp:

- Đọc bằng OpenCV ra **BGR** nhưng quên đổi sang RGB.
- Tính metric trên grayscale Rec.601 thay vì L\*.
- So sánh metric float với metric 8-bit.
- Lưu JPEG thay vì PNG → AG/E lệch.

---

## 11. Cấu hình & operating point

Notebook (`main.ipynb`, cell 2):

| Biến | Giá trị | Ý nghĩa |
|---|---|---|
| `TRAIN_HEAD` | `True` | Run All có train |
| `HEAD_EPOCHS` | `20` | số epoch demo |
| `HEAD_STAGE1` | `4` | epoch chỉ tái tạo |
| `HEAD_RAMP` | `2` | ramp metric weight |
| `HEAD_LR` | `5e-5` | LR |
| `HEAD_QUALITY` | `0.1` | quality penalty nhẹ |
| `USE_GUARD` | `True` | bật guard |
| `USE_FRESH_HEAD` | `False` | dùng checkpoint nộp |
| `RUN_SCRATCH` | `False` | không chạy from-scratch |
| `SEED` | `42` | tái lập |

Head defaults / operating point bản nộp:

```text
width          32
detail_max     4.5
gain_max       1.3
transfer_max   3.4
transfer_mode  shrink
shrink_tau     0.02
sharpen_floor  0.005
detail_kernel  3
detail_sat     0.12
```

Inference CLI (`03_infer_test.py`) mặc định đúng các giá trị trên và bật guard.

---

## 12. Chạy lại

### Notebook (khuyến nghị)

1. Mở **cả thư mục** `xla` trong VS Code.
2. Chọn interpreter `.venv/bin/python`.
3. Mở `main.ipynb` → kernel `.venv` → **Run All**.

Lần đầu ~12–15 phút (cache + train). Các lần sau đặt `TRAIN_HEAD = False` để bỏ
qua train, còn ~2–3 phút.

### CLI

```bash
# Bản nộp: cache test → infer + guard → eval + quality (~30 s)
bash src/pipeline/run_all.sh

# Train head trên cache (nhanh)
python src/pipeline/01_cache_base.py --split Train
python train.py head --epochs 20 --stage1 4 --ramp 2 --lr 5e-5 --out output/checkpoints/refinement_head_fresh.pth

# From-scratch (~16–18 phút)
python train.py scratch --epochs 32 --stage1 10 --ramp 4 \
    --output-mode gamma_res --local-scale 0.15 --exposure-weight 0 \
    --out output/checkpoints/scratch_base.pth
bash src/pipeline/run_scratch.sh

# Retinex + CNN (ablation, không dùng transformer)
python train.py retinex --width 16 --epochs 30 --stage1 10 \
    --crop 192 --val-every 5 --workers 0 \
    --out output/checkpoints/retinex_base.pth
# Tùy chọn: fine-tune base với phạt noise vùng phẳng
python train.py retinex --init output/checkpoints/retinex_base.pth \
    --noise-weight 4.0 --epochs 15 --lr 5e-5 --crop 256 \
    --out output/checkpoints/retinex_base_ft.pth
python src/pipeline/01_cache_base.py --kind retinex \
    --weights output/checkpoints/retinex_base.pth
# Head dùng lại của HVI (head train riêng trên base Retinex cho kết quả tệ hơn)
python src/pipeline/12_tune_retinex.py --cache output/cache/retinex_train \
    --checkpoint output/checkpoints/refinement_head.pth \
    --details 2.5 --gains 1.30 --transfers 2.8 --base-denoise 4 \
    --post-gammas 1.15 --post-contrasts 1.55 --post-clahes 2.5 --post-clahe-tiles 8
bash src/pipeline/run_retinex.sh
```

**Retinex ablation — số đo trên 87 ảnh validation** (target CI 0.2085, AG 0.1052):

| Cấu hình | MLI | CI | E | AG | z̄ | noise |
|---|---:|---:|---:|---:|---:|---:|
| base-denoise 4, pg 1.15, tile 8, CLAHE 2.5 | 0.412 | 0.2140 | 7.367 | 0.1184 | **+2.194** | 0.0284 |
| base-denoise 4, pg 1.33, tile 8, CLAHE 1.5 | 0.356 | 0.2115 | 7.282 | 0.1144 | +1.778 | 0.0280 |
| không denoise, tile 32, CLAHE 0.8 | 0.388 | 0.2281 | 7.387 | 0.1749 | +2.591 | 0.0364 |

**Test (một lần, không tune):** MLI 0.4411, CI 0.2289, E 7.3169, **AG 0.0860**,
z̄ +2.1421 → vượt 3/4 metric, **trượt AG** (0.0860 < 0.1052).

Base Retinex 16-wide có noise vùng phẳng ~0.015 (HVI ~0.0035); 25/87 ảnh tối có
noise > 0.04 sau post-render khi không denoise base. Guard kéo 83/87 ảnh val và
90/100 ảnh Test về base để chặn crushed-black/halo, làm mất high-frequency
energy — đúng thứ AG thưởng. Nhánh này **không đạt chất lượng ảnh của bản nộp
HVI**, nên chỉ là ablation.

---

## 13. Kết quả & biên an toàn

| Metric | Ours | Mốc | Biên | z |
|---|---:|---:|---:|---:|
| MLI | 0.4158 | 0.3317 | +25.3% | +3.49 |
| CI | 0.2099 | 0.2085 | **+0.7%** | +1.34 |
| E | 7.4281 | 7.2184 | +2.9% | +2.27 |
| AG | 0.1087 | 0.1052 | **+3.3%** | +1.54 |
| **z̄** | **+2.1602** | +1.4479 | +49% | |

Chất lượng 8-bit (trung bình 100 ảnh):

| Chỉ số | Giá trị | Ngưỡng |
|---|---:|---:|
| clipped | 0.69% | ≤ 2% |
| near-clip | 1.82% | ≤ 8% |
| flat noise | 0.0089 | ≤ max(0.030, 2.5×base) |
| halo | 0.1042 | ≤ max(0.16, 2.2×base) |
| colour shift | 0.0054 | ≤ 0.030 |

Guard chỉnh **15/100** ảnh. Kiểm tra tính toàn vẹn bộ ảnh nộp:

```bash
md5 -q output/images/*.png | md5   # 0edc98540743fe111e55c6675174e868
```

### Điểm yếu đã biết

- **CI sát mốc**: chỉ +0.0014; thay đổi nhỏ về rounding/encoding có thể mất 4/4.
- **AG sát mốc** và đạt bằng tăng detail: AG gấp ~2.7× GT, MLI cao hơn GT ~4%.
  Ảnh có thể bị coi là quá sáng/nét nếu chấm cảm quan.
- **Per-image quality**: noise của `low00728/726/727` ~0.041 > 0.030; clip
  `low00722` 1.99% sát 2%; near `low00718` 7.66% sát 8%.
- **Phụ thuộc pretrained HVI**: nếu thể lệ cấm, fallback from-scratch chỉ 3/4
  (`z̄ +2.378`, AG 0.0906 < 0.1052).
- **Validation nhiễu**: checkpoint gốc ghi `val_z 2.172` nhưng tính lại `1.671`;
  head demo 20 epoch đạt `1.684` > `1.671` nhưng không được chọn.
- **Metric đều “càng cao càng tốt”**: dễ bị exploit bằng tăng sáng/contrast/nét;
  band loss và guard là hàng rào duy nhất.
- **Case lỗi**: `low00746.png` (lưới bóng rổ) bị aliasing, guard chỉ kéo halo từ
  0.1411 → 0.1380.

---

## 14. Checklist trước khi nộp

- [ ] `output/images/` có đúng **100** file `lowXXXXX.png`.
- [ ] `md5 -q output/images/*.png | md5` = `0edc98540743fe111e55c6675174e868`.
- [ ] `output/reports/eval_submission.json` có `4/4: true`, z̄ `+2.1602`.
- [ ] `output/reports/quality_submission.json` đủ clip/near/noise/halo/color.
- [ ] Không có ảnh nào bị train/chọn từ test.
- [ ] Đã xác nhận quyền dùng checkpoint HVI pretrained.
- [ ] `main.ipynb` chạy sạch từ đầu đến cuối (Run All).
- [ ] `requirements.txt` khớp môi trường `.venv`.

---

## 15. Troubleshooting

| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `ModuleNotFoundError: matplotlib` | `pip install -r requirements.txt` trong `.venv` |
| Notebook không thấy kernel | Select Kernel → `.venv`; hoặc `python -m ipykernel install --user --name xla` |
| `MPS` lỗi / chậm | Thêm `--device cpu` cho CLI, hoặc giảm `batch`/`crop` |
| Cache cũ / lệch metric | Xoá `output/cache/base_train` + `base_test`, chạy lại `01_cache_base.py` |
| Metric không khớp đề | Kiểm tra L\* CIELAB, PNG 8-bit, RGB không phải BGR |
| Notebook báo val z̄ khác metadata | Số trong checkpoint là từ lần train gốc; bảng trong notebook tính lại bằng code hiện tại |
| Train quá lâu | Đặt `TRAIN_HEAD = False`, hoặc giảm `HEAD_EPOCHS` |
| Hết RAM | Giảm `batch` xuống 4, `crop` 192, `workers=0` |
| Guard chỉnh quá nhiều ảnh | Kiểm tra lại base cache; guard chỉ nên chỉnh ~10–20% |

---

## 16. Glossary

| Thuật ngữ | Nghĩa |
|---|---|
| **base / I_base** | output của HVI-CIDNet, đầu vào cho head |
| **head** | RefinementHead, 1.44M tham số |
| **cache** | output HVI đã lưu PNG 8-bit để train/infer nhanh |
| **guard** | blend per-image về base khi vượt budget chất lượng |
| **safe gate** | điều kiện MLI/clip/AG để được lưu checkpoint |
| **band loss** | phạt metric vượt ngưỡng trên, chống “mua điểm” |
| **hinge** | phạt metric chưa vượt baseline |
| **z̄** | trung bình z-score của 4 metric so với 5 baseline |
| **TTO** | test-time optimisation bằng CMA-ES (ablation, không dùng) |
| **straight-through** | forward dùng projection, backward coi như identity |
| **L\*** | kênh sáng CIELAB, metric chấm trên kênh này |
| **luma** | Rec.601, dùng cho xử lý chi tiết/tone |
| **MPS** | backend GPU của Apple Silicon |

---

*Nếu code thay đổi, chỉ cần cập nhật tên hàm/đường dẫn trong mục 8; các con số
kết quả nằm ở mục 13 và `output/reports/`.*

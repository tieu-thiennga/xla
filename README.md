# HVI-MAR — Low-light Image Enhancement (LOL-v2-real)

**HVI-CIDNet** (đóng băng) → **Metric-Aware Refinement head** → **Quality guard per-image**.

Mục tiêu: vượt đồng thời 4 metric của đề (MLI, CI, E, AG) và mốc AWF
(`z̄ = 1.4479`) trên 100 ảnh test LOL-v2-real, chạy được trên MacBook M1 Pro 16 GB.

Giải thích thuật toán, luồng code và nguyên lý xử lý: [`CHEATSHEET.md`](CHEATSHEET.md).

---

## Kết quả

100 ảnh test, metric tính trên kênh **L\* của CIELAB**. `4/4` = vượt cả 4 mốc
best-per-column (MLI 0.3317, CI 0.2085, E 7.2184, AG 0.1052).

| Phương pháp | MLI | CI | E | AG | z̄ | 4/4 |
|---|---:|---:|---:|---:|---:|:---:|
| Input | 0.0500 | 0.0443 | 4.5533 | 0.0129 | −3.63 | |
| GT (Normal) | 0.3984 | 0.1512 | 6.9689 | 0.0402 | +0.87 | |
| HVI-CIDNet (best PSNR, α=0.8) | 0.3905 | 0.1378 | 6.8826 | 0.0329 | +0.63 | |
| AWF (mốc) | 0.3317 | 0.1963 | 7.2184 | 0.1052 | +1.4479 | |
| **HVI-MAR (bản nộp)** | **0.4158** | **0.2099** | **7.4281** | **0.1087** | **+2.160** | ✅ |
| From-scratch + head (fallback) | 0.4556 | 0.2174 | 7.5630 | 0.0906 | +2.378 | 3/4 |

Bản nộp bài: `output/images/` (100 PNG, giữ tên `lowXXXXX.png`).

Chất lượng 8-bit của bản nộp:

| Chỉ số | Giá trị | Ngưỡng |
|---|---:|---:|
| clipped pixels | 0.69% | ≤ 2% |
| near-clip | 1.82% | ≤ 8% |
| flat-region noise | 0.0089 | ≤ max(0.030, 2.5×base) |
| halo | 0.1042 | ≤ max(0.16, 2.2×base) |
| color shift | 0.0054 | ≤ 0.030 |

Guard chỉ chỉnh **15/100** ảnh; 85 ảnh giữ nguyên output của head.

**Nhánh from-scratch (không pretrained):** U-Net 4 mức width 32 (~4.5M), train
32 epoch trên 689 ảnh Train, dùng đúng head + guard. Đạt z̄ **+2.378** nhưng
**AG 0.0906 < 0.1052** nên chỉ 3/4 → không dùng làm bản nộp, giữ làm phương án
dự phòng nếu thể lệ cấm pretrained. Chất lượng: clip 0.38%, noise 0.0235,
halo 0.0397, color 0.0066; guard chỉnh 25/100 ảnh.

---

## Chạy nhanh (VS Code / M1 Pro)

1. Mở **cả thư mục** `xla` trong VS Code.
2. `Cmd+Shift+P` → **Python: Select Interpreter** → `.venv/bin/python`.
3. Mở `main.ipynb` → **Select Kernel** → `.venv` → **Run All**.

`Run All` chạy đúng quy trình của bài nộp: kiểm tra dữ liệu → cache HVI →
**train refinement head (log từng epoch, ~8–10 phút)** → so sánh với checkpoint
gốc trên validation → infer 100 ảnh test + guard → bảng metric/quality → in ảnh
**Input / Ours / Normal**. Lần đầu mất khoảng **12–15 phút**; các lần sau đặt
`TRAIN_HEAD = False` ở mục 0 để bỏ qua training và dùng checkpoint có sẵn.

Hoặc chạy CLI (dùng checkpoint có sẵn, không train):

```bash
bash src/pipeline/run_all.sh
```

---

## Cấu trúc project

```
xla/
├── main.ipynb                    # data → train → eval → demo ảnh
├── CHEATSHEET.md                 # thuật toán, luồng code, nguyên lý xử lý
├── assets/
│   └── head_architecture.svg     # sơ đồ kiến trúc RefinementHead
├── train.py                      # CLI train: head | scratch
├── README.md
├── requirements.txt
├── data/
│   └── LOL-v2/Real_captured/{Train,Test}/{Low,Normal}
├── src/
│   ├── dataset.py                # đọc cặp ảnh + cache loader
│   ├── losses.py                 # reconstruction / metric / quality losses
│   ├── metrics.py                # MLI, CI, E, AG, z-score
│   ├── training.py               # vòng train head + backbone (notebook & CLI dùng chung)
│   ├── render.py                 # tone / CLAHE / unsharp (TTO)
│   ├── guard.py                  # quality guard per-image
│   ├── tto.py                    # CMA-ES TTO (ablation)
│   ├── utils.py
│   ├── models/
│   │   ├── hvi.py                # HVI-CIDNet wrapper (đóng băng)
│   │   ├── refinement.py         # RefinementHead (bản nộp)
│   │   ├── scratch.py            # U-Net from-scratch
│   │   └── factory.py            # build_base("hvi" | "scratch")
│   ├── pipeline/                 # script CLI nội bộ (cache/infer/eval/...)
│   └── third_party/HVI-CIDNet/   # code gốc MIT: net/ + LICENSE
└── output/
    ├── checkpoints/              # HVI + head + scratch
    ├── images/                   # ★ 100 ảnh nộp bài
    ├── cache/                    # base_test + base_train cho head (tự sinh)
    ├── reports/                  # eval + quality (.json)
    └── figures/                  # ảnh so sánh Input/Ours/Normal
```

Các thư mục sinh tự động (`.venv`, `output/cache`, `__pycache__`) được ẩn trong
VS Code qua `.vscode/settings.json`.

---

## Pipeline

```
Ảnh tối → HVI-CIDNet (frozen, α=0.8) → I_base
        → Refinement head (1.44M params)
        → Quality guard (chỉ blend về I_base khi vượt budget)
        → PNG 8-bit
```

**Refinement head** nhận `I_base`, ảnh tối và luma ảnh tối; dự đoán:

- residual màu ±0.06,
- detail map (0…4.5),
- local-contrast gain (0.5…1.3),
- detail-transfer map (0…3.4) từ high-frequency của ảnh tối,
- 5 tham số tone toàn cục biên hẹp.

Các chốt giữ chất lượng:

- **Soft-shrink theo noise floor**: chỉ chuyển high-frequency lớn hơn sàn nhiễu,
  không biến noise cảm biến thành texture giả.
- **Mean-preserving contrast**: tăng CI quanh trung bình luma từng ảnh, không
  kéo cả ảnh sáng lên.
- **Highlight roll-off + exposure safety**: nén highlight bằng `tanh`, kẹp mean
  vào vùng an toàn, chống cháy trắng.
- **Metric-aware loss có band**: tối ưu z̄ nhưng chặn trên MLI/CI/E/AG để không
  “mua điểm” bằng ảnh quá sáng.
- **Quality guard**: clip / near-clip / noise / halo / color / MLI; chỉ can thiệp
  ảnh thật sự vượt ngưỡng.

TTO CMA-ES vẫn còn trong repo nhưng **không dùng cho bản nộp**: trên subset 10
ảnh nó làm giảm z̄ (2.385 → 2.276), nên chỉ giữ làm ablation.

---

## Train

Notebook (mục 3) gọi `src.training.train_head` — cùng code với CLI — nên tiến
trình in ra là training thật, không phải log giả. Mặc định notebook chạy
20 epoch (`stage1=4`, `ramp=2`, `lr=5e-5`) và lưu
`output/checkpoints/refinement_head_fresh.pth`; sau đó so **val z̄** với
checkpoint gốc trên cùng 87 ảnh validation. Bản nộp vẫn dùng
`refinement_head.pth` (`USE_FRESH_HEAD=False`) vì đây là checkpoint train đủ
schedule; head 20 epoch chỉ để minh hoạ quy trình.

```bash
# Refinement head trên cache HVI (nhanh, ~25–30 s/epoch trên M1 Pro)
python src/pipeline/01_cache_base.py          # tạo cache Train + Test
python train.py head --help

# Backbone from-scratch (không pretrained, ~16–18 phút)
python train.py scratch --help

# Ví dụ tái lập backbone from-scratch
python train.py scratch --epochs 32 --stage1 10 --ramp 4 \
    --output-mode gamma_res --local-scale 0.15 --exposure-weight 0 \
    --out output/checkpoints/scratch_base.pth
```

Sau khi có backbone from-scratch, chạy toàn bộ nhánh:

```bash
bash src/pipeline/run_scratch.sh
```

Head được chọn theo z̄ trên **87 ảnh validation** (held-out từ Train), có cổng
an toàn `MLI ≤ 0.44`, `clip ≤ 1.5%`, `AG ≤ 2.8× AG_GT`; test không tham gia
train hay chọn operating point.

---

## Metric

- **MLI** = trung bình L\* trong [0,1].
- **CI** = độ lệch chuẩn population của L\*.
- **E** = entropy Shannon cơ số 2 trên histogram 256 mức của L\*.
- **AG** = trung bình gradient magnitude của L\* (forward differences).

Z-score so với 5 baseline (CLAHE, AGCWD, RRM, SDD, AWF), population SD:

```
MLI: μ=0.25346, σ=0.04648
CI : μ=0.14870, σ=0.04552
E  : μ=6.67920, σ=0.33039
AG : μ=0.05878, σ=0.03247
```

---

## Lưu ý

- **Pretrained HVI**: checkpoint `best_PSNR` do tác giả HVI-CIDNet train trên split
  Train chính thức của LOL-v2-real; nhóm chỉ dùng làm backbone đóng băng, không
  train trên 100 ảnh test. Nếu thể lệ cấm pretrained, dùng nhánh from-scratch ở
  trên (3/4, z̄ +2.378).
- **Hạn chế**: `low00746.png` (lưới bóng rổ mảnh) bị alias ở 600×400; guard đã kéo
  halo về 0.138 nhưng không thể khôi phục cấu trúc mảnh như GT.
- **License**: code HVI-CIDNet giữ MIT trong `src/third_party/`; phần `src/` và
  `train.py` do nhóm phát triển.

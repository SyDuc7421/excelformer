# ExcelFormer (KDD'24) — Thực nghiệm tái lập

## 0. File

| File | Vai trò |
|---|---|
| `excelformer_repro.py` | **Nguồn duy nhất** của code thực nghiệm. Cell đánh dấu `# %%`, gắn tag `cpu` / `gpu` |
| `build_notebooks.py` | Sinh 2 notebook từ `excelformer_repro.py`: `python build_notebooks.py` |
| `excelformer_cpu.ipynb` | Notebook **CPU**: GBDT (XGBoost, CatBoost) cho Exp 1 |
| `excelformer_gpu.ipynb` | Notebook **GPU** (Colab T4): Exp 1 phần neural (ExcelFormer, MLP, FT-Transformer), Exp 2a, 2b, rank report (Exp 3) |
| `excelformer_cpu_test.ipynb`, `excelformer_gpu_test.ipynb` | Bản test của 2 notebook trên: chạy toàn bộ thực nghiệm trên subset nhỏ (xem mục 7) |
| `excelformer_repro_v1.ipynb` | Notebook lần chạy đầu (code trước khi căn theo repo gốc), chỉ để tham khảo |
| `bin/`, `lib/`, `run_*.py`, `tune_*.py`, `run_experiment/` | Repo gốc của tác giả (github.com/whatashot/excelformer, commit `17f7052`), chỉ để đối chiếu |

Sửa code thì sửa `excelformer_repro.py` rồi chạy lại `build_notebooks.py`, không sửa trực tiếp file `.ipynb`.

Cả 2 notebook ghi CSV vào cùng `RESULTS_DIR` (Colab: `/content/drive/MyDrive/excelformer_repro/`;
local: biến môi trường `EXCEL_RESULTS_DIR`). Rank report trong notebook GPU gộp CSV của cả hai.
Không chạy cùng một thực nghiệm ở 2 phiên song song (CSV ghi nối tiếp, không khoá file).

## 1. Thiết lập chung

### Dữ liệu
- Nguồn: split có sẵn của tác giả trên HuggingFace `jyansir/excelformer`.
  Train/val/test cố định, feature số đã quantile-normalize, target regression đã chuẩn hoá.
- **Small**: 18/96 dataset (9 binclass, 9 regression, chọn tay), gồm 6 dataset của Table 6.
  - Binclass: Breast Cancer Coimbra, Pima-Indians-Diabetes, Campus Recruitment, Analytics Vidhya Loan Prediction,
    Heart failure clinical records, hungarian, Early stage diabetes risk prediction, Climate Model Simulation Crashes,
    Startup Success Prediction.
  - Regression: cpu, fruitfly, yacht_hydrodynamics, boston, bodyfat, no2, pm10, auto_price, forest_fires.
  - 12/18 dataset có cột categorical; 6 dataset chỉ có cột số: Pima, Breast Cancer, bodyfat, no2, pm10, yacht.
- **Large**: 5 dataset của Table 7: eye, california, house, jannis, higgs-small (**tạm hoãn**, `RUN_LARGE = False`).

### Tiền xử lý (giống `run_default_config_excel.py --catenc`)
- Cột categorical: CatBoostEncoder fit trên train (cả multiclass, dùng nhãn số), đặt trước cột số, không scale thêm.
- Sắp toàn bộ feature theo mutual information với target (giảm dần) → mask SPA là ma trận tam giác.
- Importance cho Feat-Mix = MI chuẩn hoá (tổng = 1).
- GBDT dùng cùng ma trận feature.

### Thước đo (cao hơn = tốt hơn)
| Task | Metric |
|---|---|
| binclass | AUC |
| multiclass | Accuracy |
| regression | −RMSE |

### Seed
- Mỗi cặp (dataset, mô hình) chạy nhiều seed rồi lấy trung bình: small **5 seed** (0–4), large **3 seed**.
- Split cố định; seed chỉ đổi khởi tạo, thứ tự batch, mẫu trộn, dropout, random state của GBDT.
- GBDT tune: Optuna riêng cho từng seed. MLP/FTT tune: một lần mỗi dataset (seed 0), dùng lại cho 5 seed.
- Bảng tổng hợp: trung bình điểm test qua seed (`test`) và độ lệch chuẩn (`sd`).

### ExcelFormer (căn theo `bin/excel_former.py` + `run_default_config_excel.py`)
- 3 layer, d = 256, 32 head, attention dropout 0.3, FFN/residual dropout 0.
- Tokenizer `(W1 x + b1) ⊙ tanh(W2 x + b2)`; FFN `a ⊙ tanh(b)` với `[a, b] = Linear(d → 2d)`.
- Pre-norm, layer đầu không có LayerNorm trước attention.
- IAI: W_q, W_k, W_v và FFN khởi tạo Kaiming × 0.01; W_out Kaiming thường; bias = 0.
- Head: `Linear(f → 1)` → LayerNorm → PReLU → `Linear(d → C)`.
- AdamW lr 1e-4, wd 0; **10 epoch warm-up tuyến tính rồi cosine** (T_max = 490).
- **Batch size theo số feature**: ≤ 32 → 512, ≤ 100 → 128, ≤ 1000 → 32, còn lại 16
  (large dùng batch size của FT-Transformer: eye 128, california/house 256, higgs-small/jannis 512).
  Toàn bộ 18 dataset small có ≤ 32 feature nên batch = 512 (thường cả tập train là 1 batch).
- Tối đa 500 epoch, early stopping patience 32 theo val (repo gốc mặc định 200, paper và `tune_only_mix.py` dùng 32).
- Feat-Mix / Hid-Mix: mỗi mẫu một tỉ lệ r ~ Beta(0.5, 0.5), mask ngẫu nhiên từng phần tử; Hid-Mix nhãn trộn theo r.
  Mixup: một λ cho cả batch. Regression trộn target, classification trộn loss.

### GBDT
- XGBoost / CatBoost, **luôn chạy CPU**, **4096 cây**, early stopping 50 vòng trên val; CatBoost thêm `od_pval = 0.001`
  (paper Table 9, 10).
- `(d)` = tham số mặc định. `(t)` = Optuna **50 trial** tối ưu điểm val (paper dùng 500; 50 là mức paper dùng ở Table 7).
- Không gian tune theo paper Table 9, 10; XGBoost gamma / lambda / alpha lấy trong {0, LogUniform[1e-8, 1e2]}.

## 2. Các thành phần của ExcelFormer (có công tắc bật/tắt)

| Thành phần | Ý nghĩa | Khi tắt |
|---|---|---|
| SPA | Feature quan trọng hơn không nhận thông tin từ feature kém quan trọng hơn | Attention đầy đủ |
| IAI | W_q, W_k, W_v, FFN khởi tạo nhỏ (× 0.01) | Khởi tạo Kaiming thường |
| GLU | Tokenizer và FFN dạng gated tanh | Tokenizer tuyến tính + ReLU MLP (kiểu FT-Transformer) |
| Feat-Mix | Trộn feature giữa 2 mẫu, nhãn trộn theo tổng importance của feature được giữ | — |
| Hid-Mix | Trộn một phần chiều embedding giữa 2 mẫu | — |

## 3. Các thực nghiệm

### Exp 1 — So sánh chính (Table 1 / Table 2)
**Câu hỏi:** ExcelFormer mặc định có thắng GBDT và DNN (MLP, FT-Transformer) đã tune không?

Bảng rank Exp 1 gồm **9 mô hình**:

| Nhóm | Mô hình | Notebook | CSV |
|---|---|---|---|
| GBDT | XGBoost (d), XGBoost (t), CatBoost (d), CatBoost (t) | CPU | `exp1_gbdt_small.csv` |
| ExcelFormer | No-DA (d), Feat-Mix (d), Hid-Mix (d) | GPU | `exp1_nn_small.csv` |
| DNN baseline | MLP (t), FT-Transformer (t) — chi tiết bên dưới | GPU | `exp1_nn_small.csv` |

Phần neural (ExcelFormer + MLP + FTT) chạy trong **một cell** của notebook GPU, cùng dataset và seed
(trước đây MLP/FTT tách thành "Exp 4"; đã gộp vào Exp 1).

- Small: 18 dataset × 5 seed × 9 mô hình = **810 lần chạy** (360 GBDT + 270 ExcelFormer + 180 MLP/FTT).
- Large: `exp1_gbdt_large.csv`, `exp1_nn_large.csv`, cùng 9 mô hình (**tạm hoãn**).
- Paper Table 1 (small, rank trong 12 mô hình, theo từng setting của ExcelFormer): Hid-Mix (d) 3.62,
  Feat-Mix (d) 3.91, FTT (t) 3.84–5.22, XGBoost (t) 4.20–4.34, CatBoost (t) 4.57–4.66, MLP (t) 4.34–6.60.
  Table 2 (large): Hid-Mix (d) 4.76.

#### DNN baseline trong Exp 1: MLP (t), FT-Transformer (t) — GPU
Hai mô hình DNN mà paper Table 1 dùng làm baseline.

| Mô hình | Kiến trúc | Không gian tune (Gorishniy et al. 2021) |
|---|---|---|
| MLP (t) | `n_layers` × (Linear → ReLU → Dropout) → Linear | n_layers 1–8, d 64–512, dropout 0–0.5, lr 1e-5–1e-2, wd 1e-6–1e-3 |
| FT-Transformer (t) | Tokenizer tuyến tính có bias + token [CLS]; pre-norm (layer đầu không LayerNorm trước attention); FFN ReGLU; head LayerNorm → ReLU → Linear trên [CLS] | n_layers 1–4, d 64–512 (bước 8), 8 head, attention dropout 0–0.5, FFN factor 2/3–8/3, FFN dropout 0–0.5, residual dropout 0–0.2, lr 1e-5–1e-3, wd 1e-6–1e-3 |

- FT-Transformer khớp `bin/ft_transformer.py` của repo gốc. Exp 2b dùng cùng lớp này nhưng với cấu hình mặc định
  (không tune) làm backbone của Table 5.
- Tune: Optuna TPE, `DNN_TUNE_TRIALS` = 50 trial mỗi dataset như paper, trên val, một lần với seed 0
  (patience 16 khi tune). Tham số tốt nhất lưu ở `dnn_params.json`, dùng lại cho cả 5 seed (patience 32).
- Huấn luyện: AdamW, cùng batch size, số epoch tối đa và early stopping như ExcelFormer; lr cố định (không warm-up).
- 18 × 5 × 2 = 180 trong 810 lần chạy của Exp 1. Thời gian tune cộng vào lần chạy seed 0 của mỗi dataset.

### Exp 2a — Ablation kiến trúc (Table 4, không augmentation) — GPU
| Biến thể | Rank paper |
|---|---|
| baseline (tắt hết) | 4.31 |
| +IAI | 3.87 |
| +SPA | 3.73 |
| +GLU | 3.71 |
| +SPA+IAI | 2.45 |
| +SPA+IAI+GLU (ExcelFormer) | 2.31 |

18 × 5 × 6 = **540 lần chạy** → `exp2a_ablation_arch.csv`.

### Exp 2b — So sánh augmentation (Table 5) — GPU
| Augmentation | Rank paper (FTT) | Rank paper (ExcelFormer) |
|---|---|---|
| Không (N/A) | 3.28 | 3.68 |
| Mixup | 3.80 | 3.46 |
| CutMix | 2.91 | 2.88 |
| Feat-Mix | 2.50 | 2.38 |
| Hid-Mix | 2.24 | 2.36 |

Backbone như paper:
- **FT-Transformer thật** (cùng lớp với FTT (t) của Exp 1) với cấu hình mặc định của Gorishniy et al. 2021:
  3 layer, d = 192, 8 head, attention dropout 0.2, FFN factor 4/3, FFN dropout 0.1, lr 1e-4, wd 1e-5.
  Hid-Mix áp vào token feature (trước token [CLS]); Feat-Mix / CutMix / Mixup áp vào input.
- ExcelFormer với cấu hình mặc định.

Rank tính riêng cho từng backbone. CutMix = Feat-Mix với importance đều (repo gốc không có CutMix).
18 × 5 × 10 = **900 lần chạy** → `exp2b_ablation_da.csv`.

### Exp 3 — Báo cáo rank (không train) — GPU
1. Gộp CSV của 2 notebook.
2. Mỗi dataset: trung bình điểm test qua seed; xếp hạng mô hình (1 = tốt nhất, hoà lấy trung bình).
3. Trung bình ± độ lệch chuẩn của rank qua các dataset; chỉ tính dataset mà mọi mô hình đều chạy xong.

Đầu ra: `rank_report.txt`, `exp1_small_per_dataset.csv`.

## 4. Lần chạy đầu (v1) và cách dùng lại

Lần chạy đầu (2026-12-01, notebook `excelformer_repro_v1.ipynb`) dùng code chưa căn theo repo gốc: lr cố định,
batch size theo số mẫu, head / LayerNorm / IAI / Feat-Mix / Hid-Mix khác, categorical có quantile transform,
XGBoost chạy GPU. Kết quả ở `exp1_main_small.csv`.

Khi chạy notebook mới, `migrate_v1()` (trong cell Load data) tự:
- Chép dòng GBDT của **6 dataset không có cột categorical** sang `exp1_gbdt_small.csv` (input không đổi;
  XGBoost v1 chạy GPU nên có thể lệch rất nhỏ so với CPU).
- Đổi tên file cũ thành `v1_exp1_main_small.csv` để tham khảo. Dòng ExcelFormer v1 không dùng lại.

Chỉ chạy notebook mới **sau khi** notebook v1 trên Colab đã dừng.

## 5. Thứ tự chạy và khối lượng

| Bước | Notebook | Thực nghiệm | Số lần chạy | Ước lượng |
|---|---|---|---|---|
| 1 | GPU | Exp 1 — ExcelFormer + MLP + FTT | 450 + tune MLP/FTT | ~3–4 giờ |
| 2 | GPU | Exp 2a | 540 | ~1–2 giờ |
| 3 | GPU | Exp 2b | 900 | ~2–3 giờ |
| song song | CPU | Exp 1 — GBDT | ~360 (12 dataset có categorical + phần còn thiếu) | vài giờ trên CPU |
| cuối | GPU | Exp 3 — rank report | — | < 1 phút |
| — | cả hai | Exp 1 large | 105 | **tạm hoãn** |

Ước lượng GPU dựa trên lần chạy v1; batch 512 làm số bước mỗi epoch ít hơn nên có thể nhanh hơn.

## 6. Khác biệt với paper (cần nêu khi viết báo cáo)
- Ít dataset: 18/96 small (chọn tay, có thể bias), large tạm hoãn → so **thứ tự**, không so giá trị rank.
- GBDT tune 50 trial thay vì 500 → có lợi cho ExcelFormer.
- Paper xếp hạng ~12 mô hình, ở đây 9.
- Không chạy ExcelFormer (t) (Mix Tuned / Fully Tuned).
- MLP/FTT tune một lần mỗi dataset (seed 0) thay vì mỗi seed.
- Seed 0–4 thay vì 42, 20, 31, 53, 64 của repo gốc.

## 7. Notebook test (chạy trước khi chạy thật)

`excelformer_cpu_test.ipynb` và `excelformer_gpu_test.ipynb` là bản sao của 2 notebook thật, thêm một cell
(tag `test`) sau Config để chạy **toàn bộ thực nghiệm** trên subset rất nhỏ, nhằm bắt bug trước khi chạy thật:

| Thiết lập | Giá trị test |
|---|---|
| Small | Campus Recruitment (binclass, có categorical), cpu (regression, có categorical), yacht_hydrodynamics (regression, chỉ cột số) |
| Large | eye (multiclass), california (regression) — bật `RUN_LARGE` |
| Seed | 1 (seed 0) |
| Epoch tối đa | 3 |
| Optuna trial | 3 (GBDT và MLP/FTT) |
| Thư mục kết quả | `RESULTS_DIR` + `_test`, xoá sạch mỗi lần chạy |

Thứ tự: chạy `excelformer_cpu_test` và `excelformer_gpu_test`, không có lỗi / `FAILED` thì mới chạy 2 notebook thật.


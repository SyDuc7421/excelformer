# ExcelFormer (KDD'24) — Thực nghiệm tái lập

## 0. File

| File | Vai trò |
|---|---|
| `excelformer_repro.py` | **Nguồn duy nhất** của code thực nghiệm. Cell đánh dấu `# %%`, gắn tag `cpu` / `gpu` |
| `build_notebooks.py` | Sinh 2 notebook từ `excelformer_repro.py`: `python build_notebooks.py` |
| `excelformer_cpu.ipynb` | Notebook **CPU**: GBDT (XGBoost, CatBoost) cho Exp 1 |
| `excelformer_gpu.ipynb` | Notebook **GPU** (Colab T4): Exp 1 phần neural (ExcelFormer, MLP, FT-Transformer), Exp 2a, 2b, rank report (Exp 3) |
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
- Tối đa 500 epoch, early stopping **patience 200** theo val: mặc định của `run_default_config_excel.py`, script mà
  `run_default_config.sh` dùng cho setting (d). Paper ghi "early stopping with a patience of 32 for ExcelFormer";
  trong repo, 32 chỉ xuất hiện ở script tune (`tune_only_mix.py`, `tune_fully_after_mix_tune.py`). Dataset small vừa 1 batch ⇒ 1 bước gradient / epoch; với patience 32 ExcelFormer
  dừng ở epoch ~60 (≈ 30 bước, ~2 giây), chưa train xong. Lần chạy đầu (patience 32) giữ ở `*_p32.csv`.
  Exp 2a / 2b dùng patience 32 như paper (`ABL_PATIENCE`), cho cả backbone FTT của Exp 2b.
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
| GLU | FFN dạng gated tanh: Linear(d→2d), a·tanh(b) | FFN thường Linear(d→d) → ReLU → Linear(d→d) (cùng số tham số, paper Eq. 4). Tokenizer GLU giữ nguyên ở mọi dòng bảng 4, vì paper chỉ thay attention + FFN |
| Feat-Mix | Trộn feature giữa 2 mẫu, nhãn trộn theo tổng importance của feature được giữ | — |
| Hid-Mix | Trộn một phần chiều embedding giữa 2 mẫu | — |

## 3. Các thực nghiệm

### 3.0 Tổng quan: dataset, cấu hình, augmentation của từng thực nghiệm

**Dataset:** Exp 1a, 2a, 2b dùng **cùng 48 dataset small** (18 chọn tay + 30 ngẫu nhiên), cùng split cố định của
tác giả, cùng 5 seed (lần chạy cũ của Exp 2 dùng 18 dataset, giữ để so sánh). Large (Exp 1b, Table 2) tạm hoãn.

**(d) và (t) là nói về siêu tham số, không phải dataset:**
- `(d)` = cấu hình mặc định, không tune: mọi biến thể ExcelFormer, XGBoost (d), CatBoost (d), backbone FTT của Exp 2b.
- `(t)` = tune bằng Optuna trên val: XGBoost (t), CatBoost (t), MLP (t), FTT (t), DCN v2 (t), AutoInt (t),
  SAINT (t), ExcelFormer No-DA (t).
- TransTab (d), XTab (d): mô hình pretrained, cấu hình mặc định, fine-tune trên từng dataset.
- Không chạy ExcelFormer Mix Tuned / Fully Tuned.

**Data augmentation (DA) chỉ áp cho mô hình neural, và chỉ ở những dòng ghi rõ tên DA:**

| Thực nghiệm | Mô hình | DA |
|---|---|---|
| Exp 1a | ExcelFormer No-DA (t), No-DA (d) / Feat-Mix (d) / Hid-Mix (d) | không / Feat-Mix / Hid-Mix (mỗi bản là một cột Table 1) |
| Exp 1a | MLP, FTT, DCN v2, AutoInt, SAINT (t), TransTab, XTab (d) | **không** |
| Exp 1a | XGBoost, CatBoost (d, t) | **không** (GBDT không trộn mẫu) |
| Exp 2a | 6 biến thể kiến trúc ExcelFormer | **không** (paper Table 4: "No data augmentation") |
| Exp 2b | FTT mặc định và ExcelFormer mặc định | lần lượt 5 kiểu: N/A, Mixup, CutMix, Feat-Mix, Hid-Mix (cả 2 backbone) |

- Khi bật, DA áp cho **mọi batch huấn luyện** (không có xác suất bỏ qua), Beta(0.5, 0.5); val/test không trộn.
- Feat-Mix và Hid-Mix là đóng góp của paper; Mixup và CutMix chỉ xuất hiện ở Exp 2b để so sánh.

| Thực nghiệm | Dataset | Mô hình | Seed | Lần chạy | CSV |
|---|---|---|---|---|---|
| Exp 1a | 48 small (18 cũ + 30 ngẫu nhiên) | 15 (4 GBDT, 4 ExcelFormer, 7 DNN) | 5 | 3600 | `exp1_gbdt_small.csv`, `exp1_nn_small.csv` |
| Exp 1b | 5 large | 8 | 3 | 120 | tạm hoãn |
| Exp 2a | 48 small, patience 32 | 6 biến thể ExcelFormer | 5 | 1440 | `exp2a_ablation_arch.csv` |
| Exp 2b | 48 small, patience 32 | 2 backbone × 5 DA | 5 | 2400 | `exp2b_ablation_da.csv` |
| Exp 3 | — | rank từ CSV trên | — | — | `rank_report.txt` |

### Exp 1a — Table 1 (18 dataset small)
**Câu hỏi:** ExcelFormer có thắng GBDT và các DNN đã tune không? Chạy cột **No DA (t)** trước để kiểm tra pipeline
(ExcelFormer không augmentation, đã tune, so với cùng baseline), sau đó cột Feat-Mix (d), Hid-Mix (d).

Cách xếp hạng như paper Table 1: **mỗi cột = 1 setting ExcelFormer + 9 baseline (10 mô hình)**, xếp hạng riêng.

| Nhóm | Mô hình | Notebook | Cách chạy |
|---|---|---|---|
| ExcelFormer (cột) | No-DA (t) | GPU | Optuna 50 trial, không gian Table 8 bỏ mục mixup, trial đầu = cấu hình mặc định, patience 32 |
| ExcelFormer (cột) | Feat-Mix (d), Hid-Mix (d) | GPU | mặc định, patience 200 (đã chạy) |
| ExcelFormer (tham khảo) | No-DA (d) | GPU | mặc định; không có trong paper |
| GBDT | XGBoost (t), CatBoost (t) (+ bản (d) để tham khảo) | CPU | Optuna 50 trial, Table 9, 10 (đã chạy) |
| DNN | FTT (t), MLP (t) | GPU | Optuna 50 trial, không gian rtdl (đã chạy) |
| DNN | DCN v2 (t), AutoInt (t) | GPU | Optuna 50 trial, không gian `rtdl-revisiting-models/output/*/tuning/0.toml` |
| DNN | SAINT (t) | GPU | Optuna 50 trial quanh cấu hình mặc định của SAINT (không có không gian công bố) |
| Pretrained | TransTab (d) | GPU | gói `transtab`, cấu hình mặc định, train từ đầu |
| Pretrained | XTab (d) | GPU | backbone pretrained `iter_2k.ckpt`, fine-tune mặc định |

Chi tiết các baseline mới:
- **DCN v2:** `bin/dcn2.py` của rtdl; cross tower và deep tower song song (`stacked = false`).
  Không gian: d int 64–512, n_hidden_layers 1–8, n_cross_layers 1–8, hidden_dropout U[0, 0.5],
  cross_dropout {0, U[0, 0.5]}, lr logU[1e-5, 1e-2], wd {0, logU[1e-6, 1e-3]}.
- **AutoInt:** `bin/autoint.py` của rtdl; token tuyến tính không bias, 2 head, post-norm, residual projection, ReLU,
  head trên toàn bộ token. Không gian: n_layers 1–6, d_token 8–64 (chẵn), attention dropout U[0, 0.5],
  residual dropout {0, U[0, 0.2]}, lr logU[1e-5, 1e-3], wd logU[1e-6, 1e-3].
- **SAINT:** theo code chính thức (attention 'colrow'): embedding MLP 1→100→d mỗi feature, token [CLS], xen kẽ
  attention theo cột (feature) và theo hàng (giữa các mẫu trong batch), FFN GEGLU, head MLP d→1000→out.
  Không gian (tự đặt): depth 1–6, d {16, 32, 64}, 8 head, attention / FF dropout U[0, 0.5], lr logU[1e-5, 1e-3],
  wd logU[1e-6, 1e-3].
- **TransTab:** `transtab.build_classifier` mặc định (hidden 128, 2 layer, 8 head, FFN 256), dùng **tên cột** và giá
  trị thô (categorical = mã dạng text). Không có checkpoint pretrained công khai nên train từ đầu: lr 1e-4,
  batch 64, tối đa 50 epoch, early stopping 5. Regression: 1 output, loss MSE.
- **XTab:** backbone FT-Transformer 3 block, d 192, FFN ReGLU hidden 192, nạp từ `iter_2k.ckpt` của repo XTab;
  tokenizer, [CLS] và head khởi tạo ngẫu nhiên cho từng dataset. Fine-tune theo mặc định của `runexample.py`:
  3 epoch, batch 128, lr 1e-4, wd 1e-5.
- Tune: một lần mỗi dataset (seed 0), patience 16, cache ở `dnn_params.json`, dùng lại cho 5 seed (patience 32).

Số lần chạy mới: 18 dataset × 5 seed × 6 mô hình (No-DA (t), DCN v2, AutoInt, SAINT, TransTab, XTab) = 540,
ghi thêm vào `exp1_nn_small.csv`.

Paper Table 1 (96 dataset):

| Mô hình | No DA (t) | Feat-Mix (d) | Hid-Mix (d) |
|---|---|---|---|
| XGBoost (t) | 4.20 | 4.21 | 4.29 |
| CatBoost (t) | 4.61 | 4.57 | 4.63 |
| FTT (t) | 4.32 | 4.35 | 4.41 |
| MLP (t) | 5.23 | 5.27 | 5.26 |
| DCN v2 (t) | 6.01 | 5.96 | 5.99 |
| AutoInt (t) | 5.70 | 5.78 | 5.77 |
| SAINT (t) | 5.48 | 5.48 | 5.56 |
| TransTab (d) | 6.78 | 6.80 | 6.82 |
| XTab (d) | 8.56 | 8.68 | 8.67 |
| **ExcelFormer** | **4.11** | **3.91** | **3.62** |

### Exp 1b — Table 2 (dataset large, **tạm hoãn**)
5/21 dataset large của paper: eye, california, house, jannis, higgs-small. Mô hình như Table 2: XGBoost, CatBoost,
FTT bản (d) và (t); ExcelFormer Feat-Mix (d), Hid-Mix (d). Không chạy Mix Tuned / Fully Tuned.
CSV: `exp1_gbdt_large.csv`, `exp1_nn_large.csv`. Paper (21 dataset): XGBoost (d) 8.52, CatBoost (d) 7.52, FTT (d) 6.71,
Feat-Mix (d) 6.62, Hid-Mix (d) 4.76, XGBoost (t) 4.29, CatBoost (t) 6.24, FTT (t) 5.19.

#### Cách implement MLP (t), FT-Transformer (t)

| Mô hình | Kiến trúc | Không gian tune (Gorishniy et al. 2021) |
|---|---|---|
| MLP (t) | `n_layers` × (Linear → ReLU → Dropout) → Linear | n_layers 1–8, d 64–512, dropout 0–0.5, lr 1e-5–1e-2, wd 1e-6–1e-3 |
| FT-Transformer (t) | Tokenizer tuyến tính có bias + token [CLS]; pre-norm (layer đầu không LayerNorm trước attention); FFN ReGLU; head LayerNorm → ReLU → Linear trên [CLS] | n_layers 1–4, d 64–512 (bước 8), 8 head, attention dropout 0–0.5, FFN factor 2/3–8/3, FFN dropout 0–0.5, residual dropout 0–0.2, lr 1e-5–1e-3, wd 1e-6–1e-3 |

- FT-Transformer khớp `bin/ft_transformer.py` của repo gốc. Exp 2b dùng cùng lớp này nhưng với cấu hình mặc định
  (không tune) làm backbone của Table 5.
- Lệch so với rtdl (đã chạy, giữ nguyên, chi tiết ở mục 6): độ rộng layer và dropout / wd của MLP, residual
  dropout của FTT, patience lần chạy cuối (32 thay vì 16).
- Huấn luyện: AdamW, cùng batch size, số epoch tối đa như ExcelFormer; lr cố định (không warm-up).

### Exp 2a — Ablation kiến trúc (Table 4, không augmentation) — GPU
| Biến thể | Rank paper |
|---|---|
| baseline (tắt hết) | 4.31 |
| +IAI | 3.87 |
| +SPA | 3.73 |
| +GLU | 3.71 |
| +SPA+IAI | 2.45 |
| +SPA+IAI+GLU (ExcelFormer) | 2.31 |

Theo paper: cột "GLU" bật/tắt cả FFN GLU lẫn embedding GLU (mục 3.2), nên dòng không GLU dùng embedding tuyến
tính + FFN vanilla; patience 32 (`ABL_PATIENCE`). 48 × 5 × 6 = **1440 lần chạy** → `exp2a_ablation_arch.csv`.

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
Patience 32 (`ABL_PATIENCE`) cho cả 2 backbone. 48 × 5 × 10 = **2400 lần chạy** → `exp2b_ablation_da.csv`.

### Exp 3 — Báo cáo rank (không train) — GPU
1. Gộp CSV của 2 notebook.
2. Mỗi dataset: trung bình điểm test qua seed; xếp hạng mô hình (1 = tốt nhất, hoà lấy trung bình).
3. Trung bình ± độ lệch chuẩn của rank qua các dataset; chỉ tính dataset mà mọi mô hình đều chạy xong.

Đầu ra: `rank_report.txt`, `exp1_small_per_dataset.csv`.

## 4. Lần chạy đầu (v1)

Lần chạy đầu (2026-12-01) dùng code chưa căn theo repo gốc và dừng ở 449/630 lần chạy của Exp 1. Notebook và kết quả
v1 đã xoá (2026-12-02); mọi thực nghiệm chạy lại từ đầu bằng 2 notebook mới. Khác biệt chính của v1 và mức lệch
so với paper Table 14 đã ghi trong lịch sử trao đổi, không dùng cho báo cáo.

## 5. Thứ tự chạy và khối lượng

| Bước | Notebook | Thực nghiệm | Số lần chạy | Ước lượng |
|---|---|---|---|---|
| 1 | GPU | Exp 1 — ExcelFormer + MLP + FTT | 450 + tune MLP/FTT | ~3–4 giờ |
| 2 | GPU | Exp 2a | 540 | ~1–2 giờ |
| 3 | GPU | Exp 2b | 900 | ~2–3 giờ |
| song song | CPU (Mac) | Exp 1 — GBDT | 360 | ~2–4 giờ |
| 4 | GPU | Exp 1a — No-DA (t), DCN v2, AutoInt, SAINT, TransTab, XTab | 540 + tune 4 mô hình | ~3–5 giờ |
| 5 | GPU + CPU | Exp 1a — 30 dataset thêm (11 neural, 4 GBDT) | 1650 GPU + 600 CPU | ~6 giờ GPU, ~5 giờ CPU |
| cuối | GPU | Exp 3 — rank report | — | < 1 phút |
| 6 | GPU (T4 + L4) | Exp 2a + 2b — 48 dataset, patience 32 (2 session song song) | 900 + 2400 | ~1 giờ 2a, ~1,5 giờ 2b |
| — | cả hai | Exp 1 large | 120 | **tạm hoãn** (đã thử 2026-12-03: ~10–15 giờ GPU, dừng ở 5/120) |

Ước lượng GPU dựa trên lần chạy v1 và lần test trên T4 (ExcelFormer large ~1,7 s/epoch).

## 6. Khác biệt với paper (cần nêu khi viết báo cáo)
- Ít dataset: 48/96 small ở Exp 1a, 2a, 2b (18 chọn tay + 30 ngẫu nhiên); large tạm hoãn → so **thứ tự**, không so giá trị rank.
- GBDT tune 50 trial thay vì 500 → có lợi cho ExcelFormer.
- Paper xếp hạng ~12 mô hình, ở đây 9.
- Không chạy ExcelFormer (t) (Mix Tuned / Fully Tuned).
- MLP/FTT tune một lần mỗi dataset (seed 0) thay vì mỗi seed.
- Seed 0–4 thay vì 42, 20, 31, 53, 64 của repo gốc.
- Patience: paper ghi 32 cho ExcelFormer; repo `run_default_config_excel.py` dùng 200. Exp 1 dùng 200 (DA cần train lâu),
  Exp 2a paper-setting dùng 32 (xem mục 7).
- **3 chỗ lệch ở các baseline DNN của Exp 1a** so với config gốc của rtdl (`output/*/{mlp,ft_transformer}/tuning/0.toml`
  và `bin/tune.py`). Đã kiểm tra nhưng **không chạy lại**:
  1. MLP (t): dùng một độ rộng chung d ∈ [64, 512] cho mọi layer. rtdl (`$mlp_d_layers` [1, 8, 1, 512]) tune riêng
     `d_first`, `d_middle` (dùng chung cho các layer giữa), `d_last`, mỗi giá trị trong [1, 512]. Dropout và wd của
     MLP không có lựa chọn 0. rtdl dùng `?uniform` / `?loguniform` (hoặc 0, hoặc lấy mẫu trong khoảng).
  2. FTT (t): residual dropout lấy U[0, 0.2], không có lựa chọn 0. rtdl dùng `?uniform` (0 hoặc U[0, 0.2]).
  3. Patience lần chạy cuối của 5 baseline đã tune (MLP, FTT, DCN v2, AutoInt, SAINT): `DNN_PATIENCE = 32`, rtdl
     dùng 16 (khi tune thì giống, đều là 16). Paper chỉ ghi patience 32 cho ExcelFormer. Thêm nữa: số epoch tối đa
     là 500, rtdl không giới hạn.
  - **Phạm vi ảnh hưởng:** điểm của ExcelFormer không đổi, vì code ExcelFormer không đi qua phần này. Exp 2a và 2b
    cũng không bị ảnh hưởng (backbone FTT của Exp 2b dùng cấu hình mặc định cố định và `ABL_PATIENCE`). Chỉ rank
    trong Table 1 có thể xê dịch nhẹ, vì rank là tương đối so với baseline. FTT (t) (4.38) đứng gần ExcelFormer
    nhất. Feat-Mix (d) (3.67) cách vị trí thứ hai (CatBoost (t), 3.99) đủ xa.

## 7. Kết quả (patience 200, commit `e27558c`, 18 dataset small × 5 seed)

Chạy 2026-12-02: GBDT trên Mac (CPU), phần neural trên Colab T4. Cả 2250 lần chạy xong, 0 lỗi.
Kết quả: `excelformer_results_p200/` (local) và `MyDrive/excelformer_repro/results_p200/` (Drive);
GBDT ở `excelformer_results/exp1_gbdt_small.csv`.

### Exp 1 — rank trong 9 mô hình
| Mô hình | Rank |
|---|---|
| CatBoost (d) | 2.83 |
| CatBoost (t) | 3.83 |
| ExcelFormer Feat-Mix (d) | 4.14 |
| ExcelFormer Hid-Mix (d) | 4.89 |
| FTT (t) | 5.06 |
| ExcelFormer No-DA (d) | 5.72 |
| XGBoost (t) | 6.03 |
| XGBoost (d) | 6.22 |
| MLP (t) | 6.28 |

So với paper Table 14 (cùng 18 dataset, chỉ 6 mô hình có trong cả hai):

| Mô hình | Rank paper | Rank tái lập |
|---|---|---|
| ExcelFormer Feat-Mix | 2.56 | 2.47 |
| ExcelFormer Hid-Mix | 2.44 | 2.89 |
| XGBoost (t) | 2.03 | 3.53 |
| CatBoost (t) | 3.19 | 2.39 |
| FTT | 3.39 | 2.94 |
| MLP | 3.83 | 3.67 |

- Điểm tuyệt đối của ExcelFormer khớp paper (vd. Pima 0.836 so với 0.832; Campus 0.980 so với 0.976).
- CatBoost (t) mạnh hơn paper, XGBoost (t) yếu hơn (50 trial thay vì 500).
- Startup Success: paper 0.994, ở đây ~0.84 với mọi mô hình; nghi do dữ liệu hoặc split khác.

### Exp 1a — Table 1 (commit `500e96c`, chạy 2026-12-02)
Thêm 6 mô hình: ExcelFormer No-DA (t), DCN v2 (t), AutoInt (t), SAINT (t), TransTab (d), XTab (d);
540 lần chạy trên Colab T4 (~1,5 giờ), 0 lỗi. Các dòng khác lấy từ lần chạy patience 200 ở trên.
Kết quả: `excelformer_results_exp1a/` (local) và `MyDrive/excelformer_repro/results_exp1a/` (Drive);
tham số đã tune ở `dnn_params.json`.

Rank theo từng cột Table 1 (mỗi cột = 1 bản ExcelFormer + 9 baseline), tái lập / paper:

| Mô hình | No DA (t) | Feat-Mix (d) | Hid-Mix (d) |
|---|---|---|---|
| **ExcelFormer (bản của cột)** | **4.83** / 4.11 | **3.36** / 3.91 | **4.17** / 3.62 |
| CatBoost (t) | 3.17 / 4.61 | 3.39 / 4.57 | 3.28 / 4.63 |
| FTT (t) | 3.89 / 4.32 | 4.06 / 4.35 | 4.00 / 4.41 |
| XGBoost (t) | 4.94 / 4.20 | 5.08 / 4.21 | 4.94 / 4.29 |
| AutoInt (t) | 5.00 / 5.70 | 5.22 / 5.78 | 5.11 / 5.77 |
| MLP (t) | 5.33 / 5.23 | 5.50 / 5.27 | 5.39 / 5.26 |
| DCN v2 (t) | 5.89 / 6.01 | 6.00 / 5.96 | 6.00 / 5.99 |
| SAINT (t) | 6.72 / 5.48 | 6.83 / 5.48 | 6.78 / 5.56 |
| TransTab (d) | 7.28 / 6.78 | 7.44 / 6.80 | 7.28 / 6.82 |
| XTab (d) | 7.94 / 8.56 | 8.11 / 8.68 | 8.06 / 8.67 |
| Hạng của ExcelFormer | 3/10 (paper 1/10) | **1/10** (paper 1/10) | 3/10 (paper 1/10) |

- Thứ tự các mô hình khớp paper khá tốt (cột No DA: Spearman ≈ 0.83, tính tay). Nhóm đầu: ExcelFormer, XGBoost,
  FTT, CatBoost; nhóm cuối: DCN v2, SAINT, TransTab, XTab; XTab cuối bảng như paper ⇒ pipeline đáng tin.
- **Feat-Mix (d) tái lập được kết luận chính**: ExcelFormer mặc định đứng đầu, thắng GBDT và DNN đã tune
  (sát CatBoost (t)). No DA (t) và Hid-Mix (d): ExcelFormer hạng 3, sau CatBoost (t) và FTT (t).
- CatBoost (t) mạnh hơn paper ở mọi cột (như Exp 1); XGBoost (t) yếu hơn (50 trial thay vì 500).
- Tune không giúp ExcelFormer: rank trong cả 15 mô hình, No-DA (t) 7.92 so với No-DA (d) 7.75. Giả thuyết chưa
  kiểm chứng: tune và chạy lại với patience 32 (như script của tác giả) làm dừng sớm trên dataset nhỏ (xem mục 1).
- Rank trong cả 15 mô hình: CatBoost (d) 3.78, CatBoost (t) 5.06, ExcelFormer Feat-Mix (d) 5.31, Hid-Mix (d) 6.44,
  FTT (t) 6.61, No-DA (d) 7.75, No-DA (t) 7.92, AutoInt (t) 8.00, XGBoost (t) 8.14, MLP (t) 8.72, XGBoost (d) 8.89,
  DCN v2 (t) 9.44, SAINT (t) 10.56, TransTab (d) 11.17, XTab (d) 12.22.

### Exp 1a — Table 1, 48 dataset (commit `43fdc06`, chạy 2026-12-02 → 12-03)
Thêm 30 dataset small ngẫu nhiên (15 binclass + 15 regression, `random_state=0`, `EXTRA_SMALL_DATASETS`)
vào 18 dataset cũ ⇒ 48 dataset. Chỉ chạy phần còn thiếu trên 30 dataset mới:
- GPU (Colab T4): 11 mô hình neural × 30 dataset × 5 seed = 1650 lần chạy, 0 lỗi. Session mất kết nối một lần
  ở 832/1650; tạo lại session, upload CSV, chạy tiếp (code bỏ qua dòng đã có).
- CPU (Mac): 4 GBDT × 30 × 5 = 600 lần chạy, 0 lỗi. Lần đầu XGBoost lỗi do thiếu `libomp`
  (`brew install libomp`); sau đó segfault vì import torch trước xgboost trên macOS ⇒ import xgboost trước.
  136 dòng NaN của lần hỏng vẫn nằm trong `exp1_gbdt_small.csv`, bị bỏ khi xếp hạng.

Kết quả: `excelformer_results_48/` (local) và `MyDrive/excelformer_repro/results_48/` (Drive).
Bảng rank đầy đủ: `rank_table1_final.txt` (tính lại trên máy local với GBDT đủ 600 dòng;
`rank_report.txt` tải từ Colab tính khi GBDT chưa xong, **không dùng**).

Cách xếp hạng: mỗi cột = 1 bản ExcelFormer + 9 baseline giống nhau (10 mô hình). Trên mỗi dataset lấy trung bình
5 seed, xếp hạng 1–10; rank của cột = trung bình hạng qua các dataset. Baseline chỉ chạy một lần, dùng chung
cho 3 cột; rank của baseline đổi nhẹ giữa các cột vì bản ExcelFormer đứng cùng bảng khác nhau.

Rank ExcelFormer (vị trí trong 10 mô hình) theo tập dataset:

| Cột Table 1 | 48 dataset | 18 cũ | 30 mới | Paper (96) |
|---|---|---|---|---|
| No DA (t) | 4.89 (4/10) | 4.83 (3/10) | 4.92 (5/10) | 4.11 (1/10) |
| Feat-Mix (d) | **3.67 (1/10)** | 3.39 (hoà 1/10) | **3.83 (1/10)** | 3.91 (1/10) |
| Hid-Mix (d) | 4.22 (2/10) | 4.17 (3/10) | 4.25 (hoà 1/10) | 3.62 (1/10) |

Table 1 theo bố cục của paper: hàng là mô hình, cột là setting của ExcelFormer, mỗi ô ghi rank trung bình ± std
và (#vị trí trong 10 mô hình). Trong mỗi cột, hạng nhất in **đậm**, hạng nhì in *nghiêng* (paper dùng gạch chân).

**Table 1 (tái lập): rank (↓) trên 48 dataset small, 5 seed**

| ExcelFormer setting: | No DA (t) | Feat-Mix (d) | Hid-Mix (d) |
|---|---|---|---|
| XGBoost (t) | 4.62 ± 2.82 (#3) | 4.71 ± 2.79 (#4) | 4.67 ± 2.85 (#4) |
| CatBoost (t) | **3.82 ± 2.90 (#1)** | *3.99 ± 2.84 (#2)* | **3.89 ± 2.94 (#1)** |
| FTT (t) | *4.38 ± 2.14 (#2)* | 4.58 ± 2.28 (#3) | 4.50 ± 2.17 (#3) |
| MLP (t) | 5.06 ± 2.63 (#5) | 5.20 ± 2.56 (#5) | 5.09 ± 2.59 (#5) |
| DCN v2 (t) | 5.62 ± 3.05 (#7) | 5.67 ± 3.07 (#7) | 5.71 ± 3.05 (#7) |
| AutoInt (t) | 5.44 ± 2.37 (#6) | 5.62 ± 2.22 (#6) | 5.51 ± 2.37 (#6) |
| SAINT (t) | 6.16 ± 2.71 (#8) | 6.32 ± 2.69 (#8) | 6.26 ± 2.73 (#8) |
| TransTab (d) | 7.27 ± 2.61 (#9) | 7.36 ± 2.59 (#9) | 7.32 ± 2.61 (#9) |
| XTab (d) | 7.74 ± 2.39 (#10) | 7.88 ± 2.34 (#10) | 7.83 ± 2.42 (#10) |
| **ExcelFormer (ours)** | 4.89 ± 2.63 (#4) | **3.67 ± 2.26 (#1)** | *4.22 ± 2.19 (#2)* |

**Table 1 (paper): rank (↓) trên 96 dataset small** (bỏ 2 cột Mix Tuned (t), Fully Tuned (t) vì không chạy)

| ExcelFormer setting: | No DA (t) | Feat-Mix (d) | Hid-Mix (d) |
|---|---|---|---|
| XGBoost (t) | *4.20 ± 2.76 (#2)* | *4.21 ± 2.70 (#2)* | *4.29 ± 2.73 (#2)* |
| CatBoost (t) | 4.61 ± 2.73 (#4) | 4.57 ± 2.69 (#4) | 4.63 ± 2.68 (#4) |
| FTT (t) | 4.32 ± 2.36 (#3) | 4.35 ± 2.35 (#3) | 4.41 ± 2.25 (#3) |
| MLP (t) | 5.23 ± 2.31 (#5) | 5.27 ± 2.34 (#5) | 5.26 ± 2.32 (#5) |
| DCN v2 (t) | 6.01 ± 2.78 (#8) | 5.96 ± 2.75 (#8) | 5.99 ± 2.27 (#8) |
| AutoInt (t) | 5.70 ± 2.61 (#7) | 5.78 ± 2.51 (#7) | 5.77 ± 2.56 (#7) |
| SAINT (t) | 5.48 ± 2.59 (#6) | 5.48 ± 2.55 (#6) | 5.56 ± 2.56 (#6) |
| TransTab (d) | 6.78 ± 2.52 (#9) | 6.80 ± 2.59 (#9) | 6.82 ± 2.57 (#9) |
| XTab (d) | 8.56 ± 2.20 (#10) | 8.68 ± 2.19 (#10) | 8.67 ± 2.19 (#10) |
| **ExcelFormer (ours)** | **4.11 ± 2.68 (#1)** | **3.91 ± 2.60 (#1)** | **3.62 ± 2.59 (#1)** |

So sánh vị trí:
- ExcelFormer: Feat-Mix (d) #1 (khớp paper), Hid-Mix (d) #2 sau CatBoost (t), No DA (t) #4; paper #1 ở cả 3 cột.
- Hạng nhì: tái lập là CatBoost (t) hoặc FTT (t); paper luôn là XGBoost (t).
- Phần dưới bảng gần giống paper: MLP #5, TransTab #9, XTab #10. SAINT tụt từ #6 xuống #8, kéo AutoInt và DCN v2
  lên 1 bậc.
- Std rank tái lập (2.1–3.1) tương đương paper (2.2–2.8).

- **Feat-Mix (d) tái lập được kết luận chính**: đứng đầu trên 48 dataset (3.67, paper 3.91) và vẫn đứng đầu
  trên riêng 30 dataset mới ⇒ kết quả không phụ thuộc 18 dataset chọn tay.
- Hid-Mix (d): hạng 2, sau CatBoost (t) (4.22 so với 3.89); paper xếp hạng 1.
- No DA (t): hạng 4, sau CatBoost, FTT, XGBoost; yếu hơn paper. Vẫn nghi patience 32 khi tune (xem Exp 1a 18 dataset).
- Thứ tự baseline gần paper. CatBoost (t) mạnh hơn paper (3.8–4.0 so với 4.6); SAINT yếu hơn một chút;
  TransTab, XTab cuối bảng như paper.
- So với 18 dataset: thêm 30 dataset làm rank ổn định hơn và gần paper hơn (Feat-Mix từ hoà thành đứng đầu riêng,
  XGBoost (t) từ 5.06 lên 4.71).
- Rank trong cả 15 mô hình (48 dataset): CatBoost (d) 4.16, ExcelFormer Feat-Mix (d) 5.81, CatBoost (t) 6.34,
  Hid-Mix (d) 6.78, No-DA (d) 7.20, FTT (t) 7.31, XGBoost (t) 7.47, XGBoost (d) 7.99, No-DA (t) 8.06, MLP (t) 8.20,
  AutoInt (t) 8.72, DCN v2 (t) 9.06, SAINT (t) 9.75, TransTab (d) 11.27, XTab (d) 11.88.

### Exp 2a — Table 4 (không DA)
| Biến thể | Rank tái lập | Rank paper |
|---|---|---|
| baseline | 2.72 | 4.31 |
| +SPA | 2.94 | 3.73 |
| +IAI | 3.39 | 3.87 |
| +SPA+IAI | 3.72 | 2.45 |
| +SPA+IAI+GLU (ExcelFormer) | 4.06 | 2.31 |
| +GLU | 4.17 | 3.71 |

- **Không tái lập được**: thứ tự gần như ngược paper.
- Chênh lệch điểm nhỏ (AUC binclass 0.865–0.881, −RMSE 0.666–0.697), std rank 1.3–1.9 nên phần lớn trong nhiễu.
- ExcelFormer đầy đủ dừng sớm nhất trên binclass (best epoch trung bình 58, các biến thể khác 75–107):
  có vẻ overfit nhanh hơn trên dataset rất nhỏ (73–590 dòng train).
- Giả thuyết chưa kiểm chứng: paper xếp hạng trên nhiều dataset hơn (có cả dataset lớn).

#### Exp 2a — kiểm chứng (chạy 2026-12-03, Colab T4, 18 dataset × 5 seed, 0 lỗi)
Paper ghi "early stopping with a patience of 32 for ExcelFormer"; không nói Table 4/5 dùng dataset nào.
Code SPA / IAI / GLU đã đối chiếu `bin/excel_former.py` gốc: khớp (init_scale 0.01, `Linear(d, 2d)` + tanh-GLU).

Rank test (thấp = tốt):

| Thiết lập | baseline | +IAI | +SPA | +SPA+IAI | +GLU | full | Spearman vs paper |
|---|---|---|---|---|---|---|---|
| A: cũ (patience 200, GLU tokenizer bật mọi dòng) | 2.72 | 3.39 | 2.94 | 3.72 | 4.17 | 4.06 | −0.77 |
| B: patience 32 (GLU tokenizer bật) | 3.28 | 3.44 | 2.67 | 3.33 | 4.28 | 4.00 | −0.49 |
| C: patience 200, tắt GLU tokenizer ở 4 dòng không GLU | 3.39 | 3.28 | 3.14 | 2.69 | 4.22 | 4.28 | −0.20 |
| **Paper-setting**: patience 32 + tắt GLU tokenizer (baseline vanilla) | 3.39 | 3.56 | 3.53 | **2.78** | 3.86 | 3.89 | −0.37 |
| Paper | 4.31 | 3.87 | 3.73 | 2.45 | 3.71 | 2.31 | 1 |

Paper-setting chi tiết (std rank 1.6–1.9):

| Biến thể | Test | Val | Binclass | Regression | Paper |
|---|---|---|---|---|---|
| baseline | 3.39 | 3.56 | 3.78 | 3.00 | 4.31 |
| +IAI | 3.56 | 3.11 | 3.33 | 3.78 | 3.87 |
| +SPA | 3.53 | 4.11 | 3.94 | 3.11 | 3.73 |
| +SPA+IAI | **2.78** | **2.33** | 3.22 | **2.33** | 2.45 |
| +GLU | 3.86 | 4.50 | **2.94** | 4.78 | 3.71 |
| full | 3.89 | 3.39 | 3.78 | 4.00 | 2.31 |

Wilcoxon (test, 18 dataset): +SPA+IAI > baseline 9/18 (p=0.30); full > baseline 7/18 (p=1.0);
full > +SPA+IAI 4/18 (p=0.09).

Kết luận:
- **Tái lập được phần SPA+IAI**: hạng 1 cả test và val, ghép tốt hơn từng cái riêng — đúng hướng paper. Chưa có ý nghĩa thống kê.
- **Không tái lập được GLU**: binclass +GLU tốt nhất (khớp paper), regression +GLU / full kém nhất ⇒ lệch do regression.
  Thêm GLU vào +SPA+IAI chỉ thắng 4/18 dataset.
- Full ExcelFormer overfit val: val tốt hơn baseline nhưng test không; std seed cao nhất (0.030 vs 0.019).
- GLU thắng 9/18 dataset, không tương quan n_train / n_feature; thua nặng Breast Cancer (−0.073), Heart failure, Campus.
- Tắt GLU tokenizer cho baseline (đúng paper) cải thiện tương quan rõ nhất (−0.77 → −0.20 / −0.37).
- Patience 32 vs 200 ở Exp 1 (18 dataset): DA cần train lâu — Feat-Mix (d) 4.94 vs 4.17, Hid-Mix (d) 5.11 vs 4.89
  (p200 tốt hơn); No-DA (d) 5.67 vs 5.72 (p32 ngang/tốt hơn).
- Giả thuyết chưa kiểm chứng: lệch regression do xử lý target (chuẩn hoá, loss) hoặc paper dùng tập dataset khác.
- File: `excelformer_results_2c/exp2a_check.csv` (B, C), `excelformer_results_2p/exp2a_paper.csv`,
  `excelformer_results_2p/exp2a_paper_table4.csv` (6 dòng paper-setting).

### Exp 2b — Table 5
| DA | FTT (tái lập / paper) | ExcelFormer (tái lập / paper) |
|---|---|---|
| Feat-Mix | 2.47 / 2.50 | 2.58 / 2.38 |
| Hid-Mix | 2.83 / 2.24 | 2.78 / 2.36 |
| N/A | 2.86 / 3.28 | 3.44 / 3.68 |
| Mixup | 2.97 / 3.80 | 2.92 / 3.46 |
| CutMix | 3.86 / 2.91 | 3.28 / 2.88 |

- Kết luận chính tái lập được: Feat-Mix và Hid-Mix tốt hơn N/A và Mixup trên cả 2 backbone.
- Khác paper: CutMix đứng cuối (paper hạng 3), Hid-Mix yếu hơn paper một chút.

### Exp 2a + 2b — 48 dataset, thiết lập paper (chạy 2026-12-03, 0 lỗi)
Patience 32; Exp 2a tắt GLU embedding ở dòng không GLU. Exp 2a trên T4 (exf9; 540 dòng của 18 dataset cũ lấy từ
lần chạy paper-setting, cùng cấu hình), Exp 2b trên L4 (exf8). CSV: `excelformer_results_2_48/`.
Rank test (thấp = tốt); cột 18 / 30 = 18 dataset cũ / 30 dataset thêm.

**Exp 2a — Table 4**

| Biến thể | 48 | std | 18 | 30 | Binclass | Regression | Val | Paper |
|---|---|---|---|---|---|---|---|---|
| +SPA | **2.94** | 1.49 | 3.53 | **2.58** | 3.08 | **2.79** | 3.65 | 3.73 |
| +SPA+IAI+GLU (ExcelFormer) | 3.44 | 1.80 | 3.89 | 3.17 | 3.25 | 3.62 | **3.00** | 2.31 |
| +SPA+IAI | 3.51 | 1.62 | **2.78** | 3.95 | 3.85 | 3.17 | 3.27 | 2.45 |
| baseline | 3.57 | 1.77 | 3.39 | 3.68 | 3.77 | 3.38 | 3.36 | 4.31 |
| +IAI | 3.58 | 1.49 | 3.56 | 3.60 | 3.58 | 3.58 | 3.48 | 3.87 |
| +GLU | 3.96 | 1.96 | 3.86 | 4.02 | 3.46 | 4.46 | 4.24 | 3.71 |

- Spearman vs paper: 48 dataset +0.31; 18 cũ −0.37; 30 thêm −0.03.
- Wilcoxon (48): +SPA > baseline 31/48 (p=0.05, duy nhất có ý nghĩa); +GLU > baseline 20/48 (p=0.09, GLU kém hơn);
  full > baseline 25/48 (p=0.31); +SPA+IAI > baseline 25/48 (p=0.51); full > +SPA+IAI 23/48 (p=0.97).
- **Không tái lập được Table 4.** Chỉ SPA có lợi rõ. IAI không ổn định (+SPA+IAI tốt nhất trên 18 cũ, gần cuối
  trên 30 thêm). GLU riêng vẫn kém nhất, nhất là regression. Full ExcelFormer hạng 2, tốt nhất trên val.
- Không DA thì khác biệt kiến trúc gần như nằm trong nhiễu (std rank 1.5–2.0).

**Exp 2b — Table 5** (rank riêng từng backbone)

| DA | FTT 48 | FTT 18 / 30 | FTT paper | ExcelFormer 48 | ExcelFormer 18 / 30 | ExcelFormer paper |
|---|---|---|---|---|---|---|
| N/A | 3.35 | 3.11 / 3.50 | 3.28 | 3.23 | 3.39 / 3.13 | 3.68 |
| Mixup | 2.91 | 2.78 / 2.98 | 3.80 | 3.06 | 3.33 / 2.90 | 3.46 |
| CutMix | 2.98 | 3.08 / 2.92 | 2.91 | 3.07 | 3.03 / 3.10 | 2.88 |
| Feat-Mix | 2.89 | 2.78 / 2.95 | 2.50 | **2.70** | **2.53** / 2.80 | 2.38 |
| Hid-Mix | **2.88** | 3.25 / 2.65 | 2.24 | 2.94 | 2.72 / 3.07 | 2.36 |

- Spearman vs paper: FTT 0.7 (18 cũ −0.46, 30 thêm 0.8); ExcelFormer 0.8 (18 cũ 0.9, 30 thêm 0.5).
- ExcelFormer: Feat-Mix > Hid-Mix > Mixup ≈ CutMix > N/A — **cùng thứ tự với paper** (trừ Mixup/CutMix gần hoà).
- FTT: Hid-Mix ≈ Feat-Mix ≈ Mixup ≈ CutMix (2.88–2.98) > N/A. Hid-Mix và Feat-Mix đứng đầu như paper, nhưng Mixup
  không kém như paper (2.91 vs 3.80).
- Wilcoxon: mọi DA so với N/A chưa có ý nghĩa (tốt nhất FTT Feat-Mix 29/48, p=0.075; ExcelFormer Hid-Mix 29/48, p=0.55).
- Kết luận: thứ tự Table 5 **tái lập được về hướng** (Feat-Mix / Hid-Mix tốt nhất, N/A kém nhất), chênh lệch nhỏ.
  CutMix ở lần chạy cũ (patience 200, 18 dataset) đứng cuối, nay về giữa như paper.

### Exp 2a — Table 4 trên 5 dataset large (chạy 2026-12-04, 0 lỗi)
Paper không nói Table 4 dùng dataset small hay large, nên chạy thêm trên 5 dataset large (eye, california, house,
jannis, higgs-small). Thiết lập giống Exp 2a small (patience 32, dòng không GLU tắt cả GLU embedding), 3 seed,
batch size theo FT-Transformer. 5 × 6 × 3 = 90 lần chạy, Colab T4 + L4 song song. Hai session bị ngắt khoảng
04:00 (còn 44/90 dòng đã lưu), chạy tiếp trên 2 session mới (code bỏ qua dòng đã có).
CSV: `results/exp2/exp2a_ablation_arch_large.csv`.

| Biến thể | Rank large | std | Val | Paper | Rank 48 small |
|---|---|---|---|---|---|
| +SPA+IAI | **1.6** | 0.55 | 2.6 | 2.45 | 3.51 |
| +SPA | 2.4 | 1.34 | **2.2** | 3.73 | **2.94** |
| +SPA+IAI+GLU (ExcelFormer) | 3.4 | 2.07 | 3.8 | **2.31** | 3.44 |
| +IAI | 3.6 | 0.55 | 3.0 | 3.87 | 3.58 |
| baseline | 4.2 | 1.30 | 3.8 | 4.31 | 3.57 |
| +GLU | 5.8 | 0.45 | 5.6 | 3.71 | 3.96 |

- Spearman vs paper: large +0.43 (48 small +0.31).
- **SPA và IAI tái lập được trên large**: +SPA, +IAI đều thắng baseline 4/5 dataset; +SPA+IAI thắng baseline 5/5 và
  đứng đầu (paper xếp thứ 2, sau full ExcelFormer). Baseline (4.2) và +IAI (3.6) gần đúng giá trị paper.
- **GLU không tái lập được**: +GLU thua baseline 5/5 dataset, xếp cuối; thêm GLU vào +SPA+IAI chỉ thắng 1/5
  (eye). Biến thể có GLU dừng sớm hơn (best epoch trung bình 38–39, các biến thể khác 52–59), có thể do hội tụ
  nhanh rồi overfit, hoặc lr 1e-4 chưa hợp với GLU. Chưa kiểm chứng.
- Chỉ 5 dataset nên rank dao động lớn; so hướng, không so giá trị. Nhiễu seed trên large nhỏ (std test ≤ 0.03,
  phần lớn < 0.01), nên thứ tự trong từng dataset đáng tin hơn small.
- Kết luận: chạy trên large làm SPA + IAI rõ hơn nhiều so với small (ủng hộ giả thuyết dataset small bị nhiễu và
  train quá ít bước), nhưng lệch về GLU vẫn còn ở cả small lẫn large.

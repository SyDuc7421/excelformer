# ExcelFormer (KDD'24) — Thực nghiệm tái lập

## 0. File

| File | Vai trò |
|---|---|
| `excelformer_repro.py` | **Nguồn duy nhất** của code thực nghiệm. Cell đánh dấu `# %%`, gắn tag `cpu` / `gpu` |
| `build_notebooks.py` | Sinh 3 notebook từ `excelformer_repro.py`: `python build_notebooks.py` |
| `excelformer_cpu.ipynb` | Notebook **CPU**: GBDT (XGBoost, CatBoost) cho Exp 1 |
| `excelformer_gpu.ipynb` | Notebook **GPU** (Colab T4): Exp 1 phần neural (ExcelFormer, MLP, FT-Transformer), Exp 2a, 2b, rank report (Exp 3) |
| `excelformer_exp1b.ipynb` | Notebook riêng cho **Exp 1b** (Table 2, 5 dataset large), chạy độc lập trên Colab hoặc Kaggle; chọn `DATASETS_1B`, `PARTS` (`nn`, `gbdt`); ra `exp1_nn_large.csv`, `exp1_gbdt_large.csv`, `dnn_params.json` |
| `bin/`, `lib/`, `run_*.py`, `tune_*.py`, `run_experiment/` | Repo gốc của tác giả (github.com/whatashot/excelformer, commit `17f7052`), chỉ để đối chiếu |

Sửa code thì sửa `excelformer_repro.py` rồi chạy lại `build_notebooks.py`, không sửa trực tiếp file `.ipynb`.

Cả 2 notebook ghi CSV vào cùng `RESULTS_DIR` (Colab: `/content/drive/MyDrive/excelformer_repro/`;
local: biến môi trường `EXCEL_RESULTS_DIR`). Rank report trong notebook GPU gộp CSV của cả hai.
Không chạy cùng một thực nghiệm ở 2 phiên song song (CSV ghi nối tiếp, không khoá file).

## 1. Thiết lập chung

### Dữ liệu
- Nguồn: split có sẵn của tác giả trên HuggingFace `jyansir/excelformer`.
  Train/val/test cố định, feature số đã quantile-normalize, target regression đã chuẩn hoá.
- **Small**: 48/96 dataset (24 binclass, 24 regression; 61–632 dòng train, 3–108 feature):
  18 chọn tay (`SMALL_DATASETS`, gồm 6 dataset của Table 6) + 30 lấy ngẫu nhiên từ 78 dataset còn lại
  (`EXTRA_SMALL_DATASETS`, 15 binclass + 15 regression, `random_state=0`; `Forest-Fire-Area` trùng `forest_fires` nên được thay bằng `The-Office-Dataset`, chạy bù 5/12).
- **Large**: 5 dataset của Table 7: eye, california, house, jannis, higgs-small (`RUN_LARGE`).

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
  Phần lớn dataset small có ≤ 32 feature nên batch = 512 (thường cả tập train là 1 batch).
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

**Dataset:** Exp 1a, 2a, 2b dùng **cùng 48 dataset small**, cùng split cố định của tác giả, cùng 5 seed.
Large (3 seed): Exp 2a, Exp 2b chạy trên 5 dataset eye, california, house, jannis, higgs-small; Exp 1b (Table 2) chạy trên 5 dataset khác
(eye, california, house, Brazilian_houses, credit), đã xong.

**(d) và (t) là nói về siêu tham số, không phải dataset:**
- `(d)` = cấu hình mặc định, không tune: mọi biến thể ExcelFormer, XGBoost (d), CatBoost (d), backbone FTT của Exp 2b.
- `(t)` = tune bằng Optuna trên val: XGBoost (t), CatBoost (t), MLP (t), FTT (t), DCN v2 (t), AutoInt (t),
  SAINT (t), ExcelFormer No-DA (t).
- TransTab (d), XTab (d): mô hình pretrained, cấu hình mặc định, fine-tune trên từng dataset.
- ExcelFormer Mix Tuned / Fully Tuned: không chạy ở Exp 1a (Table 1); chỉ chạy ở Exp 1b (Table 2).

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
| Exp 1a | 48 small | 15 (4 GBDT, 4 ExcelFormer, 7 DNN) | 5 | 3600 | `exp1_gbdt_small.csv`, `exp1_nn_small.csv` |
| Exp 1b | 5 large (eye, california, house, Brazilian_houses, credit) | 10 | 3 | 150 | `exp1_gbdt_large.csv`, `exp1_nn_large.csv`, gộp: `exp2_large5_merged.csv` |
| Exp 2a | 48 small, patience 32 | 6 biến thể ExcelFormer | 5 | 1440 | `exp2a_ablation_arch.csv` |
| Exp 2a large | 5 large, patience 32 | 6 biến thể ExcelFormer | 3 | 90 | `exp2a_ablation_arch_large.csv` |
| Exp 2b | 48 small, patience 32 | 2 backbone × 5 DA | 5 | 2400 | `exp2b_ablation_da.csv` |
| Exp 2b large | 5 large, patience 32 | 2 backbone × 5 DA | 3 | 150 | xong |
| Exp 3 | — | rank từ CSV trên | — | — | `rank_report.txt` |

### Exp 1a — Table 1 (48 dataset small)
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

### Exp 1b — Table 2 (dataset large, đã xong)
6/21 dataset large của paper: **eye, california, house, Brazilian_houses, credit, sulfur**, mỗi dataset đủ 10 mô hình × 3 seed.
Exp 2a / 2b large dùng bộ khác: eye, california, house, jannis, higgs-small. Mô hình như Table 2: XGBoost, CatBoost, FTT bản (d) và (t);
ExcelFormer Feat-Mix (d), Hid-Mix (d), Mix Tuned (t), Fully Tuned (t): đủ 10 hàng Table 2. 3 seed (paper 5).
- Mix Tuned (t): theo `tune_only_mix.py`, kiến trúc mặc định, tune mix type ∈ {Feat-Mix, Hid-Mix, none} và Beta ∈ [0.1, 3].
- Fully Tuned (t): theo `tune_fully_after_mix_tune.py`, tune thêm không gian Table 8 (n_layers, d, heads, residual
  dropout, lr, wd), trial đầu = kết quả Mix Tuned.
- Cả hai: 50 trial, patience 32, tune một lần mỗi dataset (seed 0), param lưu `dnn_params.json`, trial lưu `optuna.db`.
- Chạy ở đâu:

  | Phần | Dataset | Nơi chạy |
  |---|---|---|
  | GBDT (4 model) | eye, california, house | CPU Mac |
  | GBDT + GPU (6 model) | Brazilian_houses, credit, sulfur | Kaggle T4 (session của thành viên, `raw/exp2_large_table/`) |
  | GPU | eye, house | Kaggle T4, `excelformer_exp1b.ipynb` |
  | GPU | california | Kaggle T4, session của thành viên (`raw/exp2_large_table/california/`) |
  | GPU + GBDT | sulfur | Kaggle T4, session của thành viên (`raw/exp2_large_table/sulfur/`, version 1) |

- Dữ liệu gộp: `results/exp2_large_table/exp2_large_merged.csv`; rank: `exp2_large_rank.txt`. Run seed 0 chạy trùng ở hai lần (california, house)
  cho score hơi khác (tối đa ~0,03, không tất định trên GPU); lấy bản của lần chạy đủ.
- **Kết quả (average rank ± std, 6 dataset):** CatBoost (t) 1,67 ± 0,82; CatBoost (d) 3,50 ± 2,59; FTT (t) 4,67 ± 3,01;
  Fully Tuned (t) 4,75 ± 2,82; Mix Tuned (t) 5,25 ± 2,32; Hid-Mix (d) 5,67 ± 2,58; FTT (d) 6,17 ± 1,60; XGBoost (t) 6,17 ± 2,64;
  Feat-Mix (d) 7,67 ± 1,51; XGBoost (d) 9,50 ± 0,84. Spearman ρ với thứ tự của paper = 0,24 (sulfur: Mix Tuned và Fully Tuned cùng score do tuning chọn cùng cấu hình ở 2 seed đầu, chia hạng 3,5): **không tái lập** kết luận
  Fully Tuned / Mix Tuned tốt nhất trên large table; chỉ giữ được (t) > (d) trong họ ExcelFormer. Fully Tuned #1 chỉ trên eye.

CSV: `exp1_gbdt_large.csv`, `exp1_nn_large.csv`. Paper (21 dataset): XGBoost (d) 8.52 ± 1.86, CatBoost (d) 7.52 ± 2.44, FTT (d) 6.71 ± 1.74,
Feat-Mix (d) 6.62 ± 2.44, Hid-Mix (d) 4.76 ± 1.95, XGBoost (t) 4.29 ± 2.59, CatBoost (t) 6.24 ± 2.39, FTT (t) 5.19 ± 2.60, Mix Tuned (t) 2.38 ± 1.53,
Fully Tuned (t) 2.05 ± 1.40.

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
3. Trung bình ± độ lệch chuẩn (std mẫu, ddof = 1) của rank qua các dataset, giống cách paper báo cáo "rank (mean ± std)"; chỉ tính dataset mà mọi mô hình đều chạy xong.

Đầu ra: `rank_report.txt`, `exp1_small_per_dataset.csv`.

## 4. Lần chạy đầu (v1)

Lần chạy đầu (2026-12-01) dùng code chưa căn theo repo gốc và dừng ở 449/630 lần chạy của Exp 1. Notebook và kết quả
v1 đã xoá (2026-12-02); mọi thực nghiệm chạy lại từ đầu bằng 2 notebook mới. Khác biệt chính của v1 và mức lệch
so với paper Table 14 đã ghi trong lịch sử trao đổi, không dùng cho báo cáo.

## 5. Khối lượng đã chạy

| Thực nghiệm | Nơi chạy | Số lần chạy | Thời gian |
|---|---|---|---|
| Exp 1a — 11 mô hình neural, 48 dataset | Colab T4 | 2640 | ~10 giờ (cộng dồn) |
| Exp 1a — 4 GBDT, 48 dataset | CPU (Mac) | 960 | ~8 giờ |
| Exp 2a + 2b — 48 dataset (2 session song song) | Colab T4 + L4 | 1440 + 2400 | ~1 giờ 2a, ~1,5 giờ 2b |
| Exp 2a large (2 session song song) | Colab T4 + L4 | 90 | ~5 giờ |
| Exp 2b large | Colab | 150 | xong |
| Exp 1b | CPU (Mac) + Kaggle T4 | 180 | xong (6 dataset) |

Kết quả cục bộ (không đưa lên git): `raw/exp1_small_table/`, `raw/exp2_large_table/<dataset>/`, `raw/exp3_ablation_arch/`, `raw/exp4_ablation_da/` (log, tham số đã tune, `optuna.db`). Bản cuối đưa lên git ở `results/`, cùng cấu trúc theo thực nghiệm 1 – 4.

## 6. Khác biệt với paper (cần nêu khi viết báo cáo)
- Ít dataset: 48/96 small ở Exp 1a, 2a, 2b (18 chọn tay + 30 ngẫu nhiên), 5/21 large → so **thứ tự**, không so giá trị rank.
- GBDT tune 50 trial thay vì 500 → có lợi cho ExcelFormer.
- Paper xếp hạng ~12 mô hình, ở đây 9.
- MLP/FTT tune một lần mỗi dataset (seed 0) thay vì mỗi seed.
- Seed 0–4 thay vì 42, 20, 31, 53, 64 của repo gốc.
- Patience: paper ghi 32 cho ExcelFormer; repo `run_default_config_excel.py` dùng 200. Exp 1 dùng 200 (DA cần train
  lâu: trên 18 dataset, Feat-Mix (d) rank 4.94 với patience 32 so với 4.17 với patience 200), Exp 2a / 2b dùng 32.
- Table 4: cột "GLU" bật/tắt cả FFN GLU lẫn embedding GLU (mục 3.2 của paper). Lần kiểm chứng trên 18 dataset cho
  thấy tắt GLU embedding ở dòng không GLU (như paper) làm thứ tự gần paper hơn rõ nhất (Spearman −0.77 → −0.37).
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
    nhất. Feat-Mix (d) (3.59) cách vị trí thứ hai (CatBoost (t), 4.01) đủ xa.

## 7. Kết quả (48 dataset small, 5 seed; Exp 2a large: 5 dataset, 3 seed)

Kết quả của từng thực nghiệm nằm ở đâu. Tên thực nghiệm theo báo cáo: Experiment 1 – 4 (trong code và các mục bên dưới: Exp 1a = Experiment 1, Exp 1b = Experiment 2, Exp 2a = Experiment 3, Exp 2b = Experiment 4).
`results/` được đưa lên git (bản cuối, đã bỏ dòng lỗi); thư mục `raw/` chỉ có ở máy local (bị `.gitignore` bỏ qua), chứa log chạy, tham số đã tune và `optuna.db`.

| Thực nghiệm | Trạng thái | Trên git (`results/`) | Local (`raw/`) |
|---|---|---|---|
| Experiment 1 (Exp 1a): Table 1, 48 small | xong | `exp1_small_table/`: `exp1_gbdt_small.csv`, `exp1_nn_small.csv`, `exp1_small_per_dataset.csv`, `rank_table1_final.txt` | `exp1_small_table/` (log, `dnn_params.json`) |
| Experiment 2 (Exp 1b): Table 2, 6 large (eye, california, house, Brazilian_houses, credit, sulfur) | xong | `exp2_large_table/`: `exp2_large_merged.csv`, `exp2_large_rank.txt` | `exp2_large_table/<dataset>/` (CSV, log, `dnn_params.json`, `optuna.db`), `gbdt_cpu_mac/` |
| Experiment 3 (Exp 2a): Table 4, 48 small + 5 large | xong | `exp3_ablation_arch/`: `exp3_arch_small.csv`, `exp3_arch_large.csv` | `exp3_ablation_arch/` (log) |
| Experiment 4 (Exp 2b): Table 5, 48 small + 5 large | xong | `exp4_ablation_da/`: `exp4_da_small.csv`, `exp4_da_large.csv` | `exp4_ablation_da/` (log) |

Exp 3 (rank) không có thư mục riêng: bảng rank tính từ các CSV trên.

### Exp 1a — Table 1
15 mô hình × 48 dataset × 5 seed = 3600 lần chạy, 0 lỗi (GPU Colab T4, GBDT trên CPU Mac; trên macOS phải
`brew install libomp` và import xgboost trước torch). Bảng rank đầy đủ: `results/exp1_small_table/rank_table1_final.txt`.

Cách xếp hạng: mỗi cột = 1 bản ExcelFormer + 9 baseline giống nhau (10 mô hình). Trên mỗi dataset lấy trung bình
5 seed, xếp hạng 1–10; rank của cột = trung bình hạng qua các dataset. Baseline chỉ chạy một lần, dùng chung
cho 3 cột; rank của baseline đổi nhẹ giữa các cột vì bản ExcelFormer đứng cùng bảng khác nhau.

Table 1 theo bố cục của paper: hàng là mô hình, cột là setting của ExcelFormer, mỗi ô ghi rank trung bình ± std
và (#vị trí trong 10 mô hình). Trong mỗi cột, hạng nhất in **đậm**, hạng nhì in *nghiêng* (paper dùng gạch chân).

**Table 1 (tái lập): rank (↓) trên 48 dataset small, 5 seed**

| ExcelFormer setting: | No DA (t) | Feat-Mix (d) | Hid-Mix (d) |
|---|---|---|---|
| XGBoost (t) | 4.71 ± 2.89 (#3) | 4.78 ± 2.84 (#4) | 4.75 ± 2.92 (#4) |
| CatBoost (t) | **3.84 ± 2.90 (#1)** | *4.01 ± 2.84 (#2)* | **3.91 ± 2.95 (#1)** |
| FTT (t) | *4.38 ± 2.14 (#2)* | 4.56 ± 2.26 (#3) | 4.50 ± 2.17 (#3) |
| MLP (t) | 5.17 ± 2.64 (#5) | 5.30 ± 2.57 (#5) | 5.20 ± 2.61 (#5) |
| DCN v2 (t) | 5.62 ± 3.05 (#7) | 5.67 ± 3.07 (#6) | 5.71 ± 3.05 (#7) |
| AutoInt (t) | 5.47 ± 2.32 (#6) | 5.67 ± 2.17 (#6) | 5.53 ± 2.35 (#6) |
| SAINT (t) | 6.16 ± 2.71 (#8) | 6.30 ± 2.68 (#8) | 6.26 ± 2.73 (#8) |
| TransTab (d) | 7.17 ± 2.68 (#9) | 7.24 ± 2.66 (#9) | 7.20 ± 2.71 (#9) |
| XTab (d) | 7.76 ± 2.41 (#10) | 7.88 ± 2.34 (#10) | 7.83 ± 2.42 (#10) |
| **ExcelFormer (ours)** | 4.73 ± 2.56 (#4) | **3.59 ± 2.27 (#1)** | *4.11 ± 2.08 (#2)* |

**Table 1 (paper): rank (↓) trên 96 dataset small** (chỉ giữ ba cột No DA (t), Feat-Mix (d), Hid-Mix (d))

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
  lên (hai mô hình này đồng hạng #6 ở cột Feat-Mix).
- Std rank tái lập (2.1–3.1) tương đương paper (2.2–2.8).

- **Feat-Mix (d) tái lập được kết luận chính**: đứng đầu (3.59, paper 3.91).
- Hid-Mix (d): hạng 2, sau CatBoost (t) (4.11 so với 3.91); paper xếp hạng 1.
- No DA (t): hạng 4, sau CatBoost, FTT, XGBoost; yếu hơn paper. Tune không giúp ExcelFormer (No-DA (t) 7.84 so với
  No-DA (d) 7.25 trong 15 mô hình); nghi patience 32 khi tune làm dừng sớm trên dataset nhỏ (chưa kiểm chứng).
- Thứ tự baseline gần paper. CatBoost (t) mạnh hơn paper (3.8–4.0 so với 4.6); SAINT yếu hơn một chút;
  TransTab, XTab cuối bảng như paper.
- Rank trong cả 15 mô hình (48 dataset): CatBoost (d) 4.14, ExcelFormer Feat-Mix (d) 5.73, CatBoost (t) 6.41,
  Hid-Mix (d) 6.67, No-DA (d) 7.25, FTT (t) 7.31, XGBoost (t) 7.56, No-DA (t) 7.84, XGBoost (d) 8.11, MLP (t) 8.34,
  AutoInt (t) 8.80, DCN v2 (t) 9.06, SAINT (t) 9.75, TransTab (d) 11.12, XTab (d) 11.90.

### Exp 2a + 2b — 48 dataset (0 lỗi)
Patience 32; Exp 2a tắt GLU embedding ở dòng không GLU. Code SPA / IAI / GLU đã đối chiếu `bin/excel_former.py`
gốc (init_scale 0.01, `Linear(d, 2d)` + tanh-GLU). Rank test (thấp = tốt).

**Exp 2a — Table 4**

| Biến thể | Rank | std | Binclass | Regression | Val | Paper (± std) |
|---|---|---|---|---|---|---|
| +SPA | **2.92** | 1.48 | 3.08 | **2.75** | 3.65 | 3.73 ± 2.04 |
| +SPA+IAI+GLU (ExcelFormer) | 3.45 | 1.80 | 3.27 | 3.62 | **3.04** | 2.31 ± 1.46 |
| +SPA+IAI | 3.46 | 1.66 | 3.83 | 3.08 | 3.25 | 2.45 ± 1.60 |
| baseline | 3.55 | 1.76 | 3.77 | 3.33 | 3.43 | 4.31 ± 0.94 |
| +IAI | 3.56 | 1.46 | 3.58 | 3.54 | 3.40 | 3.87 ± 1.58 |
| +GLU | 4.06 | 1.93 | 3.46 | 4.67 | 4.24 | 3.71 ± 1.52 |

- Spearman vs paper: +0.31.
- Wilcoxon (48): +SPA > baseline 31/48 (p=0.053, sát ngưỡng 0.05); +GLU > baseline 19/48 (p=0.054, GLU kém hơn);
  full > baseline 25/48 (p=0.32); +SPA+IAI > baseline 25/48 (p=0.43); full > +SPA+IAI 21/48 (p=0.82).
- **Không tái lập được Table 4 trên small.** Chỉ SPA có lợi rõ; IAI không giúp. GLU riêng kém nhất, nhất là
  regression. Full ExcelFormer hạng 2, tốt nhất trên val.
- Không DA thì khác biệt kiến trúc gần như nằm trong nhiễu (std rank 1.5–2.0).

**Exp 2b — Table 5** (rank riêng từng backbone)

| DA | FTT tái lập | FTT paper | ExcelFormer tái lập | ExcelFormer paper |
|---|---|---|---|---|
| N/A | 3.35 ± 1.45 | 3.28 ± 1.66 | 3.25 ± 1.59 | 3.68 ± 1.43 |
| Mixup | 2.91 ± 1.41 | 3.80 ± 1.39 | 3.00 ± 1.40 | 3.46 ± 1.63 |
| CutMix | 3.00 ± 1.48 | 2.91 ± 1.37 | 3.11 ± 1.40 | 2.88 ± 1.21 |
| Feat-Mix | **2.86 ± 1.21** | 2.50 ± 1.03 | **2.71 ± 1.39** | 2.38 ± 1.25 |
| Hid-Mix | 2.88 ± 1.49 | 2.24 ± 1.00 | 2.93 ± 1.25 | 2.36 ± 1.03 |

- Spearman vs paper: FTT 0.6; ExcelFormer 0.8.
- ExcelFormer: Feat-Mix > Hid-Mix > Mixup ≈ CutMix > N/A — **cùng thứ tự với paper** (trừ Mixup/CutMix gần hoà).
- FTT: Feat-Mix ≈ Hid-Mix ≈ Mixup ≈ CutMix (2.86–3.00) > N/A. Hid-Mix và Feat-Mix đứng đầu như paper, nhưng Mixup
  không kém như paper (2.91 vs 3.80).
- Wilcoxon: mọi DA so với N/A chưa có ý nghĩa (tốt nhất FTT Feat-Mix 29/48, p=0.097; ExcelFormer Hid-Mix 29/48, p=0.56).
- Kết luận: thứ tự Table 5 **tái lập được về hướng** (Feat-Mix / Hid-Mix tốt nhất, N/A kém nhất), chênh lệch nhỏ.

### Exp 2a — Table 4 trên 5 dataset large (chạy 2026-12-04, 0 lỗi)
Paper không nói Table 4 dùng dataset small hay large, nên chạy thêm trên 5 dataset large (eye, california, house,
jannis, higgs-small). Thiết lập giống Exp 2a small (patience 32, dòng không GLU tắt cả GLU embedding), 3 seed,
batch size theo FT-Transformer. 5 × 6 × 3 = 90 lần chạy, Colab T4 + L4 song song. Hai session bị ngắt khoảng
04:00 (còn 44/90 dòng đã lưu), chạy tiếp trên 2 session mới (code bỏ qua dòng đã có).
CSV: `results/exp3_ablation_arch/exp3_arch_large.csv`.

| Biến thể | Rank large | std | Val | Paper (± std) | Rank 48 small |
|---|---|---|---|---|---|
| +SPA+IAI | **1.6** | 0.55 | 2.6 | 2.45 ± 1.60 | 3.46 |
| +SPA | 2.4 | 1.34 | **2.2** | 3.73 ± 2.04 | **2.92** |
| +SPA+IAI+GLU (ExcelFormer) | 3.4 | 2.07 | 3.8 | **2.31 ± 1.46** | 3.45 |
| +IAI | 3.6 | 0.55 | 3.0 | 3.87 ± 1.58 | 3.56 |
| baseline | 4.2 | 1.30 | 3.8 | 4.31 ± 0.94 | 3.55 |
| +GLU | 5.8 | 0.45 | 5.6 | 3.71 ± 1.52 | 4.06 |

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

### Exp 2b — Table 5 trên 5 dataset large (chạy 2026-12-04, 0 lỗi)
Thiết lập giống Exp 2b small (2 backbone FTT mặc định / ExcelFormer mặc định × 5 DA, patience 32), 3 seed, batch size
theo FT-Transformer. 5 × 10 × 3 = 150 lần chạy trên Colab (T4 + L4, 6 session vì bị ngắt 2 lần; code bỏ qua dòng
đã có). CSV: `results/exp4_ablation_da/exp4_da_large.csv`. Rank riêng từng backbone, trung bình 3 seed mỗi dataset.

| DA | FTT large | FTT val | FTT paper | ExcelFormer large | ExcelFormer val | ExcelFormer paper |
|---|---|---|---|---|---|---|
| N/A | 3.4 ± 1.14 | 3.8 | 3.28 ± 1.66 | 3.0 ± 1.41 | 3.0 | 3.68 ± 1.43 |
| Mixup | 3.0 ± 1.87 | 3.4 | 3.80 ± 1.39 | 3.0 ± 1.87 | 3.4 | 3.46 ± 1.63 |
| CutMix | 3.2 ± 1.30 | 2.8 | 2.91 ± 1.37 | 3.6 ± 1.14 | 3.0 | 2.88 ± 1.21 |
| Feat-Mix | 3.0 ± 1.87 | **2.4** | 2.50 ± 1.03 | 3.4 ± 1.52 | 3.2 | 2.38 ± 1.25 |
| Hid-Mix | **2.4 ± 1.34** | 2.6 | 2.24 ± 1.00 | **2.0 ± 1.22** | **2.4** | 2.36 ± 1.03 |

- Spearman vs paper: FTT +0.56, ExcelFormer +0.15 (48 small: 0.6 / 0.8).
- **Hid-Mix tốt nhất ở cả 2 backbone** (paper: Hid-Mix tốt nhất với FTT, gần hoà Feat-Mix với ExcelFormer).
  ExcelFormer Hid-Mix thắng N/A 3/5 dataset (higgs-small, house, jannis).
- **Feat-Mix không nổi bật trên large**: ExcelFormer Feat-Mix 3.4, thắng N/A chỉ 2/5 (california, higgs-small); trên
  48 small Feat-Mix đứng đầu (2.71).
- Mixup thắng rõ trên house (regression) nhưng kém nhất trên california và eye ở cả 2 backbone.
- Chênh lệch test giữa các DA nhỏ (thường < 0.01 AUC/ACC, < 0.03 RMSE), std rank 1.1–1.9 trên 5 dataset: so hướng,
  không so giá trị.
- Kết luận: large ủng hộ Hid-Mix (giống paper), nhưng lợi thế của Feat-Mix ở paper không lặp lại trên 5 dataset này.

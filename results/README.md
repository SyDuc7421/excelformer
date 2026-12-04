# Kết quả thực nghiệm (bản cuối)

48 dataset small × 5 seed (Exp 2a, 2b large: 5 dataset × 3 seed), đều 0 lỗi. Phân tích ở `EXPERIMENTS.md` mục 7.

| Thư mục | Thực nghiệm | File |
|---|---|---|
| `exp1a/` | Exp 1a — Table 1 (15 mô hình) | `exp1_gbdt_small.csv` (CPU, 960 dòng), `exp1_nn_small.csv` (GPU, 2640 dòng), `exp1_small_per_dataset.csv` (trung bình 5 seed), `rank_table1_final.txt` (bảng rank so với paper) |
| `exp2/` | Exp 2a — Table 4, Exp 2b — Table 5 (patience 32) | `exp2a_ablation_arch.csv` (1440 dòng), `exp2b_ablation_da.csv` (2400 dòng), `exp2a_ablation_arch_large.csv` (Exp 2a trên 5 dataset large × 3 seed, 90 dòng), `exp2b_ablation_da_large.csv` (Exp 2b trên 5 dataset large × 3 seed, 150 dòng) |

Không đưa vào: Exp 1b (chưa xong), các lần chạy cũ trên 18 dataset / patience 200, lần chạy kiểm chứng,
dòng NaN của lần chạy GBDT bị lỗi, log.

# Kết quả thực nghiệm (bản cuối)

Mỗi thực nghiệm một thư mục. Số thứ tự thực nghiệm theo báo cáo (trong code và `EXPERIMENTS.md` cũ: 1a = Experiment 1, 1b = Experiment 2, 2a = Experiment 3, 2b = Experiment 4).
Phân tích ở `EXPERIMENTS.md`. Log, tham số đã tune và `optuna.db` nằm ở `raw/` (chỉ có ở máy local, không đưa lên git).

| Thư mục | Thực nghiệm | File |
|---|---|---|
| `exp1_small_table/` | Experiment 1 — Table 1, 48 small table × 5 seed, 15 mô hình | `exp1_gbdt_small.csv` (CPU, 960 dòng), `exp1_nn_small.csv` (GPU, 2640 dòng), `exp1_small_per_dataset.csv` (trung bình 5 seed), `rank_table1_final.txt` (bảng rank so với paper) |
| `exp2_large_table/` | Experiment 2 — Table 2, 6 large table (eye, california, house, Brazilian_houses, credit, sulfur) × 3 seed, 10 mô hình | `exp2_large_merged.csv` (180 dòng), `exp2_large_rank.txt` (average rank ± std và score từng dataset) |
| `exp3_ablation_arch/` | Experiment 3 — Table 4 (patience 32) | `exp3_arch_small.csv` (48 small × 5 seed, 1440 dòng), `exp3_arch_large.csv` (eye, california, house, jannis, higgs-small × 3 seed, 90 dòng) |
| `exp4_ablation_da/` | Experiment 4 — Table 5 (patience 32) | `exp4_da_small.csv` (48 small × 5 seed, 2400 dòng), `exp4_da_large.csv` (5 large × 3 seed, 150 dòng) |

Không đưa vào: các lần chạy cũ trên 18 dataset / patience 200, dòng NaN của lần chạy GBDT bị lỗi.

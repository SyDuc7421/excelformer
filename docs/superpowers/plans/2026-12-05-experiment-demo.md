# Experiment Demo Dashboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** một file `demo/index.html` offline trình bày kết quả 4 experiment.
**Architecture:** `build_demo.py` đọc CSV, tính rank, kiểm tra với số trong báo cáo, nhúng JSON vào `demo_template.html`
(HTML + CSS + SVG + JavaScript thuần) rồi ghi `demo/index.html`.
**Tech Stack:** Python (pandas, pytest qua `uv run`), vanilla JS.
**Spec:** `docs/superpowers/specs/2026-12-05-experiment-demo-design.md`

## Global Constraints
- Không CDN, không request mạng; mở bằng `file://`.
- Tiếng Việt, thuật ngữ CS tiếng Anh; "paper", "our experiment", "small table", "large table".
- Số hiển thị 2 chữ số thập phân cho rank, dấu phẩy thập phân; score 4 chữ số.
- Rank: mean test qua seed, rank từng dataset (cao hơn tốt hơn, tie lấy trung bình), mean ± std (ddof=1).
- Không train. Không commit nếu user chưa yêu cầu (thay bước Commit).

## Review Focus
- Dataset/model Exp 2 chưa đủ 3 seed: không được hiện như đã đủ (test `test_exp2_only_complete`).
- Tên dataset có `[ ]`, dấu cách: dropdown và JSON giữ nguyên, `</` trong JSON được escape (test `test_html_offline`).
- Thiếu file CSV Kaggle: build vẫn chạy, dataset đó ghi "chưa hoàn tất".
- Dòng test rỗng/NaN: bỏ, không tính là seed.
- Bỏ dataset trùng: chỉ đổi Exp 1, nút tắt trả về đúng số 48.

## Task 1: Data và rank
**Files:** Create `build_demo.py`, `test_build_demo.py`.
**Interfaces (Produces):**
- `load_runs(paths: list[str]) -> pd.DataFrame` (cột dataset, model, seed, test; bỏ NaN, bỏ file không tồn tại, dedup (dataset,model,seed) giữ dòng sau)
- `rank_table(runs: pd.DataFrame, models: list[str]) -> dict[str, tuple[float, float]]`
- `win_tie_loss(runs, variant: str, base: str) -> tuple[int, int, int]`
- `complete_datasets(runs, models: list[str], seeds: int) -> list[str]`
- `build_data() -> dict` keys: `summary, exp1, exp2, exp3, exp4, dedup`
- `verify(data) -> None` raise `AssertionError` khi lệch số báo cáo
- [ ] Viết test: 
  `test_exp1_ranks`: Feat-Mix column, ExcelFormer == (3.67, 2.26) sau round 2, CatBoost (t) == (3.99, 2.84), n=48;
  `test_exp34`: +SPA small (2.94,1.49); SPA thắng baseline 31/48; ExcelFormer Hid-Mix large (2.00,1.22);
  `test_exp2_only_complete`: "eye" in complete; "jannis","higgs-small" not in; GBDT scores có đủ 5 dataset;
  `test_dedup`: n == 47; số n=48 giữ nguyên.
- [ ] Chạy `uv run -q --with pandas --with pytest pytest -q test_build_demo.py`, thấy FAIL (no module).
- [ ] Viết `build_demo.py`; số paper và bảng kết luận chép từ báo cáo; `verify` so toàn bộ Table 5.1, 5.3, 5.4 cột "our".
- [ ] Chạy lại test: PASS.

## Task 2: Trang HTML
**Files:** Create `demo_template.html`; modify `build_demo.py`; output `demo/index.html`.
**Interfaces:** `render(data: dict, template: str) -> str` thay `/*DATA*/null` bằng JSON; `main()` = build, verify, render, ghi file.
- [ ] Test `test_html_offline`: không có `http://`/`https://` ngoài namespace SVG; không còn `/*DATA*/null`;
  đúng một `</script>`; tên "[UCI]Breast Cancer Coimbra" có trong output.
- [ ] Chạy test, thấy FAIL.
- [ ] Viết template: 6 tab theo spec; table (rank tốt nhất in đậm) + bar chart SVG có tooltip; dropdown dataset ở Exp 1
  (mean, std, 5 điểm seed của 15 mô hình, sắp giảm dần); Exp 2 nhãn "chưa hoàn tất"; nút bỏ dataset trùng.
- [ ] `uv run -q --with pandas python build_demo.py` ghi `demo/index.html`; test PASS.
- [ ] Mở trong Chrome, bấm qua mọi tab, đổi dropdown và nút dedup, console không lỗi.

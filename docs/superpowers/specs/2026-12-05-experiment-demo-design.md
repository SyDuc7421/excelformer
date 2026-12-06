# Demo kết quả thực nghiệm ExcelFormer: dashboard HTML offline (bản thiết kế ngắn)

## Mục đích
Trình chiếu kết quả các experiment khi báo cáo môn học, không train gì thêm (không đủ resource).
Người xem thấy paper đạt gì, our experiment đạt gì, và xem được số của từng dataset.

## Phạm vi
- **Mục tiêu:** một file `demo/index.html`, mở bằng trình duyệt, không cần mạng, server hay Python.
- **Không làm:** train / inference trực tiếp, upload dữ liệu, backend, deploy lên web, thí nghiệm cột nhiễu.
- **Coi là thất bại nếu:** số trên demo lệch với báo cáo; kết quả chưa đủ được trình bày như đã đủ;
  mất mạng thì trang hỏng.

## Các cách đã xét
| Cách | Được | Mất |
|---|---|---|
| A. Notebook chạy sẵn output | thấy code tính rank, làm nhanh | ít tương tác |
| **B. Dashboard HTML offline (đã chọn)** | trình chiếu đẹp, bấm là xem | tốn công hơn, code tính toán bị ẩn |
| C. Chỉ chèn biểu đồ vào slide | nhanh nhất | không còn là demo |

Tôi đề xuất A; bạn chọn B.

## Nội dung (mỗi mục một tab)
1. **Tổng quan:** bảng "kết luận của paper / our experiment / tái lập?" (mục 6 báo cáo).
2. **Experiment 1 (Table 1, 48 small table):** rank ± std paper và our cho 3 cấu hình ExcelFormer; biểu đồ cột;
   chọn dataset để xem score từng mô hình qua 5 seed.
3. **Experiment 2 (Table 2, large table), ghi rõ "chưa hoàn tất":** rank của paper; score GBDT trên 5 dataset;
   score đủ 10 mô hình chỉ cho dataset đã xong (hiện là eye). Không tính average rank của our.
4. **Experiment 3 (Table 4):** rank 6 variant (paper, small, large); số dataset mỗi variant thắng / hòa / thua baseline.
5. **Experiment 4 (Table 5):** rank 5 phương pháp augmentation trên 2 kiến trúc (paper, small, large).
6. **Bỏ dataset trùng:** `forest_fires` và `Forest-Fire-Area` giống hệt nhau (GBDT cho cùng score ở cả 20 run).
   Nút bật/tắt: tính lại rank Experiment 1 trên 47 dataset, hiện thay đổi so với 48.

## Cách làm (quyết định của tôi, sửa được)
- `build_demo.py` đọc CSV trong `results/` (Experiment 2 cũng nằm trong `results/exp2_large_table/`), tính sẵn rank, nhúng dữ liệu
  vào HTML. Biểu đồ vẽ bằng SVG + JavaScript thuần, không CDN.
- Số của paper chép từ báo cáo vào script.
- Rank tính như báo cáo: trung bình qua seed, xếp hạng từng dataset, rồi mean ± sample std.
- Tiếng Việt, giữ thuật ngữ CS tiếng Anh; dùng "paper", "our experiment", "small table", "large table".
- Kiểm tra: script so rank tính được với `results/exp1_small_table/rank_table1_final.txt` và số Table 4, 5 trong báo cáo;
  lệch thì build lỗi. Mở trang trong trình duyệt, bấm qua mọi tab.
- Chạy lại script sẽ lấy thêm kết quả Kaggle (house, california) nếu về kịp.

## Để người build quyết
Bố cục, màu, kiểu biểu đồ.

## Ngoài phạm vi, cần bạn quyết sau
Slide "4.4 · Demo" còn mô tả demo chạy code chính thức và thí nghiệm cột nhiễu (bảng trống). Deck do teammate
sở hữu; bản thiết kế này không sửa slide.

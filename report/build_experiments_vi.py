"""Section 4 (Experiments), Vietnamese draft: writes a two-column HTML (printed to PDF) and an editable DOCX.
Run: uv run -q --with python-docx python report/build_experiments_vi.py"""
import html, re, subprocess
from pathlib import Path
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = Path(__file__).resolve().parent
B = []  # content blocks, shared by both writers
def h1(t): B.append(("h1", t))
def h2(t): B.append(("h2", t))
def p(t): B.append(("p", t))          # **bold run-in**, *italic*
def eq(t, n): B.append(("eq", t, n))
def table(caption, head, rows, note="", wide=True, rules=()): B.append(("table", caption, head, rows, note, wide, tuple(rules)))

def _mean(c): return float(c.replace("*", "").replace("_", "").split(" ")[0].replace(",", "."))
def mark(rows, cols, groups=None):
    """Paper style: lowest rank in bold, second lowest underlined (__x__), per column and per row group."""
    for g in (groups or [range(len(rows))]):
        for j in cols:
            vals = sorted({_mean(rows[i][j]) for i in g})
            for i in g:
                c = rows[i][j].replace("*", "")
                v = _mean(c)
                rows[i][j] = f"**{c}**" if v == vals[0] else (f"__{c}__" if len(vals) > 1 and v == vals[1] else c)
    return rows

h1("4 Thực nghiệm")
p("Phần này trình bày việc tái lập các thực nghiệm chính của ExcelFormer. Our experiment tập trung vào ba câu hỏi: "
  "(i) ExcelFormer với default hyperparameter có cạnh tranh được với GBDT và các DNN đã tuning hay không; "
  "(ii) mỗi component SPA, IAI, GLU đóng góp thế nào; (iii) Feat-Mix và Hid-Mix có tốt hơn Mixup và CutMix hay không.")

h2("4.1 Datasets")
p("Paper đánh giá trên 96 small table và 21 large table. Do giới hạn tài nguyên tính toán, our experiment sử dụng "
  "48 small table (24 binary classification, 24 regression; 61–632 training sample, 3–108 feature) và tám large table "
  "(Bảng 1). Experiment 2 dùng sáu large table đã chạy đủ 10 mô hình × 3 seed; hai large table jannis và higgs-small, "
  "cùng eye, california và house, được dùng cho các ablation study (Experiment 3 và 4). Dữ liệu và train / validation / test split (64% / 16% / 20%) "
  "lấy từ bản tác giả công bố trên Hugging Face và được giữ cố định cho mọi run. Numerical feature đã được chuẩn hóa "
  "bằng quantile transformation; categorical feature được mã hóa bằng CatBoost Encoder fit trên train set. Feature được "
  "sắp xếp giảm dần theo mutual information (MI) với label, và MI đã normalize được dùng làm feature importance cho Feat-Mix.")
table("Bảng 1: Tám large table. Exp 2: so sánh với paper (Bảng 3); Exp 3–4: ablation study.", [["Dataset", "Task", "Train", "Feature", "Metric", "Dùng cho"]],
      [["eye", "Multiclass", "6.998", "26", "Accuracy", "Exp 2, 3, 4"], ["california", "Regression", "13.209", "8", "nRMSE", "Exp 2, 3, 4"],
       ["house", "Regression", "14.581", "16", "nRMSE", "Exp 2, 3, 4"], ["Brazilian_houses", "Regression", "6.842", "8", "nRMSE", "Exp 2"],
       ["credit", "Binary", "10.696", "10", "AUC", "Exp 2"], ["sulfur", "Regression", "6.451", "6", "nRMSE", "Exp 2"], ["jannis", "Multiclass", "53.588", "54", "Accuracy", "Exp 3, 4"],
       ["higgs-small", "Binary", "62.751", "28", "AUC", "Exp 3, 4"]], wide=False)

h2("4.2 Thiết lập thực nghiệm và đánh giá")
p("**Baselines.** Chín baseline gồm hai GBDT (XGBoost, CatBoost), năm DNN đã tuning (MLP, FT-Transformer (FTT), DCN v2, "
  "AutoInt, SAINT) và hai mô hình TransTab, XTab ở default configuration. XTab fine-tune từ backbone pretrained được công bố; "
  "TransTab không có checkpoint pretrained công khai nên được train từ đầu. Ký hiệu (d) chỉ default hyperparameter, "
  "(t) chỉ hyperparameter được tuning trên validation set.")
p("**Cấu hình ExcelFormer.** Mô hình gồm 3 layer, embedding dimension d = 256, 32 attention head, attention dropout 0,3, "
  "optimizer AdamW với learning rate 1e-4, không weight decay, warm-up 10 epoch rồi cosine schedule, tối đa 500 epoch; "
  "batch size phụ thuộc số feature. Feat-Mix và Hid-Mix lấy mixing ratio từ Beta(0,5; 0,5) và áp dụng cho mọi training batch. "
  "Cấu hình (d) trong Experiment 1 dùng early stopping patience 200 (giá trị trong script default của tác giả); "
  "No DA (t) và hai ablation study dùng patience 32 như paper mô tả. Implementation tuân theo source code chính thức "
  "ở những điểm source code khác paper (prediction head, phạm vi áp dụng IAI, cách chọn phần tử khi mixing).")
p("**Hyperparameter tuning và môi trường.** Mọi tuning dùng Optuna với 50 trial (paper dùng 500 trial cho GBDT). Ở Experiment 2, ExcelFormer có thêm hai setting tuning: Mix Tuned (t), chỉ tuning loại mixing và Beta, và Fully Tuned (t), tuning thêm các hyperparameter kiến trúc. "
  "GBDT được tuning riêng cho từng seed; DNN và ExcelFormer được tuning một lần cho mỗi dataset rồi dùng lại cho các seed. "
  "Search space theo paper và rtdl; search space của SAINT do our experiment đặt quanh default configuration. "
  "Neural network chạy trên Google Colab và Kaggle (GPU T4; một phần ablation trên large table dùng L4); GBDT chạy trên CPU. Các large table của Experiment 2 được chạy trên các session độc lập với cùng code. "
  "Small table dùng 5 seed (0–4), large table dùng 3 seed.")
p("**Evaluation metric.** Binary classification dùng AUC, multiclass classification dùng accuracy, regression dùng "
  "nRMSE = −RMSE; với cả ba, giá trị cao hơn là tốt hơn. Gọi r(m, i) là thứ hạng của mô hình m trên dataset i, "
  "tính từ test score trung bình qua các seed (rank 1 là tốt nhất; hai score bằng nhau nhận rank trung bình). "
  "Trên N dataset, average rank và sample standard deviation là")
eq("r̄(m) = (1/N) · Σᵢ r(m, i)", 1)
eq("s(m) = √[ Σᵢ (r(m, i) − r̄(m))² / (N − 1) ]", 2)
p("Do số dataset khác paper, giá trị rank tuyệt đối không so sánh trực tiếp được; việc đối chiếu dựa trên thứ tự xếp hạng, "
  "đo bằng Spearman rank correlation ρ. Ngoài ra, Wilcoxon signed-rank test (two-sided, ghép cặp theo dataset, chưa hiệu chỉnh "
  "multiple comparison) được dùng trên small table để kiểm tra ý nghĩa thống kê của chênh lệch giữa hai mô hình.")

h2("4.3 Experiment 1: tái lập kết quả trên small table")
p("Mỗi setting của ExcelFormer được xếp hạng cùng chín baseline (10 mô hình). Bảng 2 đối chiếu kết quả tái lập với paper.")
t1 = [("XGBoost (t)", "4,71 ± 2,89", "4,20 ± 2,76", "4,78 ± 2,84", "4,21 ± 2,70", "4,75 ± 2,92", "4,29 ± 2,73"),
      ("CatBoost (t)", "**3,84 ± 2,90**", "4,61 ± 2,73", "4,01 ± 2,84", "4,57 ± 2,69", "**3,91 ± 2,95**", "4,63 ± 2,68"),
      ("FTT (t)", "4,38 ± 2,14", "4,32 ± 2,36", "4,56 ± 2,26", "4,35 ± 2,35", "4,50 ± 2,17", "4,41 ± 2,25"),
      ("MLP (t)", "5,17 ± 2,64", "5,23 ± 2,31", "5,30 ± 2,57", "5,27 ± 2,34", "5,20 ± 2,61", "5,26 ± 2,32"),
      ("DCN v2 (t)", "5,62 ± 3,05", "6,01 ± 2,78", "5,67 ± 3,07", "5,96 ± 2,75", "5,71 ± 3,05", "5,99 ± 2,27"),
      ("AutoInt (t)", "5,47 ± 2,32", "5,70 ± 2,61", "5,67 ± 2,17", "5,78 ± 2,51", "5,53 ± 2,35", "5,77 ± 2,56"),
      ("SAINT (t)", "6,16 ± 2,71", "5,48 ± 2,59", "6,30 ± 2,68", "5,48 ± 2,55", "6,26 ± 2,73", "5,56 ± 2,56"),
      ("TransTab (d)", "7,17 ± 2,68", "6,78 ± 2,52", "7,24 ± 2,66", "6,80 ± 2,59", "7,20 ± 2,71", "6,82 ± 2,57"),
      ("XTab (d)", "7,76 ± 2,41", "8,56 ± 2,20", "7,88 ± 2,34", "8,68 ± 2,19", "7,83 ± 2,42", "8,67 ± 2,19"),
      ("ExcelFormer", "4,73 ± 2,56", "4,11 ± 2,68", "3,59 ± 2,27", "3,91 ± 2,60", "4,11 ± 2,08", "3,62 ± 2,59")]
t1 = [[c.replace("*", "") for c in r] for r in t1]
table("Bảng 2: Average rank ± std trên small table (thấp hơn là tốt hơn). Our: 48 dataset; Paper: 96 dataset. "
      "In đậm: tốt nhất; gạch chân: tốt thứ hai trong cột. Hàng ExcelFormer ứng với setting ghi ở đầu cột.",
      [["Mô hình", "No DA (t)", "", "Feat-Mix (d)", "", "Hid-Mix (d)", ""],
       ["", "Our", "Paper", "Our", "Paper", "Our", "Paper"]], mark([list(r) for r in t1], range(1, 7)))
p("**Kết quả chính.** Trong paper, ExcelFormer đạt rank 1 ở cả ba setting. Our experiment tái lập được kết luận này với "
  "Feat-Mix (d): ExcelFormer đạt 3,59, đứng trên CatBoost (t) (4,01). Chênh lệch có ý nghĩa thống kê ở mức 0,05 so với "
  "FTT (t) (thắng 32/48 dataset, p = 0,035) và XGBoost (t) (thắng 27/48, hòa 1, p = 0,047), nhưng không có ý nghĩa so với "
  "CatBoost (t) (thắng 27/48, p = 0,51). Với Hid-Mix (d), ExcelFormer đạt rank 2 (4,11) sau CatBoost (t) (3,91).")
p("**Khác biệt so với paper.** ExcelFormer No DA (t) chỉ đạt rank 4 (4,73), sau CatBoost (t), FTT (t) và XGBoost (t). "
  "Một giả thuyết chưa được kiểm chứng là patience 32 khiến training dừng quá sớm trên small table, nơi mỗi epoch thường "
  "chỉ gồm một batch. Đối thủ mạnh nhất trong our experiment là CatBoost (t), trong khi ở paper là XGBoost (t); "
  "SAINT giảm từ rank 6 xuống rank 8.")
p("**Mức độ nhất quán.** Thứ tự xếp hạng tương quan cao với paper (ρ = 0,84 cho No DA (t); 0,91 cho Feat-Mix (d); "
  "0,88 cho Hid-Mix (d)), và độ phân tán của rank (2,1–3,1) gần với paper (2,2–2,8). Standard deviation lớn so với khoảng cách "
  "giữa các mô hình đứng đầu cho thấy không mô hình nào thắng nhất quán trên mọi dataset.")

h2("4.4 Experiment 2: so sánh trên large table")
p("Experiment này so sánh mười mô hình của Table 2 trong paper (XGBoost và CatBoost ở (d) và (t); FTT ở (d) và (t); "
  "ExcelFormer với Feat-Mix (d), Hid-Mix (d), Mix Tuned (t) và Fully Tuned (t)) trên sáu large table (Bảng 1, Exp 2), "
  "3 seed. Paper đo trên 21 large table, nên Bảng 3 đối chiếu thứ tự xếp hạng.")
t2 = [["default hyperparameter", "XGBoost", "9,50 ± 0,84", "8,52 ± 1,86"], ["^", "CatBoost", "3,50 ± 2,59", "7,52 ± 2,44"],
      ["^", "FTT", "6,17 ± 1,60", "6,71 ± 1,74"], ["^", "Excel w/ Feat-Mix", "7,67 ± 1,51", "6,62 ± 2,44"],
      ["^", "Excel w/ Hid-Mix", "5,67 ± 2,58", "4,76 ± 1,95"],
      ["hyperparameter fine-tuned", "XGBoost", "6,17 ± 2,64", "4,29 ± 2,59"], ["^", "CatBoost", "1,67 ± 0,82", "6,24 ± 2,39"],
      ["^", "FT-T", "4,67 ± 3,01", "5,19 ± 2,60"], ["^", "Excel (Mix Tuned)", "5,25 ± 2,32", "2,38 ± 1,53"],
      ["^", "Excel (Fully Tuned)", "4,75 ± 2,82", "2,05 ± 1,40"]]
mark(t2, (2, 3), [range(0, 5), range(5, 10)])
table("Bảng 3: Average rank ± std trên large table (thấp hơn là tốt hơn), trình bày theo Table 2 của paper. Our: 6 dataset; Paper: 21 dataset. "
      "In đậm: tốt nhất; gạch chân: tốt thứ hai trong từng nhóm setting.",
      [["Setting", "Model", "Rank (mean ± std)", ""], ["", "", "Our", "Paper"]], t2, wide=False, rules=(5,))
p("**Kết quả chính.** Trong paper, hai setting đã tuning của ExcelFormer đứng đầu (Fully Tuned 2,05; Mix Tuned 2,38) và "
  "đều vượt XGBoost (t) (4,29). Our experiment không tái lập kết luận này: CatBoost (t) đứng đầu (1,67), tiếp theo là "
  "CatBoost (d) và FTT (t); ExcelFormer Fully Tuned đứng thứ tư (4,75) và Mix Tuned thứ năm (5,25). Fully Tuned chỉ đạt rank 1 "
  "trên eye (accuracy 0,786, so với 0,752 của CatBoost (t)); trên năm dataset còn lại nó xếp từ 3,5 đến 9.")
p("**Khác biệt so với paper.** CatBoost mạnh hơn paper rõ rệt (CatBoost (t) rank 1 so với rank 6 trong paper); "
  "XGBoost (d) vẫn xếp cuối ở cả hai. Trong họ ExcelFormer, thứ tự (t) tốt hơn (d) được giữ lại: Fully Tuned và Mix Tuned "
  "đứng trên Hid-Mix (d) (5,67) và Feat-Mix (d) (7,67). Hid-Mix (d) vượt FTT (d) (6,17) như trong paper, còn Feat-Mix (d) thì không.")
p("**Mức độ nhất quán.** Thứ tự xếp hạng tương quan yếu với paper (ρ = 0,24). Với N = 6, standard deviation của rank lớn "
  "(0,8–3,0) và chênh lệch giữa các mô hình nhỏ trên một số dataset (credit: AUC từ 0,848 đến 0,854), nên rank trên từng dataset "
  "dễ bị nhiễu và kết quả chỉ nên đọc như xu hướng. Kết luận chắc chắn hơn cần nhiều large table và nhiều trial tuning hơn.")

h2("4.5 Experiment 3: ablation study kiến trúc")
p("Experiment này bật lần lượt SPA, IAI và GLU trên baseline dùng full attention, không data augmentation. "
  "Ở các variant không có GLU, cả embedding layer và feed-forward network dạng GLU được thay bằng linear embedding và "
  "feed-forward network thông thường. Paper không nêu Table 4 được đo trên nhóm dataset nào, nên our experiment báo cáo "
  "cả 48 small table và 5 large table (eye, california, house, jannis, higgs-small; Bảng 4).")
Y, N = "✓", "–"
t4 = [[N, N, N, "3,55 ± 1,76", "4,20 ± 1,30", "4,31 ± 0,94"], [N, Y, N, "3,56 ± 1,46", "3,60 ± 0,55", "3,87 ± 1,58"],
      [Y, N, N, "2,92 ± 1,48", "2,40 ± 1,34", "3,73 ± 2,04"], [N, N, Y, "4,06 ± 1,93", "5,80 ± 0,45", "3,71 ± 1,52"],
      [Y, Y, N, "3,46 ± 1,66", "1,60 ± 0,55", "2,45 ± 1,60"], [Y, Y, Y, "3,45 ± 1,80", "3,40 ± 2,07", "2,31 ± 1,46"]]
table("Bảng 4: Ablation study kiến trúc, average rank ± std của 6 variant. In đậm: tốt nhất; gạch chân: tốt thứ hai trong cột.",
      [["Component", "", "", "Rank (mean ± std)", "", ""], ["SPA", "IAI", "GLU", "Our: 48 small", "Our: 5 large", "Paper"]],
      mark(t4, (3, 4, 5)), wide=False)
p("**SPA và IAI.** Trên small table, SPA là component có lợi rõ nhất: +SPA vượt baseline trên 31/48 dataset, tuy p = 0,053 "
  "nằm sát và chưa đạt ngưỡng 0,05. IAI riêng lẻ không cải thiện baseline (3,56 so với 3,55). Trên large table, cả +SPA và "
  "+IAI đều vượt baseline trên 4/5 dataset, còn SPA + IAI vượt trên 5/5 dataset và đạt rank tốt nhất (1,60). "
  "Giá trị của baseline và +IAI trên large table cũng gần với paper.")
p("**GLU.** Lợi ích của GLU không được tái lập. +GLU xếp cuối ở cả small table (4,06; kém baseline trên 29/48 dataset, "
  "p = 0,054) và large table (5,80; kém baseline trên 5/5 dataset). Trên large table, các variant có GLU đạt best epoch sớm hơn "
  "(trung bình 38–39 so với 52–59). Nguyên nhân có thể là hội tụ nhanh rồi overfit, hoặc learning rate 1e-4 chưa phù hợp "
  "với GLU; our experiment chưa kiểm chứng hai giả thuyết này.")
p("**Full model.** Full model đạt rank 2 trên small table và rank 3 trên large table, trong khi paper xếp rank 1. "
  "Thứ tự sáu variant tương quan yếu đến trung bình với paper (ρ = 0,31 trên small; 0,43 trên large). Trên small table, "
  "full model so với baseline (25/48, p = 0,32) và so với SPA + IAI (p = 0,82) đều không có chênh lệch có ý nghĩa.")

h2("4.6 Experiment 4: ablation study data augmentation")
p("Năm phương pháp (không augmentation, Mixup, CutMix, Feat-Mix, Hid-Mix) được áp dụng cho hai backbone ở default "
  "configuration: FTT (ExcelFormer tắt SPA, IAI, GLU) và ExcelFormer. Rank được tính riêng cho từng backbone (Bảng 5).")
t5 = [["None", "3,35 ± 1,45", "3,40 ± 1,14", "3,28 ± 1,66", "3,25 ± 1,59", "3,00 ± 1,41", "3,68 ± 1,43"],
      ["Mixup", "2,91 ± 1,41", "3,00 ± 1,87", "3,80 ± 1,39", "3,00 ± 1,40", "3,00 ± 1,87", "3,46 ± 1,63"],
      ["CutMix", "3,00 ± 1,48", "3,20 ± 1,30", "2,91 ± 1,37", "3,11 ± 1,40", "3,60 ± 1,14", "2,88 ± 1,21"],
      ["Feat-Mix", "2,86 ± 1,21", "3,00 ± 1,87", "2,50 ± 1,03", "2,71 ± 1,39", "3,40 ± 1,52", "2,38 ± 1,25"],
      ["Hid-Mix", "2,88 ± 1,49", "2,40 ± 1,34", "2,24 ± 1,00", "2,93 ± 1,25", "2,00 ± 1,22", "2,36 ± 1,03"]]
table("Bảng 5: Ablation study data augmentation, average rank ± std của 5 phương pháp. In đậm: tốt nhất; gạch chân: tốt thứ hai trong cột.",
      [["Augmentation", "FT-Transformer", "", "", "ExcelFormer", "", ""],
       ["", "48 small", "5 large", "Paper", "48 small", "5 large", "Paper"]], mark(t5, range(1, 7)))
p("**Small table.** Feat-Mix và Hid-Mix đứng đầu ở cả hai backbone, đúng hướng với paper (ρ = 0,6 cho FTT; 0,8 cho "
  "ExcelFormer). Khác biệt đáng chú ý là Mixup trên FTT: paper báo cáo Mixup kém cả khi không augmentation (3,80), "
  "còn trong our experiment Mixup đạt 2,91, tốt hơn None.")
p("**Large table.** Hid-Mix đạt rank tốt nhất ở cả hai backbone. Feat-Mix không nổi bật trên năm dataset này, đặc biệt "
  "với ExcelFormer (3,40); tương quan thứ tự với paper là 0,56 (FTT) và 0,15 (ExcelFormer).")
p("**Ý nghĩa thống kê.** Chênh lệch giữa các phương pháp nhỏ. Trên 48 small table, không phương pháp nào vượt None một cách "
  "có ý nghĩa thống kê (nhỏ nhất p = 0,097, FTT Feat-Mix thắng 29/48 dataset). Do đó kết quả chỉ ủng hộ kết luận của paper "
  "về xu hướng, chưa đủ để khẳng định ưu thế của một phương pháp cụ thể.")

h2("4.7 Thảo luận")
p("Our experiment tái lập được ba xu hướng chính: ExcelFormer với Feat-Mix ở default configuration đứng đầu trên small table; "
  "SPA (và SPA kết hợp IAI trên large table) cải thiện performance; Feat-Mix và Hid-Mix nhìn chung tốt hơn khi không "
  "augmentation. Ba điểm chưa tái lập được là lợi ích của GLU, vị trí dẫn đầu của ExcelFormer khi không dùng data augmentation, và ưu thế của ExcelFormer đã tuning trên large table (Experiment 2), nơi CatBoost (t) đứng đầu.")
p("*Hạn chế.* Our experiment chỉ dùng 48/96 small table và 6/21 large table cho Experiment 2 và 5 large table cho các ablation; với năm dataset, rank dao động lớn. GBDT được "
  "tuning 50 trial thay vì 500, điều này có thể có lợi cho ExcelFormer. Seed (0–4) khác seed trong source code gốc. "
  "Search space của MLP và FTT lệch nhẹ so với rtdl, ảnh hưởng đến rank tương đối trong Bảng 2. Cấu hình (d) và No DA (t) "
  "dùng patience khác nhau, nên khoảng cách giữa các setting ExcelFormer không chỉ do data augmentation.")

# ---------- HTML / PDF ----------
def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"__(.+?)__", r"<u>\1</u>", t)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)

def spans(row):  # merge "" cells of a header row into colspans
    out = []
    for c in row:
        if c == "" and out and out[-1][0] != "": out[-1][1] += 1
        else: out.append([c, 1])
    return out

def html_table(cap, head, rows, note, wide, rules=()):
    h = "".join("<tr>" + "".join(f'<th colspan="{n}">{inline(c)}</th>' for c, n in spans(r)) + "</tr>" for r in head)
    body = []
    for i, r in enumerate(rows):
        cells = []
        for j, c in enumerate(r):
            if c == "^": continue
            n = 1
            while j == 0 and i + n < len(rows) and rows[i + n][0] == "^": n += 1
            cells.append(f'<td rowspan="{n}" class="set">{inline(c)}</td>' if n > 1 else f"<td>{inline(c)}</td>")
        body.append(f'<tr class="{"rule" if i in rules else ""}">' + "".join(cells) + "</tr>")
    return f'<figure class="{"wide" if wide else ""}"><figcaption>{inline(cap)}</figcaption><table><thead>{h}</thead><tbody>{"".join(body)}</tbody></table></figure>'

css = """@page{size:letter;margin:20mm 16mm}body{font:9.5pt/1.32 'Linux Libertine O','Libertinus Serif','Times New Roman',serif;margin:0;color:#000}
main{column-count:2;column-gap:8mm}h1{font-size:13pt;margin:0 0 6pt}h2{font-size:11pt;margin:9pt 0 4pt;break-after:avoid}
p{margin:0 0 3pt;text-align:justify;hyphens:auto}.eq{display:flex;justify-content:space-between;margin:4pt 0 4pt 8mm;font-style:italic}
.eq span:last-child{font-style:normal}.todo{color:#666;font-style:italic}figure{margin:6pt 0 9pt;break-inside:avoid}
figure.wide{column-span:all}figcaption{font-weight:bold;margin-bottom:4pt;text-align:justify}
table{margin:0 auto;border-collapse:collapse;font-size:8pt;border-top:1.2pt solid;border-bottom:1.2pt solid}
th{font-weight:normal;text-align:center;padding:2pt 5pt}thead tr:last-child th{border-bottom:.6pt solid}
thead tr:first-child:not(:last-child) th[colspan]:not([colspan="1"]){border-bottom:.4pt solid}td{padding:1.5pt 5pt;text-align:center;white-space:nowrap}td:first-child{text-align:left}td.set{text-align:center;vertical-align:middle;white-space:normal;max-width:24mm;border-right:.4pt solid}tr.rule td{border-top:.4pt solid}"""
parts = []
for x in B:
    k = x[0]
    if k in ("h1", "h2"): parts.append(f"<{k}>{inline(x[1])}</{k}>")
    elif k == "p": parts.append(f"<p>{inline(x[1])}</p>")
    elif k == "todo": parts.append(f'<p class="todo">{inline(x[1])}</p>')
    elif k == "eq": parts.append(f'<div class="eq"><span>{x[1]}</span><span>({x[2]})</span></div>')
    else: parts.append(html_table(*x[1:]))
page = OUT / "ExcelFormer_Experiments_vi.html"
page.write_text(f'<!doctype html><html lang="vi"><meta charset="utf-8"><style>{css}</style><body><main>{"".join(parts)}</main></body></html>', encoding="utf-8")

# ---------- DOCX ----------
d = Document()
sec = d.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2)
for name, size in (("Normal", 11), ("Heading 1", 14), ("Heading 2", 12)):
    s = d.styles[name]; s.font.name = "Times New Roman"; s.font.size = Pt(size)
    rf = s.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf.attrib): del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"): rf.set(qn(a), "Times New Roman")
    if name != "Normal": s.font.color.rgb = RGBColor(0, 0, 0); s.font.bold = True

def runs(par, t, size=None, bold=False):
    for seg in re.split(r"(\*\*.+?\*\*|__.+?__|\*.+?\*)", t):
        if not seg: continue
        b, u = seg.startswith("**"), seg.startswith("__")
        i = seg.startswith("*") and not b
        r = par.add_run(seg.strip("*_") if (b or i or u) else seg); r.bold = b or bold; r.italic = i; r.underline = u
        if size: r.font.size = Pt(size)

def border(cell, **edges):
    pr = cell._tc.get_or_add_tcPr(); bs = OxmlElement("w:tcBorders")
    for e in ("top", "bottom", "right"):
        if e in edges:
            el = OxmlElement(f"w:{e}"); el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(edges[e])); bs.append(el)
    pr.append(bs)

for x in B:
    k = x[0]
    if k in ("h1", "h2"): d.add_heading(x[1], int(k[1]))
    elif k in ("p", "todo"):
        par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        runs(par, x[1] if k == "p" else f"*{x[1]}*")
    elif k == "eq":
        par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(par, f"{x[1]}      ({x[2]})")
    else:
        cap, head, rows, note, wide, rules = x[1:]
        c = d.add_paragraph(); c.paragraph_format.keep_with_next = True; runs(c, cap, 10, True)
        tb = d.add_table(rows=len(head) + len(rows), cols=len(head[0])); tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        for ri, row in enumerate(head + rows):
            for ci, v in enumerate(row):
                cell = tb.cell(ri, ci); par = cell.paragraphs[0]; par.paragraph_format.space_after = 0
                par.paragraph_format.keep_with_next = ri < len(head) + len(rows) - 1
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                runs(par, v, 8.5)
                e = {}
                if ri == 0: e["top"] = 12
                if ri == len(head) - 1: e["bottom"] = 6
                if ri == len(head) + len(rows) - 1: e["bottom"] = 12
                if ri - len(head) in rules: e["top"] = 6
                if e: border(cell, **e)
        for ri, row in enumerate(head):
            ci = 0
            for v, n in spans(row):
                if n > 1:
                    a = tb.cell(ri, ci).merge(tb.cell(ri, ci + n - 1))
                    for extra in a.paragraphs[1:]: extra._p.getparent().remove(extra._p)
                ci += n
        if any(r[0] == "^" for r in rows):  # merge the Setting column vertically
            r0 = len(head); i = 0
            while i < len(rows):
                j = i
                while j + 1 < len(rows) and rows[j + 1][0] == "^": j += 1
                if j > i:
                    a = tb.cell(r0 + i, 0).merge(tb.cell(r0 + j, 0))
                    for extra in a.paragraphs[1:]: extra._p.getparent().remove(extra._p)
                    a.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                    a.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                i = j + 1
        d.add_paragraph().paragraph_format.space_after = 0
d.save(OUT / "ExcelFormer_Experiments_vi.docx")

subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless", "--disable-gpu",
                "--no-pdf-header-footer", f"--print-to-pdf={OUT / 'ExcelFormer_Experiments_vi.pdf'}", page.as_uri()],
               check=True, capture_output=True, timeout=90)
print("ok")

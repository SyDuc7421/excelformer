"""Section 4 (Experiments), compact Vietnamese version (about 2 pages): writes a two-column HTML (printed to PDF) and an editable DOCX.
Run: uv run -q --with python-docx python report/build_experiments_compact.py"""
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
h2("4.1 Dataset và thiết lập")
p("Paper đánh giá ExcelFormer trên 96 small table và 21 large table. Do giới hạn tài nguyên tính toán, our experiment chỉ sử dụng một tập con: "
  "48 small table (24 binary classification, 24 regression) cho Experiment 1, sáu large table (eye, california, house, Brazilian_houses, credit, sulfur) "
  "cho Experiment 2 và năm large table (eye, california, house, jannis, higgs-small) cho Experiment 3 và 4. "
  "Dữ liệu và split train / validation / test (64% / 16% / 20%) lấy từ bản tác giả công bố trên Hugging Face. "
  "Small table chạy 5 seed (0–4), large table chạy 3 seed. Metric là AUC (binary), accuracy (multiclass) và nRMSE (regression). "
  "Các mô hình được xếp hạng theo test score trung bình qua các seed; kết quả báo cáo dưới dạng average rank ± sample standard deviation, trong đó rank thấp hơn là tốt hơn. "
  "Vì số dataset khác paper, our experiment đối chiếu **thứ tự xếp hạng** (Spearman ρ) thay vì giá trị rank tuyệt đối.")
p("Cấu hình ExcelFormer tuân theo paper và source code chính thức (3 layer, d = 256, 32 attention head, AdamW, learning rate 1e-4). "
  "Ký hiệu (d) chỉ default hyperparameter; (t) chỉ hyperparameter được tuning bằng Optuna với 50 trial (paper dùng 500 trial cho GBDT). "
  "Early stopping patience là 200 ở Experiment 1 và 2 (giá trị mặc định trong script của tác giả) và 32 ở Experiment 3 và 4. "
  "Neural network được huấn luyện trên GPU (Google Colab, Kaggle) và GBDT chạy trên CPU.")

h2("4.2 Model performance và thảo luận")
t1 = [("XGBoost (t)", "4,71 ± 2,89", "4,20 ± 2,76", "4,78 ± 2,84", "4,21 ± 2,70", "4,75 ± 2,92", "4,29 ± 2,73"),
      ("CatBoost (t)", "3,84 ± 2,90", "4,61 ± 2,73", "4,01 ± 2,84", "4,57 ± 2,69", "3,91 ± 2,95", "4,63 ± 2,68"),
      ("FTT (t)", "4,38 ± 2,14", "4,32 ± 2,36", "4,56 ± 2,26", "4,35 ± 2,35", "4,50 ± 2,17", "4,41 ± 2,25"),
      ("MLP (t)", "5,17 ± 2,64", "5,23 ± 2,31", "5,30 ± 2,57", "5,27 ± 2,34", "5,20 ± 2,61", "5,26 ± 2,32"),
      ("DCN v2 (t)", "5,62 ± 3,05", "6,01 ± 2,78", "5,67 ± 3,07", "5,96 ± 2,75", "5,71 ± 3,05", "5,99 ± 2,27"),
      ("AutoInt (t)", "5,47 ± 2,32", "5,70 ± 2,61", "5,67 ± 2,17", "5,78 ± 2,51", "5,53 ± 2,35", "5,77 ± 2,56"),
      ("SAINT (t)", "6,16 ± 2,71", "5,48 ± 2,59", "6,30 ± 2,68", "5,48 ± 2,55", "6,26 ± 2,73", "5,56 ± 2,56"),
      ("TransTab (d)", "7,17 ± 2,68", "6,78 ± 2,52", "7,24 ± 2,66", "6,80 ± 2,59", "7,20 ± 2,71", "6,82 ± 2,57"),
      ("XTab (d)", "7,76 ± 2,41", "8,56 ± 2,20", "7,88 ± 2,34", "8,68 ± 2,19", "7,83 ± 2,42", "8,67 ± 2,19"),
      ("ExcelFormer", "4,73 ± 2,56", "4,11 ± 2,68", "3,59 ± 2,27", "3,91 ± 2,60", "4,11 ± 2,08", "3,62 ± 2,59")]
table("Bảng 1: Average rank ± std trên small table (Our: 48 dataset; Paper: 96 dataset). In đậm: tốt nhất; gạch chân: tốt thứ hai trong cột.",
      [["Mô hình", "No DA (t)", "", "Feat-Mix (d)", "", "Hid-Mix (d)", ""],
       ["", "Our", "Paper", "Our", "Paper", "Our", "Paper"]], mark([list(r) for r in t1], range(1, 7)))
p("**Small table.** Paper báo cáo ExcelFormer đạt rank 1 ở cả ba setting. Our experiment tái lập được kết quả này với Feat-Mix (d) (3,59 so với 4,01 của CatBoost (t)); "
  "chênh lệch có ý nghĩa thống kê so với FTT (t) (thắng 32/48 dataset, p = 0,035) và XGBoost (t) (p = 0,047), nhưng không có ý nghĩa so với "
  "CatBoost (t) (p = 0,51; Wilcoxon signed-rank, two-sided). Ngược lại, Hid-Mix (d) chỉ đạt rank 2 (4,11) sau CatBoost (t), và No DA (t) đạt rank 4 (4,73), "
  "nên hai setting này không được tái lập. Thứ tự xếp hạng tương quan chặt với paper (ρ = 0,84–0,91).")

t2 = [["default hyperparameter", "XGBoost", "9,50 ± 0,84", "8,52 ± 1,86"], ["^", "CatBoost", "3,50 ± 2,59", "7,52 ± 2,44"],
      ["^", "FTT", "6,17 ± 1,60", "6,71 ± 1,74"], ["^", "Excel w/ Feat-Mix", "7,67 ± 1,51", "6,62 ± 2,44"],
      ["^", "Excel w/ Hid-Mix", "5,67 ± 2,58", "4,76 ± 1,95"],
      ["hyperparameter fine-tuned", "XGBoost", "6,17 ± 2,64", "4,29 ± 2,59"], ["^", "CatBoost", "1,67 ± 0,82", "6,24 ± 2,39"],
      ["^", "FT-T", "4,67 ± 3,01", "5,19 ± 2,60"], ["^", "Excel (Mix Tuned)", "5,25 ± 2,32", "2,38 ± 1,53"],
      ["^", "Excel (Fully Tuned)", "4,75 ± 2,82", "2,05 ± 1,40"]]
mark(t2, (2, 3), [range(0, 5), range(5, 10)])
table("Bảng 2: Average rank ± std trên large table (Our: 6 dataset; Paper: 21 dataset), theo Table 2 của paper. In đậm: tốt nhất; gạch chân: tốt thứ hai trong từng nhóm.",
      [["Setting", "Model", "Rank (mean ± std)", ""], ["", "", "Our", "Paper"]], t2, wide=False, rules=(5,))
p("**Large table.** Trong paper, hai setting đã tuning của ExcelFormer dẫn đầu (Fully Tuned 2,05; Mix Tuned 2,38). Our experiment không tái lập kết quả này: "
  "CatBoost (t) xếp đầu (1,67), trong khi Fully Tuned xếp thứ tư (4,75) và Mix Tuned xếp thứ năm (5,25); Fully Tuned chỉ đạt rank 1 trên eye. "
  "Hai xu hướng của paper vẫn được giữ lại: trong họ ExcelFormer, setting (t) tốt hơn (d), và Hid-Mix (d) vượt FTT (d). "
  "Do chỉ có 6 dataset, std của rank lớn (0,8–3,0) và ρ với paper chỉ đạt 0,24, nên các thứ hạng nên được diễn giải như xu hướng.")

h2("4.3 Ablation study")
Y, N = "✓", "–"
t4 = [[N, N, N, "3,55 ± 1,76", "4,20 ± 1,30", "4,31 ± 0,94"], [N, Y, N, "3,56 ± 1,46", "3,60 ± 0,55", "3,87 ± 1,58"],
      [Y, N, N, "2,92 ± 1,48", "2,40 ± 1,34", "3,73 ± 2,04"], [N, N, Y, "4,06 ± 1,93", "5,80 ± 0,45", "3,71 ± 1,52"],
      [Y, Y, N, "3,46 ± 1,66", "1,60 ± 0,55", "2,45 ± 1,60"], [Y, Y, Y, "3,45 ± 1,80", "3,40 ± 2,07", "2,31 ± 1,46"]]
table("Bảng 3: Ablation kiến trúc, average rank ± std của 6 variant. In đậm: tốt nhất; gạch chân: tốt thứ hai trong cột.",
      [["SPA", "IAI", "GLU", "Our: 48 small", "Our: 5 large", "Paper"]],
      mark(t4, (3, 4, 5)), wide=False)
p("**Kiến trúc.** SPA đem lại cải thiện rõ nhất trên small table (2,92; thắng baseline 31/48 dataset, p = 0,053, sát ngưỡng 0,05), "
  "còn SPA + IAI đạt rank tốt nhất trên large table (1,60), phù hợp với hướng của paper. Ngược lại, lợi ích của GLU không được tái lập: "
  "+GLU xếp cuối ở cả hai nhóm (4,06 và 5,80). Full model xếp thứ hai trên small table và thứ ba trên large table, trong khi paper xếp thứ nhất.")
t5 = [["None", "3,35 ± 1,45", "3,40 ± 1,14", "3,28 ± 1,66", "3,25 ± 1,59", "3,00 ± 1,41", "3,68 ± 1,43"],
      ["Mixup", "2,91 ± 1,41", "3,00 ± 1,87", "3,80 ± 1,39", "3,00 ± 1,40", "3,00 ± 1,87", "3,46 ± 1,63"],
      ["CutMix", "3,00 ± 1,48", "3,20 ± 1,30", "2,91 ± 1,37", "3,11 ± 1,40", "3,60 ± 1,14", "2,88 ± 1,21"],
      ["Feat-Mix", "2,86 ± 1,21", "3,00 ± 1,87", "2,50 ± 1,03", "2,71 ± 1,39", "3,40 ± 1,52", "2,38 ± 1,25"],
      ["Hid-Mix", "2,88 ± 1,49", "2,40 ± 1,34", "2,24 ± 1,00", "2,93 ± 1,25", "2,00 ± 1,22", "2,36 ± 1,03"]]
table("Bảng 4: Ablation data augmentation, average rank ± std của 5 phương pháp trên từng backbone. In đậm: tốt nhất; gạch chân: tốt thứ hai trong cột.",
      [["Augmentation", "FT-Transformer", "", "", "ExcelFormer", "", ""],
       ["", "48 small", "5 large", "Paper", "48 small", "5 large", "Paper"]], mark(t5, range(1, 7)))
p("**Data augmentation.** Feat-Mix và Hid-Mix đứng đầu trên small table ở cả hai backbone, nhất quán với paper; trên large table, Hid-Mix tốt nhất ở cả hai. "
  "Một khác biệt đáng chú ý là Mixup trên FTT: paper báo cáo Mixup kém hơn không augmentation (3,80 so với 3,28), trong khi our experiment ghi nhận 2,91 so với 3,35.")

h2("4.4 Kết luận")
p("Our experiment tái lập được ba xu hướng của paper: ExcelFormer với Feat-Mix (d) đứng đầu trên small table; SPA (và SPA + IAI trên large table) "
  "cải thiện performance; Feat-Mix và Hid-Mix tốt hơn Mixup và CutMix. Ba kết quả chưa được tái lập là lợi ích của GLU, vị trí dẫn đầu của ExcelFormer No DA (t) "
  "và ưu thế của ExcelFormer đã tuning trên large table, nơi CatBoost (t) xếp đầu. "
  "*Hạn chế:* our experiment chỉ dùng 48/96 small table và 5–6 large table với 3 seed, tuning 50 trial thay vì 500, và std của rank lớn; "
  "do đó các kết luận chỉ mang tính xu hướng.")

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
page = OUT / "ExcelFormer_Experiments_compact.html"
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
d.save(OUT / "ExcelFormer_Experiments_compact.docx")

subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless", "--disable-gpu",
                "--no-pdf-header-footer", f"--print-to-pdf={OUT / 'ExcelFormer_Experiments_compact.pdf'}", page.as_uri()],
               check=True, capture_output=True, timeout=90)
print("ok")


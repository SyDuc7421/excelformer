"""Build excelformer_cpu.ipynb and excelformer_gpu.ipynb from excelformer_repro.py.

Cell markers: `# %%` (code) or `# %% [markdown]`, optionally followed by a tag `cpu` or `gpu`.
Untagged cells go into both notebooks. `# !cmd` lines in code cells become `!cmd` (shell) lines.
Usage: python build_notebooks.py [--py]   (--py also writes excelformer_cpu.py / excelformer_gpu.py for testing)
"""
import json
import re
import sys

SRC = "excelformer_repro.py"
MARKER = re.compile(r"^# %%( \[markdown\])?(?: (cpu|gpu))?[ \t]*$", re.M)


def cells():
    src = open(SRC).read()
    marks = list(MARKER.finditer(src))
    for m, nxt in zip(marks, marks[1:] + [None]):
        body = src[m.end():nxt.start() if nxt else len(src)].strip("\n")
        yield bool(m.group(1)), m.group(2), body


def build(target):
    name = f"excelformer_{target}"
    nb_cells, py = [], []
    for is_md, tag, body in cells():
        if tag not in (None, target):
            continue
        if is_md:
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n")).strip()
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
        else:
            code = "\n".join(l[2:] if l.startswith("# !") else l for l in body.split("\n")).strip()
            nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                             "source": code.splitlines(keepends=True)})
            py.append(body)
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
            "accelerator": "GPU" if target == "gpu" else "None"}
    if target == "gpu":
        meta["colab"] = {"gpuType": "T4"}
    nb = {"cells": nb_cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    with open(f"{name}.ipynb", "w") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
    if "--py" in sys.argv:
        with open(f"{name}.py", "w") as fh:
            fh.write("\n\n".join(py) + "\n")
    print(f"{name}.ipynb: {len(nb_cells)} cells")


EXP1B_INTRO = """# ExcelFormer (KDD'24) reproduction — Exp 1b only (Table 2, large datasets)

Standalone notebook for **Colab or Kaggle** (GPU: T4 / P100 / L4). It runs the Table 2 models on the 5 large datasets
(eye, california, house, jannis, higgs-small) × 3 seeds and writes:

- `exp1_nn_large.csv`: ExcelFormer Feat-Mix (d), Hid-Mix (d), Mix Tuned (t), Fully Tuned (t), FTT (d), FTT (t)
  (`PARTS` contains `"nn"`)
- `exp1_gbdt_large.csv`: XGBoost / CatBoost (d) and (t) (`PARTS` contains `"gbdt"`, CPU-bound)
- `dnn_params.json`: the tuned hyperparameters (FTT (t), ExcelFormer Mix Tuned / Fully Tuned), tuned once per
  dataset with seed 0 and reused for seeds 1 and 2

Together with XGBoost / CatBoost (d), (t) these are the 10 rows of the paper's Table 2 (3 seeds here, 5 in the paper).

**How to run**
1. Set the GPU accelerator (Colab: Runtime → Change runtime type → T4/L4; Kaggle: Settings → Accelerator → GPU,
   Internet on).
2. Edit the cell **Run settings** below: `DATASETS_1B` (split the 5 datasets across machines if you have several)
   and `PARTS`.
3. Run all. Kaggle: use *Save Version → Save & Run All (Commit)* so it runs in the background up to 12 h; the
   CSVs end up in the *Output* tab.
4. Send back every `exp1_*_large.csv` and `dnn_params.json` from `RESULTS_DIR`.

**Resume**: a finished (dataset, model, seed) row is never re-run. Colab mounts Google Drive and writes to
`MyDrive/excelformer_repro`, so re-running after a disconnect continues where it stopped. On Kaggle, attach the
previous version's output (or any folder holding `exp1_*_large.csv`) as an input dataset: the cell *Resume* copies
the CSVs found under `/kaggle/input` into `RESULTS_DIR` before the runs start.

**Rough cost on a T4**: the three tunings (FTT (t), Mix Tuned, Fully Tuned: 50 trials each, seed 0 only)
dominate. eye / california / house: about 3–8 h per dataset; jannis and higgs-small: about 15–30 h per dataset
(each ExcelFormer trial there takes 10–30 min). Split the datasets across machines, e.g. one machine (or Kaggle
session chain) per dataset. Every tuning trial is stored in `optuna.db` and the tuned params in `dnn_params.json`: keep
both when resuming, then an interrupted tuning continues from its last finished trial.
"""

EXP1B_SETTINGS = '''# Run settings: edit these
DATASETS_1B = ["eye", "california", "house", "jannis", "higgs-small"]  # subset per machine, e.g. ["jannis"]
PARTS = ["nn"]   # "nn": ExcelFormer + FTT on GPU; add "gbdt" for XGBoost / CatBoost (CPU, slow on jannis/higgs)'''

EXP1B_RESUME = '''# Resume: copy earlier results (Kaggle input datasets, or files uploaded to /content) into RESULTS_DIR
import glob, shutil
for pattern in ["/kaggle/input/**/exp1_*_large.csv", "/kaggle/input/**/dnn_params.json", "/kaggle/input/**/optuna.db",
                "/content/exp1_*_large.csv", "/content/dnn_params.json", "/content/optuna.db"]:
    for f in glob.glob(pattern, recursive=True):
        dst = os.path.join(RESULTS_DIR, os.path.basename(f))
        if not os.path.exists(dst):
            shutil.copy(f, dst)
            print("resumed from", f)
print("RESULTS_DIR =", os.path.abspath(RESULTS_DIR), os.listdir(RESULTS_DIR))'''

EXP1B_LOAD = '''print(list_datasets("large").to_string())
large = load_datasets("large", set(DATASETS_1B))
print("large datasets loaded:", {k: (v["task"], len(v["splits"]["train"][2])) for k, v in large.items()})'''

EXP1B_DONE = '''# Summary of what is in RESULTS_DIR (send these CSVs back)
for f in ["exp1_nn_large.csv", "exp1_gbdt_large.csv"]:
    p = os.path.join(RESULTS_DIR, f)
    if os.path.exists(p):
        d = pd.read_csv(p)
        print(f, len(d), "rows,", d.test.isna().sum(), "failed")
        print(d.groupby(["dataset", "model"]).test.agg(["count", "mean"]).round(4).to_string(), "\\n")
try:  # Colab: download a zip of the results
    from google.colab import files  # type: ignore
    shutil.make_archive("exp1b_results", "zip", RESULTS_DIR)
    files.download("exp1b_results.zip")
except Exception:
    pass'''

EXP1B_SKIP = ("Experiment 1a — Table 1", "Experiment 2a", "Experiment 2b", "Experiment 3")


def build_exp1b():
    """Exp 1b only: untagged + cpu + gpu definition cells, without the small-dataset / Exp 2 / Exp 3 runs."""
    def code_cell(code):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": code.strip().splitlines(keepends=True)}

    def md_cell(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}

    nb_cells, py = [md_cell(EXP1B_INTRO)], []
    section = ""
    for is_md, tag, body in cells():
        if is_md:
            heading = next((l[5:] for l in body.split("\n") if l.startswith("# ## ")), None)
            if body.startswith("# # "):  # the cpu / gpu notebook intros
                continue
            if heading:
                section = heading
        if section.startswith(EXP1B_SKIP):
            continue
        if is_md:
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n")).strip()
            nb_cells.append(md_cell(text))
            continue
        code = "\n".join(l[2:] if l.startswith("# !") else l for l in body.split("\n")).strip()
        if "RUN_LARGE = False" in code:  # config cell: add the run settings, then the resume cell
            code = code.replace(next(l for l in code.split("\n") if l.startswith("RUN_LARGE = False")),
                                "RUN_LARGE = True")
            cs = [EXP1B_SETTINGS, code, EXP1B_RESUME]
        elif "small = load_datasets" in code:
            cs = [EXP1B_LOAD]
        elif "res_gbdt_small" in code:
            cs = ["\n".join(l for l in code.split("\n") if not l.startswith("res_gbdt_small"))]
        elif code.startswith("res_gbdt_large"):
            cs = ['if "gbdt" in PARTS:\n    ' + code]
        elif "res_nn_large" in code:
            cs = [code.replace("res_nn_large = run_grid(", 'res_nn_large = None\nif "nn" in PARTS:\n'
                               '    res_nn_large = run_grid(')]
        else:
            cs = [code]
        for c in cs:
            nb_cells.append(code_cell(c))
            py.append("\n".join(l for l in c.split("\n") if not l.startswith("!")))
    nb_cells.append(code_cell(EXP1B_DONE))
    py.append(EXP1B_DONE)
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
            "accelerator": "GPU", "colab": {"gpuType": "T4"}}
    nb = {"cells": nb_cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    with open("excelformer_exp1b.ipynb", "w") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
    if "--py" in sys.argv:
        with open("excelformer_exp1b.py", "w") as fh:
            fh.write("\n\n".join(py) + "\n")
    print(f"excelformer_exp1b.ipynb: {len(nb_cells)} cells")


for t in ("cpu", "gpu"):
    build(t)
build_exp1b()

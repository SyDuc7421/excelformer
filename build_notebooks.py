"""Build excelformer_cpu.ipynb and excelformer_gpu.ipynb from excelformer_repro.py.

Cell markers: `# %%` (code) or `# %% [markdown]`, optionally followed by a tag `cpu`, `gpu` or `test`.
Untagged cells go into every notebook; `test` cells only into excelformer_{cpu,gpu}_test.ipynb. `# !cmd` lines in code cells become `!cmd` (shell) lines.
Usage: python build_notebooks.py [--py]   (--py also writes excelformer_cpu.py / excelformer_gpu.py for testing)
"""
import json
import re
import sys

SRC = "excelformer_repro.py"
MARKER = re.compile(r"^# %%( \[markdown\])?(?: (cpu|gpu|test))?[ \t]*$", re.M)


def cells():
    src = open(SRC).read()
    marks = list(MARKER.finditer(src))
    for m, nxt in zip(marks, marks[1:] + [None]):
        body = src[m.end():nxt.start() if nxt else len(src)].strip("\n")
        yield bool(m.group(1)), m.group(2), body


def build(target, test=False):
    name = f"excelformer_{target}" + ("_test" if test else "")
    nb_cells, py = [], []
    for is_md, tag, body in cells():
        if tag not in (None, target) and not (tag == "test" and test):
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


for t in ("cpu", "gpu"):
    build(t)
    build(t, test=True)  # tiny-subset end-to-end check (cells tagged `test` override the config)

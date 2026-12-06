"""Slide 20 chart: number of datasets, paper vs our experiment -> report/slide20_dataset_chart.png
Run: uv run -q --with matplotlib python report/make_dataset_chart.py
Edit PAPER / OURS below, then in Google Slides select the old chart > Replace image > Upload from computer."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ["Small table", "Large table"]
PAPER = [96, 21]
OURS = [48, 6]          # large: 6 (Experiment 2); Experiment 3 and 4 use 5 other large tables
OUT = Path(__file__).resolve().parent / "slide20_dataset_chart.png"

fig, ax = plt.subplots(figsize=(6.0, 5.1), dpi=200)
w = 0.36
x = range(len(LABELS))
bars = [ax.bar([i - w / 2 for i in x], PAPER, w, color="#9FB0C9", label="Paper"),
        ax.bar([i + w / 2 for i in x], OURS, w, color="#C55A11", label="Our experiment")]
for group in bars:
    for b in group:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, int(b.get_height()),
                ha="center", fontsize=15, color="#222")
ax.set_xticks(list(x))
ax.set_xticklabels(LABELS, fontsize=16)
ax.set_ylim(0, max(PAPER) * 1.15)
ax.set_yticks([])
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=15, loc="upper right")
fig.tight_layout()
fig.savefig(OUT, facecolor="white")
print("saved", OUT)

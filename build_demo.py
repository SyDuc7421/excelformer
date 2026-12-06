"""Build demo/index.html, an offline dashboard of the saved experiment results.

Usage: uv run --with pandas python build_demo.py
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(ROOT, "demo_template.html")
OUTPUT = os.path.join(ROOT, "demo", "index.html")


def path(*parts):
    return os.path.join(ROOT, *parts)


COMPETITORS = ["XGBoost (t)", "CatBoost (t)", "FTT (t)", "MLP (t)", "DCN v2 (t)",
               "AutoInt (t)", "SAINT (t)", "TransTab (d)", "XTab (d)"]
EXCEL = {"No DA (t)": "ExcelFormer No-DA (t)", "Feat-Mix (d)": "ExcelFormer Feat-Mix (d)",
         "Hid-Mix (d)": "ExcelFormer Hid-Mix (d)"}
# paper Table 1, in the order COMPETITORS + ExcelFormer
PAPER1 = {
    "No DA (t)": [(4.20, 2.76), (4.61, 2.73), (4.32, 2.36), (5.23, 2.31), (6.01, 2.78), (5.70, 2.61), (5.48, 2.59), (6.78, 2.52), (8.56, 2.20), (4.11, 2.68)],
    "Feat-Mix (d)": [(4.21, 2.70), (4.57, 2.69), (4.35, 2.35), (5.27, 2.34), (5.96, 2.75), (5.78, 2.51), (5.48, 2.55), (6.80, 2.59), (8.68, 2.19), (3.91, 2.60)],
    "Hid-Mix (d)": [(4.29, 2.73), (4.63, 2.68), (4.41, 2.25), (5.26, 2.32), (5.99, 2.27), (5.77, 2.56), (5.56, 2.56), (6.82, 2.57), (8.67, 2.19), (3.62, 2.59)],
}
# our numbers as printed in the report, same order; the build fails if the CSVs give anything else
REPORT1 = {
    "No DA (t)": [(4.71, 2.89), (3.84, 2.90), (4.38, 2.14), (5.17, 2.64), (5.62, 3.05), (5.47, 2.32), (6.16, 2.71), (7.17, 2.68), (7.76, 2.41), (4.73, 2.56)],
    "Feat-Mix (d)": [(4.78, 2.84), (4.01, 2.84), (4.56, 2.26), (5.30, 2.57), (5.67, 3.07), (5.67, 2.17), (6.30, 2.68), (7.24, 2.66), (7.88, 2.34), (3.59, 2.27)],
    "Hid-Mix (d)": [(4.75, 2.92), (3.91, 2.95), (4.50, 2.17), (5.20, 2.61), (5.71, 3.05), (5.53, 2.35), (6.26, 2.73), (7.20, 2.71), (7.83, 2.42), (4.11, 2.08)],
}

TABLE2_PAPER = [("XGBoost (d)", 8.52, 1.86), ("CatBoost (d)", 7.52, 2.44), ("FTT (d)", 6.71, 1.74),
                ("ExcelFormer Feat-Mix (d)", 6.62, 2.44), ("ExcelFormer Hid-Mix (d)", 4.76, 1.95),
                ("XGBoost (t)", 4.29, 2.59), ("CatBoost (t)", 6.24, 2.39), ("FTT (t)", 5.19, 2.60),
                ("ExcelFormer Mix Tuned (t)", 2.38, 1.53), ("ExcelFormer Fully Tuned (t)", 2.05, 1.40)]
SEEDS_LARGE = 3

ARCH = [  # label, name in CSV, paper, report small, report large
    ("Baseline", "baseline", (4.31, 0.94), (3.55, 1.76), (4.20, 1.30)),
    ("+ IAI", "+IAI", (3.87, 1.58), (3.56, 1.46), (3.60, 0.55)),
    ("+ SPA", "+SPA", (3.73, 2.04), (2.92, 1.48), (2.40, 1.34)),
    ("+ GLU", "+GLU", (3.71, 1.52), (4.06, 1.93), (5.80, 0.45)),
    ("+ SPA + IAI", "+SPA+IAI", (2.45, 1.60), (3.46, 1.66), (1.60, 0.55)),
    ("Full model", "+SPA+IAI+GLU (ExcelFormer)", (2.31, 1.46), (3.45, 1.80), (3.40, 2.07)),
]
METHODS = ["N/A", "Mixup", "CutMix", "Feat-Mix", "Hid-Mix"]
AUG = {  # arch -> prefix in CSV, {method: (paper, report small, report large)}
    "FT-Transformer": ("FTT", {
        "N/A": ((3.28, 1.66), (3.35, 1.45), (3.40, 1.14)), "Mixup": ((3.80, 1.39), (2.91, 1.41), (3.00, 1.87)),
        "CutMix": ((2.91, 1.37), (3.00, 1.48), (3.20, 1.30)), "Feat-Mix": ((2.50, 1.03), (2.86, 1.21), (3.00, 1.87)),
        "Hid-Mix": ((2.24, 1.00), (2.88, 1.49), (2.40, 1.34))}),
    "ExcelFormer": ("ExcelFormer", {
        "N/A": ((3.68, 1.43), (3.25, 1.59), (3.00, 1.41)), "Mixup": ((3.46, 1.63), (3.00, 1.40), (3.00, 1.87)),
        "CutMix": ((2.88, 1.21), (3.11, 1.40), (3.60, 1.14)), "Feat-Mix": ((2.38, 1.25), (2.71, 1.39), (3.40, 1.52)),
        "Hid-Mix": ((2.36, 1.03), (2.93, 1.25), (2.00, 1.22))}),
}
SUMMARY = [
    ("ExcelFormer với default hyperparameter đứng đầu trên small table", "Feat-Mix rank 1; Hid-Mix rank 2", "Một phần"),
    ("ExcelFormer No DA (t) vượt các mô hình đã tuning", "Rank 4/10", "Không"),
    ("SPA và IAI cải thiện performance", "SPA rõ rệt trên small table; SPA + IAI tốt nhất trên large table", "Có"),
    ("GLU cải thiện performance", "Kém hơn baseline trên cả small và large table", "Không"),
    ("Feat-Mix, Hid-Mix tốt hơn Mixup, CutMix", "Đúng với ExcelFormer trên small table: hai phương pháp mới đứng đầu", "Có"),
    ("Fully Tuned tốt nhất trên large table", "Rank 4/10 trên 6 large table; CatBoost (t) đứng đầu", "Không"),
]


def load_runs(paths):
    frames = [pd.read_csv(p) for p in paths if os.path.exists(p)]
    if not frames:
        return pd.DataFrame(columns=["dataset", "model", "seed", "test"])
    runs = pd.concat(frames, ignore_index=True)[["dataset", "model", "seed", "test"]].dropna()
    return runs.drop_duplicates(["dataset", "model", "seed"], keep="last")


def means(runs, models):
    """dataset x model table of seed-averaged test scores (higher is better)."""
    table = runs[runs.model.isin(models)].pivot_table(index="dataset", columns="model", values="test")
    table = table.reindex(columns=models).round(10)  # float noise must not split a tie
    if table.isna().any().any():
        raise ValueError(f"missing results: {table.columns[table.isna().any()].tolist()}")
    return table


def rank_table(runs, models):
    ranks = means(runs, models).rank(axis=1, ascending=False)
    return {m: (float(ranks[m].mean()), float(ranks[m].std(ddof=1))) for m in models}


def win_tie_loss(runs, variant, base):
    t = means(runs, [variant, base])
    diff = t[variant] - t[base]
    return int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())


def complete_datasets(runs, models, seeds):
    counts = runs[runs.model.isin(models)].groupby(["dataset", "model"]).seed.nunique()
    full = counts[counts >= seeds].groupby("dataset").size()
    return sorted(full[full == len(models)].index)


def per_model(runs):
    """{model: {mean, std, seeds}} for the runs of one dataset."""
    out = {}
    for model, g in runs.groupby("model"):
        values = [round(float(v), 4) for v in g.sort_values("seed").test]
        out[model] = {"mean": float(g.test.mean()), "std": float(g.test.std(ddof=1)) if len(g) > 1 else 0.0,
                      "seeds": values}
    return out


def exp1_columns(runs):
    columns = {}
    for name, excel in EXCEL.items():
        table = rank_table(runs, COMPETITORS + [excel])
        columns[name] = [{"model": label, "paper": PAPER1[name][i], "our": table[m]}
                         for i, (label, m) in enumerate(zip(COMPETITORS + ["ExcelFormer"], COMPETITORS + [excel]))]
    return columns


def build_data():
    small = load_runs([path("results", "exp1_small_table", f) for f in ("exp1_gbdt_small.csv", "exp1_nn_small.csv")])
    tasks = pd.read_csv(path("results", "exp1_small_table", "exp1_gbdt_small.csv")).drop_duplicates("dataset")
    info = tasks.set_index("dataset")[["task", "n_train", "n_features"]].to_dict("index")
    datasets = {d: {**info[d], "models": per_model(g)} for d, g in small.groupby("dataset")}
    exp1 = {"n": len(datasets), "columns": exp1_columns(small), "datasets": datasets}


    models2 = [m for m, _, _ in TABLE2_PAPER]
    large = load_runs([path("results", "exp2_large_table", "exp2_large_merged.csv")])
    complete = complete_datasets(large, models2, SEEDS_LARGE)
    ours = rank_table(large[large.dataset.isin(complete)], models2)
    exp2 = {
        "n": len(complete),
        "datasets": complete,
        "rank": [{"model": m, "paper": (a, s), "our": ours[m]} for m, a, s in TABLE2_PAPER],
        "scores": {d: per_model(large[(large.dataset == d) & large.model.isin(models2)]) for d in complete},
        "order": models2,
        "info": pd.read_csv(path("results", "exp2_large_table", "exp2_large_merged.csv")).drop_duplicates("dataset")
                  .set_index("dataset")[["task", "n_train", "n_features"]].to_dict("index"),
    }

    arch = {size: load_runs([path("results", "exp3_ablation_arch", f"exp3_arch{suffix}.csv")])
            for size, suffix in (("small", "_small"), ("large", "_large"))}
    names = [a[1] for a in ARCH]
    arch_ranks = {size: rank_table(runs, names) for size, runs in arch.items()}
    exp3 = {"rows": [{"model": label, "paper": paper, "small": arch_ranks["small"][name],
                      "large": arch_ranks["large"][name],
                      **{f"wtl_{size}": None if name == "baseline" else win_tie_loss(arch[size], name, "baseline")
                         for size in arch}}
                     for label, name, paper, _, _ in ARCH]}

    aug = {size: load_runs([path("results", "exp4_ablation_da", f"exp4_da{suffix}.csv")])
           for size, suffix in (("small", "_small"), ("large", "_large"))}
    exp4 = {"rows": {}}
    for arch_name, (prefix, rows) in AUG.items():
        keys = [f"{prefix} | {m}" for m in METHODS]
        r = {size: rank_table(runs, keys) for size, runs in aug.items()}
        exp4["rows"][arch_name] = [{"model": m, "paper": rows[m][0], "small": r["small"][k], "large": r["large"][k]}
                                   for m, k in zip(METHODS, keys)]

    return {"summary": SUMMARY, "exp1": exp1, "exp2": exp2, "exp3": exp3, "exp4": exp4}


def verify(data):
    """Fail if any rank differs from the number printed in the report."""
    checks = []
    for name, rows in data["exp1"]["columns"].items():
        checks += [(f"Table 1 {name} {r['model']}", r["our"], REPORT1[name][i]) for i, r in enumerate(rows)]
    for row, spec in zip(data["exp3"]["rows"], ARCH):
        checks += [(f"Table 4 small {spec[0]}", row["small"], spec[3]), (f"Table 4 large {spec[0]}", row["large"], spec[4])]
    for arch_name, rows in data["exp4"]["rows"].items():
        for row in rows:
            _, small, large = AUG[arch_name][1][row["model"]]
            checks += [(f"Table 5 small {arch_name} {row['model']}", row["small"], small),
                       (f"Table 5 large {arch_name} {row['model']}", row["large"], large)]
    wrong = [f"{label}: computed {tuple(round(v, 3) for v in got)}, report {want}"
             for label, got, want in checks if any(abs(g - w) > 0.0051 for g, w in zip(got, want))]
    assert not wrong, "\n".join(wrong)


def render(data, template):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    return template.replace("/*DATA*/null", payload)


def main():
    data = build_data()
    verify(data)
    with open(TEMPLATE, encoding="utf-8") as fh:
        html = render(data, fh.read())
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"{OUTPUT}: {len(html) // 1024} KB, large table datasets: {data['exp2']['datasets']}")


if __name__ == "__main__":
    main()

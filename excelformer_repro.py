# %% [markdown] cpu
# # ExcelFormer (KDD'24) reproduction — CPU notebook (GBDT baselines)
#
# Runs on a **CPU runtime** (Colab CPU or a local Jupyter): XGBoost and CatBoost, default and Optuna-tuned,
# for Exp 1 → `exp1_gbdt_small.csv` (and `exp1_gbdt_large.csv` when `RUN_LARGE`).
# GBDTs on these small tables gain nothing from a GPU (XGBoost is even slower there).
#
# Data: the authors' pre-processed splits on HuggingFace (`jyansir/excelformer`). Numerical features are
# already quantile-normalized, regression targets already standardized, and train/val/test splits are fixed.
# Model and training follow the official repo (github.com/whatashot/excelformer, commit 17f7052).
#
# Results are appended to CSV files under `RESULTS_DIR` (Google Drive when mounted) and finished runs are
# skipped on restart, so a disconnect only loses the run in progress. Both notebooks share `RESULTS_DIR`;
# the rank report (GPU notebook) merges their CSVs. Never run the same experiment in two sessions at once.

# %% [markdown] gpu
# # ExcelFormer (KDD'24) reproduction — GPU notebook (neural models)
#
# Runs on a **GPU runtime** (Colab T4): ExcelFormer and the tuned MLP / FT-Transformer baselines (Exp 1), the
# architecture / augmentation ablations (Exp 2a, 2b), and the rank report (Exp 3), which also
# reads the GBDT results written by the CPU notebook.
#
# Data: the authors' pre-processed splits on HuggingFace (`jyansir/excelformer`). Numerical features are
# already quantile-normalized, regression targets already standardized, and train/val/test splits are fixed.
# Model and training follow the official repo (github.com/whatashot/excelformer, commit 17f7052).
#
# Results are appended to CSV files under `RESULTS_DIR` (Google Drive when mounted) and finished runs are
# skipped on restart, so a disconnect only loses the run in progress. Both notebooks share `RESULTS_DIR`;
# the rank report (GPU notebook) merges their CSVs. Never run the same experiment in two sessions at once.

# %%
# !pip -q install catboost xgboost optuna category_encoders transtab

# %%
import ast, gc, json, math, os, time, urllib.request, warnings
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")

# %% [markdown]
# ## Config

# %%
QUICK = os.environ.get("EXCEL_QUICK") == "1"  # tiny smoke-test mode (local CPU check)

try:
    from google.colab import drive  # type: ignore

    drive.mount("/content/drive")
    RESULTS_DIR = "/content/drive/MyDrive/excelformer_repro"
except Exception:
    RESULTS_DIR = os.environ.get("EXCEL_RESULTS_DIR", "./excelformer_results")
DATA_DIR = os.environ.get("EXCEL_DATA_DIR", "./excelformer_data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

SEEDS_SMALL = [0, 1, 2, 3, 4]
SEEDS_LARGE = [0, 1, 2]
GBDT_TUNE_TRIALS = 50          # paper: 500 for GBDTs (50 in its Table 7 timing); reduced for Colab
EXCEL_MAX_EPOCHS = 500
EXCEL_PATIENCE = 200           # official run_default_config_excel.py default (the (d) runs); the paper's 32 is the
                               # tuning patience (tune_*.py). Small sets fit in one batch -> 1 step / epoch, so 32 undertrains.
ABL_PATIENCE = 32              # Exp 2a / 2b: the paper's "patience of 32 for ExcelFormer" (Sec. 6.1)
DNN_PATIENCE = 32              # final MLP (t) / FTT (t) runs in Exp 1 (tuned models, paper Sec. 6.1)
DNN_TUNE_TRIALS = 50           # MLP / FTT (Exp 1); paper: 50 iterations on small datasets
DNN_TUNE_PATIENCE = 16         # shorter early stopping while tuning MLP / FTT; final runs use DNN_PATIENCE
EXCEL_TUNE_TRIALS = 50         # ExcelFormer No DA (t), paper Appendix C: 50 iterations
EXCEL_TUNED_PATIENCE = 32      # official tune_*.py early stop, used for tuning and for the final (t) runs

# Small subset: includes the six datasets of Table 6, plus a spread of sizes / feature counts.
SMALL_DATASETS = [
    # binclass
    "[UCI]Breast Cancer Coimbra", "[openml]Pima-Indians-Diabetes", "[kaggle]Campus Recruitment",
    "[kaggle]Analytics Vidhya Loan Prediction", "[UCI]Heart failure clinical records",
    "[openml]hungarian", "[UCI]Early stage diabetes risk prediction dataset",
    "[UCI]Climate Model Simulation Crashes", "[kaggle]Startup Success Prediction",
    # regression
    "[openml]cpu", "[openml]fruitfly", "[openml]yacht_hydrodynamics", "[openml]boston",
    "[openml]bodyfat", "[openml]no2", "[openml]pm10", "[openml]auto_price", "[openml]forest_fires",
]
# 30 more small datasets drawn at random from the other 78 (15 binclass + 15 regression,
# pandas .sample(15, random_state=0) per task) -> 48 datasets for Exp 1a, 2a and 2b.
EXTRA_SMALL_DATASETS = [
    "[UCI]Parkinson Dataset with replicated acoustic features",
    "[UCI]Quality Assessment of Digital Colposcopies",
    "[UCI]Z-Alizadeh Sani",
    "[kaggle]Bigg Boss India",
    "[kaggle]Horse Colic Dataset (with test file)",
    "[kaggle]Store Data Performance",
    "[kaggle]chronic kidney disease",
    "[kaggle]fitbit dataset",
    "[openml]AAPL_stock_price_2021_2022_2",
    "[openml]DiabeticMellitus",
    "[openml]The-Office-Dataset",  # replaces Forest-Fire-Area, a duplicate of forest_fires
    "[openml]Indian-Liver-Patient-Patient-Records-KFolds-5folds",
    "[openml]Pokmon-Legendary-Data",
    "[openml]Swiss-banknote-conterfeit-detection",
    "[openml]The-Estonia-Disaster-Passenger-List",
    "[openml]analcatdata_lawsuit",
    "[openml]cloud",
    "[openml]cps_85_wages",
    "[openml]disclosure_x_tampered",
    "[openml]disclosure_z",
    "[openml]fishcatch",
    "[openml]lowbwt",
    "[openml]lungcancer_shedden",
    "[openml]pharynx",
    "[openml]residential_building",
    "[openml]rmftsa_ladata",
    "[openml]strikes",
    "[openml]tokyo1",
    "[openml]visualizing_environmental",
    "[openml]wisconsin",
]
SMALL_DATASETS_BASE = list(SMALL_DATASETS)
SMALL_DATASETS = SMALL_DATASETS_BASE + EXTRA_SMALL_DATASETS
LARGE_DATASETS = ["eye", "california", "house", "jannis", "higgs-small"]  # Table 7
RUN_LARGE = False  # Exp 1 large is postponed; set True to load and run the 5 large datasets

if QUICK:
    SMALL_DATASETS = SMALL_DATASETS[:2] + ["[openml]cpu"]
    SMALL_DATASETS_BASE = SMALL_DATASETS
    LARGE_DATASETS = []
    SEEDS_SMALL = [0]
    GBDT_TUNE_TRIALS = 2
    EXCEL_MAX_EPOCHS = 3
    DNN_TUNE_TRIALS = 2
    EXCEL_TUNE_TRIALS = 2

# %% [markdown]
# ## Data loading (HuggingFace parquet → numpy)

# %%
HF_BASE = "https://huggingface.co/datasets/jyansir/excelformer/resolve/refs%2Fconvert%2Fparquet"


def _download(config, split):
    path = os.path.join(DATA_DIR, f"{config}_{split}.parquet")
    if not os.path.exists(path):
        print(f"downloading {config}/{split} ...")
        urllib.request.urlretrieve(f"{HF_BASE}/{config}/{split}/0000.parquet", path + ".part")
        os.replace(path + ".part", path)
    return path


def _parse_table(s):
    v = ast.literal_eval(s)
    while isinstance(v, str):  # some rows are double-encoded
        v = ast.literal_eval(v)
    return v


def _cols_to_array(d):
    if not d:
        return None
    cols = list(d.keys())
    n = len(d[cols[0]])
    arr = np.empty((n, len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        col = d[c]
        arr[:, j] = [col[i] for i in range(n)] if isinstance(col, dict) else col
    return arr


def list_datasets(config):
    t = pq.read_table(_download(config, "train"), columns=["dataset_name", "task"]).to_pandas()
    return t


def load_datasets(config, names):
    """Return {name: dict(task, splits={train/val/test: (X_num, X_cat, y)})} for the requested names."""
    out = {}
    for split in ["train", "val", "test"]:
        t = pq.read_table(_download(config, split))
        df_names = t.column("dataset_name").to_pylist()
        tasks = t.column("task").to_pylist()
        tables = t.column("table")
        for i, name in enumerate(df_names):
            if name not in names:
                continue
            raw = _parse_table(tables[i].as_py())
            X_num, X_cat = _cols_to_array(raw.get("X_num")), _cols_to_array(raw.get("X_cat"))
            y = np.asarray(raw["y"])
            entry = out.setdefault(name, {"task": tasks[i], "splits": {}})
            entry["splits"][split] = (X_num, X_cat, y)
            entry["num_names"] = list(raw["X_num"]) if raw.get("X_num") else []  # column names (TransTab)
            entry["cat_names"] = list(raw["X_cat"]) if raw.get("X_cat") else []
            del raw
        del t, tables
        gc.collect()
    missing = set(names) - set(out)
    if missing:
        print("WARNING: not found in", config, ":", sorted(missing))
    return out


# %% [markdown]
# ## Pre-processing shared by all models
# As in the official script (`--catenc`): categorical columns → CatBoostEncoder fitted on train (paper Sec. 3.3),
# no extra scaling, placed before the numerical columns. All features are then reordered by mutual information
# with the target (descending), which is what makes the SPA mask a simple triangular mask.
# GBDTs receive the same matrices.

# %%
@dataclass
class Prepared:
    name: str
    task: str
    n_classes: int
    X: dict      # split -> float32 [n, f]
    y: dict      # split -> labels / targets
    mi: np.ndarray  # feature importance, sorted descending (aligned with X columns)
    raw: dict = None  # the loaded dataset (raw columns + names), used by TransTab


def prepare(name, ds, seed=0):
    """As in the official run_default_config_excel.py (--catenc): CatBoostEncoder on the categorical columns,
    fitted on train with the raw target (also for multiclass), placed before the numerical columns, no extra
    scaling. Then reorder all features by mutual information."""
    import category_encoders as ce

    task = ds["task"]
    sp = ds["splits"]
    ytr = sp["train"][2]
    n_classes = int(ytr.max()) + 1 if task in ("binclass", "multiclass") else 1
    parts = {k: [] for k in sp}
    if sp["train"][1] is not None:
        Xc = {k: pd.DataFrame(sp[k][1]).astype(int).astype(str) for k in sp}
        ce_enc = ce.CatBoostEncoder(cols=list(Xc["train"].columns), random_state=seed)
        ce_enc.fit(Xc["train"], ytr.astype(float))
        for k in sp:
            parts[k].append(ce_enc.transform(Xc[k]).to_numpy(np.float32))
    if sp["train"][0] is not None:
        for k in sp:
            parts[k].append(sp[k][0])
    X = {k: np.nan_to_num(np.concatenate(parts[k], axis=1)).astype(np.float32) for k in sp}
    y = {k: (sp[k][2].astype(np.int64) if n_classes > 1 else sp[k][2].astype(np.float32)) for k in sp}

    mi_fn = mutual_info_classif if n_classes > 1 else mutual_info_regression
    mi = mi_fn(X["train"], y["train"], random_state=seed)
    order = np.argsort(-mi, kind="stable")
    X = {k: v[:, order] for k, v in X.items()}
    return Prepared(name, task, n_classes, X, y, mi[order].astype(np.float32), raw=ds)


def score(task, y_true, pred):
    """Higher is better everywhere: AUC (binclass), ACC (multiclass), -RMSE (regression)."""
    if task == "binclass":
        return roc_auc_score(y_true, pred)
    if task == "multiclass":
        return accuracy_score(y_true, pred.argmax(1))
    return -math.sqrt(mean_squared_error(y_true, pred))


# %% [markdown] gpu
# ## ExcelFormer (re-implementation with ablation switches, aligned with the official repo)
#
# Matches `bin/excel_former.py` + `run_default_config_excel.py` of github.com/whatashot/excelformer (commit 17f7052):
# * **SPA** (Eq. 1–2): features sorted by importance; feature *i* only attends to keys *j ≤ i* (more important).
# * **IAI** (Eq. 3): W_q, W_k, W_v **and the FFN projection** use Kaiming-uniform scaled by 0.01 (variance × 1e-4),
#   biases zero; W_out keeps the plain Kaiming init (bias zero).
# * **GLU**: tokenizer `(W1 x + b1) ⊙ tanh(W2 x + b2)`; FFN `a ⊙ tanh(b)` with `[a, b] = Linear(d → 2d)(z)`
#   (no second projection). When off, a linear tokenizer and a ReLU MLP FFN (FT-Transformer style) are used.
# * **Pre-norm**, with no LayerNorm before the first attention layer.
# * **Head** (Eq. 5): `Linear(d → C)(PReLU(LayerNorm(Linear(f → 1)(z))))`.
# * **Feat-Mix / Hid-Mix**: per-sample mixing rate r ~ Beta(0.5, 0.5) and an element-wise random mask (Feat-Mix over
#   features, Hid-Mix over embedding dims); Mixup uses one λ per batch; CutMix = Feat-Mix with uniform importance.
#   Regression targets are mixed, classification losses are mixed.
# * **Training**: AdamW lr 1e-4, wd 0; 10 warm-up epochs then cosine decay (T_max = 490); batch size by number of
#   features (≤32 → 512, ≤100 → 128, ≤1000 → 32, else 16; FT-Transformer sizes for the large datasets).

# %% gpu
@dataclass
class ExcelCfg:
    spa: bool = True
    iai: bool = True
    glu: bool = True        # GLU feed-forward (Table 4 "GLU" column); off = vanilla Linear-ReLU-Linear FFN
    glu_tokenizer: bool = True  # GLU embedding layer (Sec. 3.2); off = linear embedding (Table 4 rows without GLU)
    mix: str = "none"  # none | feat_mix | hid_mix | mixup | cutmix
    n_layers: int = 3
    d: int = 256
    n_heads: int = 32
    attn_dropout: float = 0.3
    res_dropout: float = 0.0  # residual dropout (tuned in Table 8; default 0)
    lr: float = 1e-4
    weight_decay: float = 0.0
    alpha: float = 0.5  # Beta(alpha, alpha) for every mix type
    init_scale: float = 0.01  # IAI: std scale (variance scale 1e-4)
    warmup: int = 10


def _kaiming(t, scale=1.0):
    """attenuated_kaiming_uniform_ of the official repo (a = sqrt(5), fan_in); scale=1 == plain Kaiming."""
    fan = nn.init._calculate_correct_fan(t, "fan_in")
    std = nn.init.calculate_gain("leaky_relu", math.sqrt(5)) * scale / math.sqrt(fan)
    with torch.no_grad():
        return t.uniform_(-math.sqrt(3.0) * std, math.sqrt(3.0) * std)


class Tokenizer(nn.Module):
    def __init__(self, f, d, glu):
        super().__init__()
        self.glu = glu
        self.W = nn.Parameter(torch.empty(f, d))
        self.b = nn.Parameter(torch.empty(f, d))
        _kaiming(self.W)
        nn.init.kaiming_uniform_(self.b, a=math.sqrt(5))
        if glu:
            self.W2 = nn.Parameter(torch.empty(f, d))
            self.b2 = nn.Parameter(torch.empty(f, d))
            _kaiming(self.W2)
            nn.init.kaiming_uniform_(self.b2, a=math.sqrt(5))

    def forward(self, x):  # x [B, f] -> [B, f, d]
        z = x.unsqueeze(-1) * self.W + self.b
        if self.glu:
            z = z * torch.tanh(x.unsqueeze(-1) * self.W2 + self.b2)
        return z


class SPA(nn.Module):
    def __init__(self, f, d, n_heads, dropout, spa, iai, init_scale):
        super().__init__()
        self.h = n_heads
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        mask = torch.zeros(f, f)
        if spa:  # row i = query feature, col j = key feature; j > i is less important -> blocked
            mask = mask.masked_fill(torch.triu(torch.ones(f, f, dtype=torch.bool), diagonal=1), -1e4)
        self.register_buffer("mask", mask)
        for lin in (self.q, self.k, self.v):
            _kaiming(lin.weight, init_scale if iai else 1.0)
            nn.init.zeros_(lin.bias)
        _kaiming(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _heads(self, t):
        B, f, d = t.shape
        return t.view(B, f, self.h, d // self.h).transpose(1, 2)

    def forward(self, z):
        B, f, d = z.shape
        q, k, v = self._heads(self.q(z)), self._heads(self.k(z)), self._heads(self.v(z))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.h) + self.mask
        att = self.drop(att.softmax(-1))
        return self.out((att @ v).transpose(1, 2).reshape(B, f, d))


class FFN(nn.Module):
    def __init__(self, d, glu, iai, init_scale):
        super().__init__()
        self.glu = glu
        if glu:  # official: linear0 = Linear(d, 2d) + "tanglu" a * tanh(b)
            self.lin = nn.Linear(d, 2 * d)
            _kaiming(self.lin.weight, init_scale if iai else 1.0)
            nn.init.zeros_(self.lin.bias)
        else:    # FT-Transformer-style ReLU MLP
            self.l1, self.l2 = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, z):
        if self.glu:
            a, b = self.lin(z).chunk(2, dim=-1)
            return a * torch.tanh(b)
        return self.l2(F.relu(self.l1(z)))


class ExcelFormer(nn.Module):
    def __init__(self, f, n_out, cfg: ExcelCfg):
        super().__init__()
        self.cfg = cfg
        self.d_hidden = cfg.d
        self.tok = Tokenizer(f, cfg.d, cfg.glu_tokenizer)
        self.blocks = nn.ModuleList()
        for i in range(cfg.n_layers):
            self.blocks.append(nn.ModuleDict(dict(
                ln0=nn.Identity() if i == 0 else nn.LayerNorm(cfg.d),  # no norm before the first attention
                att=SPA(f, cfg.d, cfg.n_heads, cfg.attn_dropout, cfg.spa, cfg.iai, cfg.init_scale),
                ln1=nn.LayerNorm(cfg.d), ffn=FFN(cfg.d, cfg.glu, cfg.iai, cfg.init_scale))))
        self.last_fc = nn.Linear(f, 1)      # [B, d, f] -> [B, d, 1]
        _kaiming(self.last_fc.weight)
        self.ln_out = nn.LayerNorm(cfg.d)
        self.act = nn.PReLU()
        self.head = nn.Linear(cfg.d, n_out)
        _kaiming(self.head.weight)

    def forward(self, x, hid_mix=None):
        z = self.tok(x)
        if hid_mix is not None:  # (keep mask [B, 1, d], permutation)
            s, perm = hid_mix
            z = s * z + (1 - s) * z[perm]
        p = self.cfg.res_dropout
        for b in self.blocks:  # official _end_residual: dropout on the residual branch, then add
            z = z + F.dropout(b["att"](b["ln0"](z)), p, self.training)
            z = z + F.dropout(b["ffn"](b["ln1"](z)), p, self.training)
        z = self.last_fc(z.transpose(1, 2))[:, :, 0]  # [B, d]
        return self.head(self.act(self.ln_out(z)))    # [B, C]


def _loss(task, out, y):
    if task == "regression":
        return F.mse_loss(out.squeeze(-1), y, reduction="none")
    if out.shape[-1] == 1:
        return F.binary_cross_entropy_with_logits(out.squeeze(-1), y.float(), reduction="none")
    return F.cross_entropy(out, y, reduction="none")


def mixed_batch_loss(model, task, xb, yb, cfg: ExcelCfg, mi):
    """Training loss for one batch with the configured augmentation (official lib/aug_utils.py semantics).
    `mi` is the normalised importance (sums to 1), aligned with the feature order."""
    B, f = xb.shape
    if cfg.mix == "none":
        return _loss(task, model(xb), yb).mean()
    perm = torch.randperm(B, device=xb.device)
    if cfg.mix == "mixup":  # one lambda per batch, mixed raw inputs
        lam = float(np.random.beta(cfg.alpha, cfg.alpha))
        out = model(lam * xb + (1 - lam) * xb[perm])
        w = torch.full((B,), lam, device=xb.device)
    elif cfg.mix in ("feat_mix", "cutmix"):  # per-sample rate; keep own feature where rand > rate
        rate = torch.from_numpy(np.random.beta(cfg.alpha, cfg.alpha, size=(B, 1))).float().to(xb.device)
        keep = (torch.rand(B, f, device=xb.device) > rate).float()
        out = model(keep * xb + (1 - keep) * xb[perm])  # == mixing the per-feature tokens
        imp = mi if cfg.mix == "feat_mix" else torch.full_like(mi, 1.0 / f)
        w = (keep * imp).sum(1)  # Eq. 8
    elif cfg.mix == "hid_mix":  # per-sample rate; keep own dim where rand < rate; lambda = rate
        rate = torch.from_numpy(np.random.beta(cfg.alpha, cfg.alpha, size=(B, 1))).float().to(xb.device)
        keep = (torch.rand(B, model.d_hidden, device=xb.device) < rate).float().unsqueeze(1)
        out = model(xb, hid_mix=(keep, perm))
        w = rate[:, 0]
    else:
        raise ValueError(cfg.mix)
    if task == "regression":  # official: mix the targets
        return F.mse_loss(out.squeeze(-1), w * yb + (1 - w) * yb[perm])
    return (w * _loss(task, out, yb) + (1 - w) * _loss(task, out, yb[perm])).mean()


# FT-Transformer batch sizes used by the official script for these datasets
_BATCH_SIZE_BY_NAME = {"churn": 128, "eye": 128, "gesture": 128, "california": 256, "house": 256,
                       "higgs-small": 512, "helena": 512, "jannis": 512, "covtype": 1024}


def batch_size_for(P):
    if P.name in _BATCH_SIZE_BY_NAME:
        return _BATCH_SIZE_BY_NAME[P.name]
    f = P.X["train"].shape[1]
    return 512 if f <= 32 else 128 if f <= 100 else 32 if f <= 1000 else 16


@torch.no_grad()
def predict(model, X, task, bs=2048):
    model.eval()
    outs = [model(torch.from_numpy(X[i:i + bs]).to(DEVICE)) for i in range(0, len(X), bs)]
    out = torch.cat(outs)
    if task == "binclass":
        return torch.sigmoid(out.squeeze(-1)).cpu().numpy()
    if task == "multiclass":
        return out.softmax(-1).cpu().numpy()
    return out.squeeze(-1).cpu().numpy()


def run_excelformer(P: Prepared, cfg: ExcelCfg, seed, patience=None):
    patience = EXCEL_PATIENCE if patience is None else patience
    torch.manual_seed(seed)
    np.random.seed(seed)
    f = P.X["train"].shape[1]
    n_out = 1 if P.n_classes <= 2 else P.n_classes
    model = ExcelFormer(f, n_out, cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EXCEL_MAX_EPOCHS - cfg.warmup)
    Xtr = torch.from_numpy(P.X["train"]).to(DEVICE)
    ytr = torch.from_numpy(P.y["train"]).to(DEVICE)
    mi = torch.from_numpy(P.mi / max(P.mi.sum(), 1e-12)).float().to(DEVICE)
    bs = batch_size_for(P)
    best_val, best_test, best_epoch, bad = -np.inf, None, 0, 0
    t0 = time.time()
    for epoch in range(1, EXCEL_MAX_EPOCHS + 1):
        model.train()
        if epoch <= cfg.warmup:  # linear warm-up, then cosine (same call order as the official script)
            for g in opt.param_groups:
                g["lr"] = cfg.lr * epoch / cfg.warmup
        else:
            sched.step()
        idx = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            if len(b) < 2:
                continue
            loss = mixed_batch_loss(model, P.task, Xtr[b], ytr[b], cfg, mi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val = score(P.task, P.y["val"], predict(model, P.X["val"], P.task))
        if val > best_val:
            best_val, best_epoch, bad = val, epoch, 0
            best_test = score(P.task, P.y["test"], predict(model, P.X["test"], P.task))
        else:
            bad += 1
            if bad >= patience:
                break
    return dict(val=best_val, test=best_test, epochs=epoch, best_epoch=best_epoch,
                seconds=time.time() - t0)


# %% [markdown] gpu
# ## DNN baselines: MLP (t) and FT-Transformer (t)
# Paper Table 1 also compares tuned MLP and FT-Transformer (50 tuning iterations per small dataset).
# * **MLP**: Linear → ReLU → Dropout blocks (Gorishniy et al. 2021).
# * **FT-Transformer**: the real FTT (Gorishniy et al. 2021) — per-feature linear tokenizer with bias, [CLS] token,
#   pre-norm blocks (no LayerNorm before the first attention), ReGLU FFN, prediction from [CLS].
#   This is *not* the "FTT" backbone of Exp 2b (that one is ExcelFormer with SPA/IAI/GLU switched off).
#
# Tuning: Optuna TPE, `DNN_TUNE_TRIALS` trials on the validation split, **once per dataset** (seed 0), with a
# shorter patience; the best params are cached in `RESULTS_DIR/dnn_params.json` and reused for every seed.
# They run inside Experiment 1 (same datasets / seeds) and their rows go to `exp1_nn_small.csv`.

# %% gpu
class MLP(nn.Module):
    def __init__(self, f, n_out, n_layers, d, dropout):
        super().__init__()
        layers, d_in = [], f
        for _ in range(n_layers):
            layers += [nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(dropout)]
            d_in = d
        layers.append(nn.Linear(d_in, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FTTBlock(nn.Module):
    def __init__(self, d, n_heads, attn_dropout, ffn_hidden, ffn_dropout, res_dropout, first):
        super().__init__()
        self.ln1 = nn.Identity() if first else nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, n_heads, dropout=attn_dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ffn_in = nn.Linear(d, 2 * ffn_hidden)
        self.ffn_out = nn.Linear(ffn_hidden, d)
        self.ffn_drop = nn.Dropout(ffn_dropout)
        self.res_drop = nn.Dropout(res_dropout)

    def forward(self, z):
        h = self.ln1(z)
        z = z + self.res_drop(self.att(h, h, h, need_weights=False)[0])
        a, b = self.ffn_in(self.ln2(z)).chunk(2, dim=-1)
        return z + self.res_drop(self.ffn_out(self.ffn_drop(a * F.relu(b))))  # ReGLU


class FTTransformer(nn.Module):
    def __init__(self, f, n_out, n_layers, d, n_heads, attn_dropout, ffn_factor, ffn_dropout, res_dropout):
        super().__init__()
        s = 1 / math.sqrt(d)
        self.W = nn.Parameter(torch.empty(f, d).uniform_(-s, s))
        self.b = nn.Parameter(torch.empty(f, d).uniform_(-s, s))
        self.cls = nn.Parameter(torch.empty(1, 1, d).uniform_(-s, s))
        hidden = max(int(d * ffn_factor), 1)
        self.blocks = nn.ModuleList([FTTBlock(d, n_heads, attn_dropout, hidden, ffn_dropout, res_dropout, i == 0)
                                     for i in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_out))
        self.d_hidden = d

    def forward(self, x, hid_mix=None):
        z = x.unsqueeze(-1) * self.W + self.b                        # [B, f, d]
        if hid_mix is not None:  # Hid-Mix on the feature tokens (keep mask [B, 1, d], permutation)
            s, perm = hid_mix
            z = s * z + (1 - s) * z[perm]
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], dim=1)  # [B, 1+f, d]
        for blk in self.blocks:
            z = blk(z)
        return self.head(z[:, 0])                                    # [B, n_out]


class CrossLayer(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.linear = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x0, x):
        return self.drop(x0 * self.linear(x)) + x


class DCNv2(nn.Module):
    """DCN v2 as in Gorishniy et al. 2021 (`bin/dcn2.py`): first linear, cross tower and deep tower in parallel
    (stacked = False), concatenated into the head."""

    def __init__(self, f, n_out, d, n_hidden_layers, n_cross_layers, hidden_dropout, cross_dropout):
        super().__init__()
        self.first = nn.Linear(f, d)
        self.cross = nn.ModuleList([CrossLayer(d, cross_dropout) for _ in range(n_cross_layers)])
        self.deep = nn.Sequential(*sum([[nn.Linear(d, d), nn.ReLU(), nn.Dropout(hidden_dropout)]
                                        for _ in range(n_hidden_layers)], []))
        self.last = nn.Linear(2 * d, n_out)

    def forward(self, x):
        x = self.first(x)
        xc = x
        for layer in self.cross:
            xc = layer(x, xc)
        return self.last(torch.cat([xc, self.deep(x)], 1))


class AutoInt(nn.Module):
    """AutoInt as in Gorishniy et al. 2021 (`bin/autoint.py`): per-feature linear tokens without bias, n_heads = 2,
    post-norm residual attention blocks with a linear residual projection and ReLU, flattened tokens -> linear head."""

    def __init__(self, f, n_out, n_layers, d_token, attn_dropout, res_dropout=0.0):
        super().__init__()
        self.res_dropout = res_dropout
        s = 1 / math.sqrt(d_token)
        self.W = nn.Parameter(torch.empty(f, d_token).uniform_(-s, s))
        self.att = nn.ModuleList([nn.MultiheadAttention(d_token, 2, dropout=attn_dropout, batch_first=True)
                                  for _ in range(n_layers)])
        self.res = nn.ModuleList([nn.Linear(d_token, d_token, bias=False) for _ in range(n_layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d_token) for _ in range(n_layers)])
        self.head = nn.Linear(f * d_token, n_out)

    def forward(self, x):
        z = x.unsqueeze(-1) * self.W
        for att, res, norm in zip(self.att, self.res, self.norm):
            a = F.dropout(att(z, z, z, need_weights=False)[0], self.res_dropout, self.training)
            z = F.relu(norm(res(z) + a))
        return self.head(z.flatten(1))


class _SAINTAttention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        self.h, inner = heads, heads * dim_head
        self.scale = dim_head ** -0.5
        self.qkv = nn.Linear(dim, inner * 3, bias=False)
        self.out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x [B, n, dim]
        B, n, _ = x.shape
        q, k, v = (t.view(B, n, self.h, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        att = self.drop(((q @ k.transpose(-1, -2)) * self.scale).softmax(-1))
        return self.out((att @ v).transpose(1, 2).reshape(B, n, -1))


class _SAINTFF(nn.Module):
    def __init__(self, dim, dropout, mult=4):
        super().__init__()
        self.l1, self.l2 = nn.Linear(dim, dim * mult * 2), nn.Linear(dim * mult, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # GEGLU
        a, g = self.l1(x).chunk(2, dim=-1)
        return self.l2(self.drop(a * F.gelu(g)))


class SAINT(nn.Module):
    """SAINT (Somepalli et al. 2021, official `models/pretrainmodel.py`, attention type 'colrow'): per-feature MLP
    embeddings (1 -> 100 -> d), [CLS] token, alternating column (feature) attention and row (intersample)
    attention blocks, pre-norm residual with GEGLU feed-forward, MLP head (d -> 1000 -> out) on [CLS].
    Row attention mixes the samples of a batch, as in the official model."""

    def __init__(self, f, n_out, depth, d, n_heads, attn_dropout, ff_dropout):
        super().__init__()
        n = f + 1
        self.W1 = nn.Parameter(torch.randn(f, 100) * 0.1)
        self.b1 = nn.Parameter(torch.zeros(f, 100))
        self.W2 = nn.Parameter(torch.randn(f, 100, d) / 10)
        self.b2 = nn.Parameter(torch.zeros(f, d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                nn.LayerNorm(d), _SAINTAttention(d, n_heads, 16, attn_dropout),
                nn.LayerNorm(d), _SAINTFF(d, ff_dropout),
                nn.LayerNorm(d * n), _SAINTAttention(d * n, n_heads, 64, attn_dropout),
                nn.LayerNorm(d * n), _SAINTFF(d * n, ff_dropout)]))
        self.head = nn.Sequential(nn.Linear(d, 1000), nn.ReLU(), nn.Linear(1000, n_out))

    def forward(self, x):
        h = F.relu(x.unsqueeze(-1) * self.W1 + self.b1)                      # [B, f, 100]
        z = torch.einsum("bfh,fhd->bfd", h, self.W2) + self.b2               # [B, f, d]
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], dim=1)         # [B, n, d]
        B, n, d = z.shape
        for ln1, col_att, ln2, col_ff, ln3, row_att, ln4, row_ff in self.layers:
            z = z + col_att(ln1(z))
            z = z + col_ff(ln2(z))
            r = z.reshape(1, B, n * d)                                     # samples attend to each other
            r = r + row_att(ln3(r))
            r = r + row_ff(ln4(r))
            z = r.reshape(B, n, d)
        return self.head(z[:, 0])


DNN_CLASSES = {"mlp": MLP, "ftt": FTTransformer, "dcn2": DCNv2, "autoint": AutoInt, "saint": SAINT}


def _zero_or(trial, name, lo, hi, log=False):
    """rtdl '?uniform' / '?loguniform': either 0 or sampled from the range."""
    if trial.suggest_categorical(f"{name}_is_zero", [True, False]):
        return 0.0
    return trial.suggest_float(name, lo, hi, log=log)


SAINT_MAX_ROW_DIM = 2304  # row attention works on d * (f + 1) dims; 64 * 36 = the largest of the first 18 datasets


def _dnn_space(kind, trial, f=None):
    """Search spaces after Gorishniy et al. (2021); returns (architecture kwargs, lr, weight_decay)."""
    lr_hi = 1e-2 if kind in ("mlp", "dcn2") else 1e-3
    lr = trial.suggest_float("lr", 1e-5, lr_hi, log=True)
    if kind == "dcn2":  # rtdl: weight_decay = ['?loguniform', 0.0, 1e-6, 1e-3]
        wd = _zero_or(trial, "weight_decay", 1e-6, 1e-3, log=True)
    else:
        wd = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    if kind == "mlp":
        arch = dict(n_layers=trial.suggest_int("n_layers", 1, 8), d=trial.suggest_int("d", 64, 512),
                    dropout=trial.suggest_float("dropout", 0.0, 0.5))
    elif kind == "dcn2":
        arch = dict(d=trial.suggest_int("d", 64, 512), n_hidden_layers=trial.suggest_int("n_hidden_layers", 1, 8),
                    n_cross_layers=trial.suggest_int("n_cross_layers", 1, 8),
                    hidden_dropout=trial.suggest_float("hidden_dropout", 0.0, 0.5),
                    cross_dropout=_zero_or(trial, "cross_dropout", 0.0, 0.5))
    elif kind == "autoint":
        arch = dict(n_layers=trial.suggest_int("n_layers", 1, 6), d_token=trial.suggest_int("d_token", 8, 64, step=2),
                    attn_dropout=trial.suggest_float("attn_dropout", 0.0, 0.5),
                    res_dropout=_zero_or(trial, "res_dropout", 0.0, 0.2))
    elif kind == "saint":  # no published search space; around the official defaults (depth 6, d 32, 8 heads, 0.1)
        ds = [d for d in (16, 32, 64) if f is None or d * (f + 1) <= SAINT_MAX_ROW_DIM] or [16]
        arch = dict(depth=trial.suggest_int("depth", 1, 6), d=trial.suggest_categorical("d", ds),
                    n_heads=8, attn_dropout=trial.suggest_float("attn_dropout", 0.0, 0.5),
                    ff_dropout=trial.suggest_float("ff_dropout", 0.0, 0.5))
    else:
        arch = dict(n_layers=trial.suggest_int("n_layers", 1, 4), d=trial.suggest_int("d", 64, 512, step=8),
                    n_heads=8, attn_dropout=trial.suggest_float("attn_dropout", 0.0, 0.5),
                    ffn_factor=trial.suggest_float("ffn_factor", 2 / 3, 8 / 3),
                    ffn_dropout=trial.suggest_float("ffn_dropout", 0.0, 0.5),
                    res_dropout=trial.suggest_float("res_dropout", 0.0, 0.2))
    return arch, lr, wd


def _dnn_from_params(kind, p):
    """Rebuild (arch, lr, wd) from a cached Optuna best_params dict."""
    return _dnn_space(kind, optuna_fixed(p))


class optuna_fixed:  # minimal stand-in for an Optuna trial that replays stored values
    def __init__(self, p):
        self.p = p

    def suggest_float(self, name, *a, **k):
        return float(self.p[name])

    def suggest_int(self, name, *a, **k):
        return int(self.p[name])

    def suggest_categorical(self, name, *a, **k):
        return self.p[name]


# FT-Transformer default configuration (Gorishniy et al. 2021), used as the Table 5 backbone.
FTT_DEFAULT = dict(arch=dict(n_layers=3, d=192, n_heads=8, attn_dropout=0.2, ffn_factor=4 / 3, ffn_dropout=0.1,
                             res_dropout=0.0), lr=1e-4, wd=1e-5)


def train_dnn(P: Prepared, kind, arch, lr, wd, seed, patience, mix="none", alpha=0.5):
    """Train MLP / FT-Transformer; `mix` applies the same augmentations as ExcelFormer (FTT only for hid_mix)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    f = P.X["train"].shape[1]
    n_out = 1 if P.n_classes <= 2 else P.n_classes
    model = DNN_CLASSES[kind](f, n_out, **arch).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xtr = torch.from_numpy(P.X["train"]).to(DEVICE)
    ytr = torch.from_numpy(P.y["train"]).to(DEVICE)
    mi = torch.from_numpy(P.mi / max(P.mi.sum(), 1e-12)).float().to(DEVICE)
    mix_cfg = ExcelCfg(mix=mix, alpha=alpha)  # only .mix and .alpha are used by mixed_batch_loss
    bs = batch_size_for(P)
    best_val, best_test, best_epoch, bad = -np.inf, None, 0, 0
    t0 = time.time()
    for epoch in range(EXCEL_MAX_EPOCHS):
        model.train()
        idx = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            if len(b) < 2:
                continue
            loss = mixed_batch_loss(model, P.task, Xtr[b], ytr[b], mix_cfg, mi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val = score(P.task, P.y["val"], predict(model, P.X["val"], P.task))
        if not np.isfinite(val):
            break
        if val > best_val:
            best_val, best_epoch, bad = val, epoch, 0
            best_test = score(P.task, P.y["test"], predict(model, P.X["test"], P.task))
        else:
            bad += 1
            if bad >= patience:
                break
    del model, opt
    return dict(val=best_val, test=best_test, epochs=epoch + 1, best_epoch=best_epoch,
                seconds=time.time() - t0)


DNN_PARAMS_PATH = os.path.join(RESULTS_DIR, "dnn_params.json")


def _resumable_study(key, n_trials, enqueue=None):
    """Optuna study stored in RESULTS_DIR/optuna.db: a tuning cut by a disconnect resumes at its next trial.
    Returns (study, trials still to run)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                study_name=key, load_if_exists=True,
                                storage=f"sqlite:///{os.path.abspath(os.path.join(RESULTS_DIR, 'optuna.db'))}")
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if enqueue and not study.trials:
        study.enqueue_trial(enqueue)
    if 0 < len(done) < n_trials:
        print(f"resuming tuning {key}: {len(done)}/{n_trials} trials done")
    return study, max(n_trials - len(done), 0)


def _tuned_params(P: Prepared, kind):
    """Tune once per (dataset, model) and cache best params on Drive; returns (params, tuning seconds)."""
    cache = json.load(open(DNN_PARAMS_PATH)) if os.path.exists(DNN_PARAMS_PATH) else {}
    key = f"{kind}|{P.name}"
    if key in cache:
        return cache[key], 0.0
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def objective(trial):
        arch, lr, wd = _dnn_space(kind, trial, P.X["train"].shape[1])
        try:
            v = train_dnn(P, kind, arch, lr, wd, seed=0, patience=DNN_TUNE_PATIENCE)["val"]
        finally:
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        return v if np.isfinite(v) else -1e9

    study, left = _resumable_study(key, DNN_TUNE_TRIALS)
    study.optimize(objective, n_trials=left)
    cache = json.load(open(DNN_PARAMS_PATH)) if os.path.exists(DNN_PARAMS_PATH) else {}
    cache[key] = study.best_params
    with open(DNN_PARAMS_PATH, "w") as fh:
        json.dump(cache, fh, indent=1)
    return study.best_params, time.time() - t0


def run_dnn(P: Prepared, kind, seed):
    params, tune_s = _tuned_params(P, kind)
    arch, lr, wd = _dnn_from_params(kind, params)
    r = train_dnn(P, kind, arch, lr, wd, seed, patience=DNN_PATIENCE)
    r["seconds"] += tune_s  # tuning cost is charged to the first run of each dataset
    return r


def dnn(kind):
    return lambda P, seed: run_dnn(P, kind, seed)


def _excel_space(trial):
    """Paper Table 8 / tune_fully_after_mix_tune.py without the mixup items (No DA (t)): attention dropout 0.3,
    FFN dropout 0 and IAI scale 0.01 stay fixed."""
    use_wd = trial.suggest_categorical("use_wd", [True, False])
    return ExcelCfg(mix="none", n_layers=trial.suggest_int("n_layers", 2, 5),
                    d=2 ** trial.suggest_int("d_token_exp", 6, 8), n_heads=2 ** trial.suggest_int("n_heads_exp", 2, 5),
                    res_dropout=trial.suggest_float("residual_dropout", 0.0, 0.5),
                    lr=trial.suggest_float("lr", 3e-5, 1e-3, log=True),
                    weight_decay=trial.suggest_float("wd_value", 1e-6, 1e-3, log=True) if use_wd else 0.0)


def run_excel_tuned(P: Prepared, seed):
    """ExcelFormer No DA (t): Optuna (TPE) 50 trials on val, seed 0, early stop 32 as in the official tune scripts,
    first trial = the default config (the official scripts enqueue their starting config). Cached like MLP / FTT;
    final runs use the same patience 32 (EXCEL_TUNED_PATIENCE)."""
    cache = json.load(open(DNN_PARAMS_PATH)) if os.path.exists(DNN_PARAMS_PATH) else {}
    key = f"excel_noda|{P.name}"
    tune_s = 0.0
    if key not in cache:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        t0 = time.time()

        def objective(trial):
            try:
                v = run_excelformer(P, _excel_space(trial), 0, patience=EXCEL_TUNED_PATIENCE)["val"]
            finally:
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
            return v if np.isfinite(v) else -1e9

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        study.enqueue_trial(dict(n_layers=3, d_token_exp=8, n_heads_exp=5, residual_dropout=0.0, lr=1e-4,
                                 use_wd=False))
        study.optimize(objective, n_trials=EXCEL_TUNE_TRIALS)
        cache = json.load(open(DNN_PARAMS_PATH)) if os.path.exists(DNN_PARAMS_PATH) else {}
        cache[key] = study.best_params
        with open(DNN_PARAMS_PATH, "w") as fh:
            json.dump(cache, fh, indent=1)
        tune_s = time.time() - t0
    r = run_excelformer(P, _excel_space(optuna_fixed(cache[key])), seed, patience=EXCEL_TUNED_PATIENCE)
    r["seconds"] += tune_s
    return r


_MIX_NAMES = {"feat_mix": "feat_mix", "hidden_mix": "hid_mix", "none": "none"}


def _excel_mix_space(trial):
    """tune_only_mix.py: the model / training config stays at the default, only the mix is searched."""
    return ExcelCfg(mix=_MIX_NAMES[trial.suggest_categorical("mix_type", ["feat_mix", "hidden_mix", "none"])],
                    alpha=trial.suggest_float("beta", 0.1, 3.0))


def _excel_fully_space(trial):
    """tune_fully_after_mix_tune.py: Table 8 space (as `_excel_space`) plus the mix type and Beta parameter."""
    cfg = _excel_space(trial)
    cfg.mix = _MIX_NAMES[trial.suggest_categorical("mix_type", ["feat_mix", "hidden_mix", "none"])]
    cfg.alpha = trial.suggest_float("beta", 0.1, 3.0)
    return cfg


def _excel_tune(P: Prepared, key, space, enqueue=None):
    """Optuna (TPE) 50 trials on val (seed 0, patience 32), cached in dnn_params.json; returns (params, seconds)."""
    cache = json.load(open(DNN_PARAMS_PATH)) if os.path.exists(DNN_PARAMS_PATH) else {}
    if key in cache:
        return cache[key], 0.0
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def objective(trial):
        try:
            v = run_excelformer(P, space(trial), 0, patience=EXCEL_TUNED_PATIENCE)["val"]
        finally:
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
        return v if np.isfinite(v) else -1e9

    study, left = _resumable_study(key, EXCEL_TUNE_TRIALS, enqueue)
    study.optimize(objective, n_trials=left)
    cache = json.load(open(DNN_PARAMS_PATH)) if os.path.exists(DNN_PARAMS_PATH) else {}
    cache[key] = study.best_params
    with open(DNN_PARAMS_PATH, "w") as fh:
        json.dump(cache, fh, indent=1)
    return study.best_params, time.time() - t0


def run_excel_mix_tuned(P: Prepared, seed):
    """ExcelFormer Mix Tuned (t), paper Table 2: tune_only_mix.py (mix type in {Feat-Mix, Hid-Mix, none},
    Beta in [0.1, 3]; default architecture), 50 trials."""
    params, tune_s = _excel_tune(P, f"excel_mix|{P.name}", _excel_mix_space)
    r = run_excelformer(P, _excel_mix_space(optuna_fixed(params)), seed, patience=EXCEL_TUNED_PATIENCE)
    r["seconds"] += tune_s
    return r


def run_excel_fully_tuned(P: Prepared, seed):
    """ExcelFormer Fully Tuned (t), paper Table 2: tune_fully_after_mix_tune.py, 50 trials over architecture,
    training and mix, starting from the default architecture with the Mix Tuned mix (its first trial)."""
    mix, tune_s = _excel_tune(P, f"excel_mix|{P.name}", _excel_mix_space)  # cached when Mix Tuned ran first
    start = dict(residual_dropout=0.0, n_layers=3, n_heads_exp=5, d_token_exp=8, lr=1e-4, use_wd=False,
                 beta=mix["beta"], mix_type=mix["mix_type"])
    params, s = _excel_tune(P, f"excel_fully|{P.name}", _excel_fully_space, enqueue=start)
    r = run_excelformer(P, _excel_fully_space(optuna_fixed(params)), seed, patience=EXCEL_TUNED_PATIENCE)
    r["seconds"] += tune_s + s
    return r


# --- Pre-trained baselines, default hyperparameters, fine-tuned per dataset (paper Sec. 6.1) ---------------------
XTAB_CKPT_URL = "https://github.com/BingzhaoZhu/XTab/raw/main/pretrained%20checkpoints/iter_2k.ckpt"
XTAB_EPOCHS, XTAB_BATCH, XTAB_LR, XTAB_WD = 3, 128, 1e-4, 1e-5  # XTab runexample.py defaults (max_epochs 3, bs 128)


def _xtab_backbone():
    """XTab's shared pre-trained backbone (after 2000 pre-training iterations): an FT-Transformer encoder with
    3 blocks, d = 192, ReGLU FFN with hidden 192, no LayerNorm before the first attention."""
    path = os.path.join(DATA_DIR, "xtab_iter_2k.ckpt")
    if not os.path.exists(path):
        urllib.request.urlretrieve(XTAB_CKPT_URL, path + ".part")
        os.replace(path + ".part", path)
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def run_xtab(P: Prepared, seed):
    """XTab (d): our FT-Transformer with the XTab backbone weights loaded; the feature tokenizer, [CLS] token and
    head are dataset specific and randomly initialised (as in XTab). Fine-tuned with its default settings."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    f = P.X["train"].shape[1]
    n_out = 1 if P.n_classes <= 2 else P.n_classes
    model = FTTransformer(f, n_out, n_layers=3, d=192, n_heads=8, attn_dropout=0.2, ffn_factor=1.0,
                          ffn_dropout=0.1, res_dropout=0.0)
    sd = _xtab_backbone()
    with torch.no_grad():
        for i, blk in enumerate(model.blocks):
            g = lambda k: sd[f"blocks.{i}.{k}"]
            blk.att.in_proj_weight.copy_(torch.cat([g("attention.W_q.weight"), g("attention.W_k.weight"),
                                                    g("attention.W_v.weight")]))
            blk.att.in_proj_bias.copy_(torch.cat([g("attention.W_q.bias"), g("attention.W_k.bias"),
                                                  g("attention.W_v.bias")]))
            blk.att.out_proj.weight.copy_(g("attention.W_out.weight"))
            blk.att.out_proj.bias.copy_(g("attention.W_out.bias"))
            blk.ffn_in.weight.copy_(g("ffn.linear_first.weight"))
            blk.ffn_in.bias.copy_(g("ffn.linear_first.bias"))
            blk.ffn_out.weight.copy_(g("ffn.linear_second.weight"))
            blk.ffn_out.bias.copy_(g("ffn.linear_second.bias"))
            blk.ln2.weight.copy_(g("ffn_normalization.weight"))
            blk.ln2.bias.copy_(g("ffn_normalization.bias"))
            if i > 0:
                blk.ln1.weight.copy_(g("attention_normalization.weight"))
                blk.ln1.bias.copy_(g("attention_normalization.bias"))
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=XTAB_LR, weight_decay=XTAB_WD)
    Xtr = torch.from_numpy(P.X["train"]).to(DEVICE)
    ytr = torch.from_numpy(P.y["train"]).to(DEVICE)
    best_val, best_test, best_epoch = -np.inf, None, 0
    t0 = time.time()
    for epoch in range(XTAB_EPOCHS):
        model.train()
        idx = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(idx), XTAB_BATCH):
            b = idx[i:i + XTAB_BATCH]
            if len(b) < 2:
                continue
            loss = _loss(P.task, model(Xtr[b]), ytr[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val = score(P.task, P.y["val"], predict(model, P.X["val"], P.task))
        if val > best_val:
            best_val, best_epoch = val, epoch
            best_test = score(P.task, P.y["test"], predict(model, P.X["test"], P.task))
    return dict(val=best_val, test=best_test, epochs=XTAB_EPOCHS, best_epoch=best_epoch, seconds=time.time() - t0)


TRANSTAB_EPOCHS, TRANSTAB_PATIENCE, TRANSTAB_BATCH, TRANSTAB_LR = 50, 5, 64, 1e-4  # transtab README / train() defaults


def _transtab_frames(P: Prepared):
    """Raw columns with their names: numerical (already quantile-normalized) and categorical (codes as text)."""
    ds = P.raw
    num, cat = [f"num_{c}" for c in ds["num_names"]], [f"cat_{c}" for c in ds["cat_names"]]
    frames = {}
    for k, (Xn, Xc, _) in ds["splits"].items():
        parts = []
        if Xn is not None:
            parts.append(pd.DataFrame(np.nan_to_num(Xn), columns=num))
        if Xc is not None:
            parts.append(pd.DataFrame(Xc.astype(int).astype(str), columns=cat))
        frames[k] = pd.concat(parts, axis=1)
    return frames, num, cat


def run_transtab(P: Prepared, seed):
    """TransTab (d): `transtab.build_classifier` with its default architecture (hidden 128, 2 layers, 8 heads,
    FFN 256), trained from scratch (no public pre-trained checkpoint) with lr 1e-4, batch 64, up to 50 epochs and
    early stopping 5 on the val metric. Regression: the single output trained with MSE."""
    import transtab

    torch.manual_seed(seed)
    np.random.seed(seed)
    frames, num, cat = _transtab_frames(P)
    model = transtab.build_classifier(categorical_columns=cat, numerical_columns=num,
                                      num_class=max(P.n_classes, 2), device=str(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=TRANSTAB_LR, weight_decay=0.0)
    ytr = torch.from_numpy(P.y["train"]).to(DEVICE)

    @torch.no_grad()
    def pred(k):
        model.eval()
        outs = [model(frames[k].iloc[i:i + 256])[0] for i in range(0, len(frames[k]), 256)]
        out = torch.cat(outs)
        if P.task == "binclass":
            return torch.sigmoid(out.squeeze(-1)).cpu().numpy()
        if P.task == "multiclass":
            return out.softmax(-1).cpu().numpy()
        return out.squeeze(-1).cpu().numpy()

    best_val, best_test, best_epoch, bad = -np.inf, None, 0, 0
    t0 = time.time()
    for epoch in range(TRANSTAB_EPOCHS):
        model.train()
        idx = np.random.permutation(len(ytr))
        for i in range(0, len(idx), TRANSTAB_BATCH):
            b = idx[i:i + TRANSTAB_BATCH]
            if len(b) < 2:
                continue
            logits, _ = model(frames["train"].iloc[b])
            loss = _loss(P.task, logits, ytr[torch.from_numpy(b).to(DEVICE)]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val = score(P.task, P.y["val"], pred("val"))
        if val > best_val:
            best_val, best_epoch, bad = val, epoch, 0
            best_test = score(P.task, P.y["test"], pred("test"))
        else:
            bad += 1
            if bad >= TRANSTAB_PATIENCE:
                break
    del model, opt
    return dict(val=best_val, test=best_test, epochs=epoch + 1, best_epoch=best_epoch, seconds=time.time() - t0)


def ftt_default(mix, patience=None):
    """FT-Transformer with its default configuration and the given augmentation (Table 5 backbone)."""
    patience = EXCEL_PATIENCE if patience is None else patience
    return lambda P, seed: train_dnn(P, "ftt", FTT_DEFAULT["arch"], FTT_DEFAULT["lr"], FTT_DEFAULT["wd"], seed,
                                     patience=patience, mix=mix)


# %% [markdown] cpu
# ## GBDT baselines (default + Optuna-tuned on the validation split; always on CPU)

# %% cpu
def _gbdt_fit_predict(kind, P: Prepared, params, seed):
    Xtr, ytr, Xva, yva = P.X["train"], P.y["train"], P.X["val"], P.y["val"]
    if kind == "xgboost":
        import xgboost as xgb
        obj = {"binclass": "binary:logistic", "multiclass": "multi:softprob", "regression": "reg:squarederror"}[P.task]
        m = xgb.XGBClassifier if P.n_classes > 1 else xgb.XGBRegressor
        model = m(n_estimators=4096, early_stopping_rounds=50, objective=obj, random_state=seed,
                  tree_method="hist", device="cpu", verbosity=0, **params)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    else:
        import catboost as cb
        m = cb.CatBoostClassifier if P.n_classes > 1 else cb.CatBoostRegressor
        model = m(iterations=4096, early_stopping_rounds=50, od_pval=0.001, random_seed=seed, verbose=False,
                  task_type="CPU", **params)
        model.fit(Xtr, ytr, eval_set=(Xva, yva))

    def pred(X):
        if P.task == "binclass":
            return model.predict_proba(X)[:, 1]
        if P.task == "multiclass":
            return model.predict_proba(X)
        return model.predict(X)

    return score(P.task, yva, pred(Xva)), score(P.task, P.y["test"], pred(P.X["test"]))


def _zero_or_log(trial, name, lo, hi):
    """Paper Table 9: {0, LogUniform[lo, hi]}."""
    if trial.suggest_categorical(f"{name}_is_zero", [True, False]):
        return 0.0
    return trial.suggest_float(name, lo, hi, log=True)


def _suggest(kind, trial):
    if kind == "xgboost":  # search space after Gorishniy et al. (2021), as used by the paper
        return dict(max_depth=trial.suggest_int("max_depth", 3, 10),
                    min_child_weight=trial.suggest_float("min_child_weight", 1e-8, 1e5, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    learning_rate=trial.suggest_float("learning_rate", 1e-5, 1, log=True),
                    colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    gamma=_zero_or_log(trial, "gamma", 1e-8, 1e2),
                    reg_lambda=_zero_or_log(trial, "reg_lambda", 1e-8, 1e2),
                    reg_alpha=_zero_or_log(trial, "reg_alpha", 1e-8, 1e2))
    return dict(depth=trial.suggest_int("depth", 3, 10),
                learning_rate=trial.suggest_float("learning_rate", 1e-5, 1, log=True),
                bagging_temperature=trial.suggest_float("bagging_temperature", 0, 1),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 10, log=True),
                leaf_estimation_iterations=trial.suggest_int("leaf_estimation_iterations", 1, 10))


def run_gbdt(P: Prepared, kind, tuned, seed):
    t0 = time.time()
    params = {}
    if tuned:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(lambda t: _gbdt_fit_predict(kind, P, _suggest(kind, t), seed)[0],
                       n_trials=GBDT_TUNE_TRIALS)
        params = _suggest(kind, optuna.trial.FixedTrial(study.best_params))
    val, test = _gbdt_fit_predict(kind, P, params, seed)
    return dict(val=val, test=test, seconds=time.time() - t0)


# %% [markdown]
# ## Resumable experiment runner

# %%
CSV_COLUMNS = ["dataset", "task", "n_train", "n_features", "model", "seed", "val", "test",
               "seconds", "epochs", "best_epoch", "error"]


def run_grid(csv_name, datasets: dict, models: dict, seeds_for):
    """models: {label: callable(P, seed) -> result dict}. Appends one CSV row per (dataset, model, seed)."""
    path = os.path.join(RESULTS_DIR, csv_name)
    done = set()
    if os.path.exists(path):
        prev = pd.read_csv(path).dropna(subset=["test"])  # failed runs are retried on the next call
        done = set(zip(prev.dataset, prev.model, prev.seed))
    for name, ds in datasets.items():
        P = None
        for seed in seeds_for(name):
            for label, fn in models.items():
                if (name, label, seed) in done:
                    continue
                if P is None:
                    P = prepare(name, ds)
                try:
                    r = fn(P, seed)
                except Exception as e:  # keep the grid going; the failure is recorded
                    print(f"FAILED {name} | {label} | seed {seed}: {e!r}")
                    r = dict(val=np.nan, test=np.nan, error=repr(e)[:200])
                row = dict(dataset=name, task=P.task, n_train=len(P.y["train"]),
                           n_features=P.X["train"].shape[1], model=label, seed=seed, **r)
                pd.DataFrame([row]).reindex(columns=CSV_COLUMNS).to_csv(
                    path, mode="a", header=not os.path.exists(path), index=False)
                print(f"{name[:40]:40s} | {label:22s} | seed {seed} | test {r['test']:.4f} | "
                      f"{r.get('seconds', 0):.0f}s")
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    return pd.read_csv(path)


def excel(patience=None, **kw):
    return lambda P, seed: run_excelformer(P, ExcelCfg(**kw), seed, patience=patience)


def gbdt(kind, tuned):
    return lambda P, seed: run_gbdt(P, kind, tuned, seed)


# %% [markdown]
# ## Load data

# %%
small_index = list_datasets("small")
print(small_index.task.value_counts())
small = load_datasets("small", set(SMALL_DATASETS))
print("small datasets loaded:", len(small))

if RUN_LARGE and LARGE_DATASETS:
    print(list_datasets("large").to_string())
    large = load_datasets("large", set(LARGE_DATASETS))
    print("large datasets loaded:", {k: (v["task"], len(v["splits"]["train"][2])) for k, v in large.items()})
else:
    large = {}


# %% [markdown] cpu
# ## Experiment 1a / 1b — GBDT part (Table 1 small / Table 2 large)

# %% cpu
GBDT_MODELS = {
    "XGBoost (d)": gbdt("xgboost", False),
    "XGBoost (t)": gbdt("xgboost", True),
    "CatBoost (d)": gbdt("catboost", False),
    "CatBoost (t)": gbdt("catboost", True),
}
res_gbdt_small = run_grid("exp1_gbdt_small.csv", small, GBDT_MODELS, lambda n: SEEDS_SMALL)

# %% cpu
res_gbdt_large = run_grid("exp1_gbdt_large.csv", large, GBDT_MODELS, lambda n: SEEDS_LARGE) if large else None

# %% [markdown] gpu
# ## Experiment 1a — Table 1 (small datasets), neural part
# Table 1 ranks each ExcelFormer setting (one column each) against the same baselines. Columns run here:
# "No DA (t)" first, then "Feat-Mix (d)" and "Hid-Mix (d)". Baselines: XGBoost (t), CatBoost (t) (CPU notebook),
# FTT (t), MLP (t), DCN v2 (t), AutoInt (t), SAINT (t) (tuned once per dataset, seed 0), TransTab (d), XTab (d).
# "ExcelFormer No-DA (d)" is kept as an extra reference row (not in the paper).

# %% gpu
NN_MODELS = {
    "ExcelFormer No-DA (t)": lambda P, seed: run_excel_tuned(P, seed),
    "ExcelFormer No-DA (d)": excel(mix="none"),
    "ExcelFormer Feat-Mix (d)": excel(mix="feat_mix"),
    "ExcelFormer Hid-Mix (d)": excel(mix="hid_mix"),
    "MLP (t)": dnn("mlp"),   # tuned once per dataset (seed 0), see "DNN baselines"
    "FTT (t)": dnn("ftt"),
    "DCN v2 (t)": dnn("dcn2"),
    "AutoInt (t)": dnn("autoint"),
    "SAINT (t)": dnn("saint"),
    "TransTab (d)": run_transtab,
    "XTab (d)": run_xtab,
}
res_nn_small = run_grid("exp1_nn_small.csv", small, NN_MODELS, lambda n: SEEDS_SMALL)

# %% [markdown] gpu
# ## Experiment 1b — Table 2 (large datasets), neural part (`RUN_LARGE`)
# Table 2 models: XGBoost / CatBoost / FTT with default and tuned hyperparameters, ExcelFormer Feat-Mix (d),
# Hid-Mix (d), Mix Tuned (t) and Fully Tuned (t) (official tune_only_mix.py / tune_fully_after_mix_tune.py,
# 50 trials each, tuned once per dataset with seed 0; Fully Tuned starts from the Mix Tuned result).

# %% gpu
LARGE_NN_MODELS = {
    "ExcelFormer Feat-Mix (d)": excel(mix="feat_mix"),
    "ExcelFormer Hid-Mix (d)": excel(mix="hid_mix"),
    "FTT (d)": ftt_default("none"),
    "FTT (t)": dnn("ftt"),
    "ExcelFormer Mix Tuned (t)": run_excel_mix_tuned,
    "ExcelFormer Fully Tuned (t)": run_excel_fully_tuned,
}
res_nn_large = run_grid("exp1_nn_large.csv", large, LARGE_NN_MODELS, lambda n: SEEDS_LARGE) if large else None

# %% [markdown] gpu
# ## Experiment 2a — architecture ablation (Table 4, no data augmentation)

# Paper setting: the "GLU" column switches both the GLU FFN and the GLU embedding layer (Sec. 3.2), so rows
# without GLU use a linear embedding and a vanilla FFN; early stopping patience 32. All 48 small datasets.

# %% gpu
def abl(spa, iai, glu):
    return excel(patience=ABL_PATIENCE, spa=spa, iai=iai, glu=glu, glu_tokenizer=glu)


ABL_ARCH = {
    "baseline": abl(False, False, False),
    "+IAI": abl(False, True, False),
    "+SPA": abl(True, False, False),
    "+SPA+IAI": abl(True, True, False),
    "+GLU": abl(False, False, True),
    "+SPA+IAI+GLU (ExcelFormer)": abl(True, True, True),
}
res_abl_arch = run_grid("exp2a_ablation_arch.csv", small, ABL_ARCH, lambda n: SEEDS_SMALL)

# %% [markdown] gpu
# ## Experiment 2b — data augmentation comparison (Table 5)
# Backbones as in the paper: the real FT-Transformer [30] with its default configuration (Gorishniy et al. 2021:
# 3 layers, d = 192, 8 heads, attention dropout 0.2, FFN factor 4/3, FFN dropout 0.1, lr 1e-4, wd 1e-5), and
# ExcelFormer with its default configuration. Ranks are computed separately per backbone.

# %% gpu
ABL_DA = {}
for mix, lab in [("none", "N/A"), ("mixup", "Mixup"), ("cutmix", "CutMix"),
                 ("feat_mix", "Feat-Mix"), ("hid_mix", "Hid-Mix")]:
    ABL_DA[f"FTT | {lab}"] = ftt_default(mix, patience=ABL_PATIENCE)
    ABL_DA[f"ExcelFormer | {lab}"] = excel(patience=ABL_PATIENCE, mix=mix)
res_abl_da = run_grid("exp2b_ablation_da.csv", small, ABL_DA, lambda n: SEEDS_SMALL)

# %% [markdown] gpu
# ## Experiment 3 — rank report vs. the paper
# Per dataset: average test score over seeds, rank models (1 = best, ties averaged), then mean ± std over
# datasets — the paper's protocol (Appendix E).

# %% gpu
PAPER = {
    # Table 1: one column per ExcelFormer setting, each ranked against the same 9 baselines (10 models)
    "Table 1 ExcelFormer No-DA (t)": {
        "XGBoost (t)": "4.20", "CatBoost (t)": "4.61", "FTT (t)": "4.32", "MLP (t)": "5.23", "DCN v2 (t)": "6.01",
        "AutoInt (t)": "5.70", "SAINT (t)": "5.48", "TransTab (d)": "6.78", "XTab (d)": "8.56",
        "ExcelFormer No-DA (t)": "4.11"},
    "Table 1 ExcelFormer Feat-Mix (d)": {
        "XGBoost (t)": "4.21", "CatBoost (t)": "4.57", "FTT (t)": "4.35", "MLP (t)": "5.27", "DCN v2 (t)": "5.96",
        "AutoInt (t)": "5.78", "SAINT (t)": "5.48", "TransTab (d)": "6.80", "XTab (d)": "8.68",
        "ExcelFormer Feat-Mix (d)": "3.91"},
    "Table 1 ExcelFormer Hid-Mix (d)": {
        "XGBoost (t)": "4.29", "CatBoost (t)": "4.63", "FTT (t)": "4.41", "MLP (t)": "5.26", "DCN v2 (t)": "5.99",
        "AutoInt (t)": "5.77", "SAINT (t)": "5.56", "TransTab (d)": "6.82", "XTab (d)": "8.67",
        "ExcelFormer Hid-Mix (d)": "3.62"},
    "Table 2 (large, default)": {"XGBoost (d)": "8.52", "CatBoost (d)": "7.52",
                                 "ExcelFormer Feat-Mix (d)": "6.62", "ExcelFormer Hid-Mix (d)": "4.76"},
    "Table 4": {"baseline": "4.31", "+IAI": "3.87", "+SPA": "3.73", "+SPA+IAI": "2.45", "+GLU": "3.71",
                "+SPA+IAI+GLU (ExcelFormer)": "2.31"},
    "Table 5 FTT": {"N/A": "3.28", "Mixup": "3.80", "CutMix": "2.91", "Feat-Mix": "2.50", "Hid-Mix": "2.24"},
    "Table 5 ExcelFormer": {"N/A": "3.68", "Mixup": "3.46", "CutMix": "2.88", "Feat-Mix": "2.38", "Hid-Mix": "2.36"},
}


def rank_table(df, models=None, by_task=False):
    df = df.dropna(subset=["test"])
    if models is not None:
        df = df[df.model.isin(models)]
    mean = df.groupby(["dataset", "model"]).test.mean().unstack()
    mean = mean.dropna().round(10)  # only datasets where every model finished; float noise must not split a tie
    ranks = mean.rank(axis=1, ascending=False)
    out = pd.DataFrame({"rank_mean": ranks.mean(), "rank_std": ranks.std(), "n_datasets": len(ranks)})
    return out.sort_values("rank_mean").round(2)


def show(title, df, models=None, paper_key=None, rename=None):
    t = rank_table(df, models)
    if rename:
        t.index = [rename(i) for i in t.index]
    if paper_key:
        t["paper_rank"] = [PAPER[paper_key].get(i, "") for i in t.index]
    print(f"\n=== {title} ===")
    print(t.to_string())
    return t


def _read(name):
    path = os.path.join(RESULTS_DIR, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def _merge(*names):
    parts = [d for d in map(_read, names) if d is not None]
    return pd.concat(parts, ignore_index=True) if parts else None


# Exp 1 = GBDT rows (CPU notebook) + ExcelFormer / MLP / FTT rows (GPU notebook); only datasets where every
# model has finished are ranked.
res_main_small = _merge("exp1_gbdt_small.csv", "exp1_nn_small.csv")
res_main_large = _merge("exp1_gbdt_large.csv", "exp1_nn_large.csv")
res_abl_arch = _read("exp2a_ablation_arch.csv")
res_abl_da = _read("exp2b_ablation_da.csv")

TABLE1_BASELINES = ["XGBoost (t)", "CatBoost (t)", "FTT (t)", "MLP (t)", "DCN v2 (t)", "AutoInt (t)", "SAINT (t)",
                    "TransTab (d)", "XTab (d)"]
TABLE1_COLUMNS = ["ExcelFormer No-DA (t)", "ExcelFormer Feat-Mix (d)", "ExcelFormer Hid-Mix (d)"]

reports = {}
reports["exp1_small_all"] = show("Exp 1a — small datasets, every model", res_main_small)
_have = set(res_main_small.dropna(subset=["test"]).model)
_subsets = {"all": res_main_small,  # every dataset where all models finished (48 once the extra 30 are done)
            "first18": res_main_small[res_main_small.dataset.isin(SMALL_DATASETS_BASE)],
            "extra30": res_main_small[res_main_small.dataset.isin(EXTRA_SMALL_DATASETS)]}
for sub, df_sub in _subsets.items():
    if df_sub.empty:
        continue
    for col in [c for c in TABLE1_COLUMNS if c in _have]:  # Table 1: one ExcelFormer setting + the baselines
        models = [m for m in TABLE1_BASELINES if m in _have] + [col]
        reports[f"exp1a_{sub}_{col}"] = show(f"Exp 1a ({sub}) — Table 1 column {col}", df_sub, models,
                                             paper_key=f"Table 1 {col}")
if res_main_large is not None:
    reports["exp1b_large"] = show("Exp 1b — Table 2, large datasets", res_main_large)
if res_abl_arch is not None:
    reports["exp2a"] = show("Exp 2a — Table 4 ablation", res_abl_arch, paper_key="Table 4")
for bb in (["FTT", "ExcelFormer"] if res_abl_da is not None else []):
    reports[f"exp2b_{bb}"] = show(
        f"Exp 2b — Table 5, {bb} backbone", res_abl_da, [m for m in res_abl_da.model.unique() if m.startswith(bb)],
        paper_key=f"Table 5 {bb}", rename=lambda s: s.split(" | ")[1])

print("\nPaper reference values (note: paper ranks are over a different model set / 96 datasets):")
print(json.dumps(PAPER, indent=1, ensure_ascii=False))

# %% gpu
# Raw per-dataset scores (mean over seeds) and runtimes, for the write-up.
summary = (res_main_small.groupby(["dataset", "model"]).agg(test=("test", "mean"), sd=("test", "std"),
                                                             seconds=("seconds", "mean")).round(4))
summary.to_csv(os.path.join(RESULTS_DIR, "exp1_small_per_dataset.csv"))
with open(os.path.join(RESULTS_DIR, "rank_report.txt"), "w") as fh:
    for k, v in reports.items():
        fh.write(f"=== {k} ===\n{v.to_string()}\n\n")
print("saved to", RESULTS_DIR)

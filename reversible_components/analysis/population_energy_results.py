"""
Population-specific energies from mutation rates


1. Loads substitution probabilities for:
       - African   (column 2 in ng-...tab8.csv)
       - Asian     (column 3)
       - European  (column 4)
       - Mean      (average of the three)
2. For each population p in {afr, asn, eur}:
       - builds a log-ratio dataset y_p = log(v_p(s1,s2) / v_p(s2,s1))
       - trains a Siamese single-head network with interaction_len = 7
         using 20-fold cross-validation
       - trains a final model on ALL data for that population
       - extracts an energy E_p(w) for all 7-mers w in the dataset
3. Builds a shared ("equilibrium") energy
       E_mean(w) = (E_afr(w) + E_asn(w) + E_eur(w)) / 3
4. Analysis & plots:
       - histograms of ΔE_p(w) = E_p(w) - E_mean(w)
       - distribution of std_pop(w) = std(E_afr, E_asn, E_eur)
       - scatter plots E_p vs E_q between populations
       - "own vs shared energy" performance:
             * for each population p, compare
               Pearson( y_p , E_p(s1) - E_p(s2) )
               vs
               Pearson( y_p , E_mean(s1) - E_mean(s2) )
   All CSVs and figures are saved under OUTPUT_DIR.
"""

import os
import math
import random
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

DATA_CSV   = "ng-Copy1.3511-tab8.csv"   # original mutation file
OUTPUT_DIR = "population_energy_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colors requested
COLOR_GREEN = "#8FA98F"   # main model color (African)
COLOR_ROSE  = "#B98F8F"   # Asian
COLOR_KDE   = "#4B5C4B"   # KDE / Eur / contours

COLOR_AFR = COLOR_GREEN
COLOR_ASN = COLOR_ROSE
COLOR_EUR = "#A4B1D9"     # soft lavender
COLOR_MEAN = "#888888"    # grey for shared

sns.set_style("whitegrid")
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["font.size"] = 13
plt.rcParams["savefig.dpi"] = 300

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# UTILITIES: Chargaff dataset
# ---------------------------------------------------------------------

def set_seed(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(1337)


def rev_com(s: str, bc={"A": "T", "C": "G", "G": "C", "T": "A"}) -> str:
    return "".join(bc[b] for b in s[::-1])


def get_data_2(fname: str, which="mean") -> Dict[Tuple[str, str], float]:
    """
    Reads the original CSV and returns a dict:
        (s1, s2) -> probability of substitution s1 -> s2

    Columns in ng-...tab8.csv:
        0: Reference-sequences       (s1)
        1: Alternative-sequence      (s2)
        2: African autosomal substitution probability
        3: Asian   autosomal substitution probability
        4: European autosomal substitution probability
        5: Reverse complement reference
        6: Reverse complement alternative

    If which="mean", use the mean of columns 2,3,4.
    If which is 2,3,4, use that specific population.
    """
    d = {}
    with open(fname) as f:
        for line in f:
            if "Reference-sequences" in line:
                continue
            v = line.strip().split(";")
            s1, ms1, african, asian, eu, s2, ms2 = v
            if which == "mean":
                m = (float(african) + float(asian) + float(eu)) / 3.0
            else:
                m = float(v[which])
            d[(s1, ms1)] = m
            d[(s2, ms2)] = m
    return d


def one_hot(b: str) -> List[float]:
    bases = "ACGT"
    x = [0.0] * 4
    x[bases.index(b)] = 1.0
    return x


def one_hot_list(s: str) -> List[List[float]]:
    return [one_hot(b) for b in s]


def make_input_list(d: Dict[Tuple[str, str], float]):
    """
    As in the original notebook:
    builds paired inputs (X1, X2) and targets y = log(p(s1->s2)/p(s2->s1)),
    duplicating each pair in both directions.
    """
    XL, XR, y = [], [], []
    seen = set()
    for s1, s2 in d.keys():
        if (s1, s2) in seen or (s2, s1) not in d:
            continue
        p12 = d[(s1, s2)]
        p21 = d[(s2, s1)]
        # direction 1: s1 -> s2
        XL.append(one_hot_list(s1))
        XR.append(one_hot_list(s2))
        y.append(math.log(p12 / p21))
        # direction 2: s2 -> s1
        XL.append(one_hot_list(s2))
        XR.append(one_hot_list(s1))
        y.append(math.log(p21 / p12))
        seen.add((s1, s2))
        seen.add((s2, s1))
    return np.array(XL), np.array(XR), np.array(y, dtype=np.float32)


# ---------------------------------------------------------------------
# PyTorch helpers
# ---------------------------------------------------------------------

def to_channels_first(x: np.ndarray) -> torch.Tensor:
    # (N, L, C) -> (N, C, L)
    t = torch.as_tensor(x, dtype=torch.float32)
    return t.permute(0, 2, 1).contiguous()


class PairDataset(Dataset):
    def __init__(self, X1: np.ndarray, X2: np.ndarray, y: np.ndarray):
        self.X1 = to_channels_first(X1)
        self.X2 = to_channels_first(X2)
        self.y  = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return self.X1.shape[0]

    def __getitem__(self, i):
        return self.X1[i], self.X2[i], self.y[i]


class EarlyStopping:
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = float("inf")
        self.wait = 0
        self.stop = False

    def step(self, val: float) -> bool:
        improved = (self.best - val) > self.min_delta
        if improved:
            self.best = val
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stop = True
        return self.stop


class BaseFeatureNet(nn.Module):
    """
    Same as earlier: Conv1d along the sequence, then global average pooling.
    interaction_len = kernel size of the first conv (here 7).
    """

    def __init__(self, n_filters: List[int], interaction_len: int):
        super().__init__()
        layers: List[nn.Module] = []
        in_c = 4
        for i, f in enumerate(n_filters):
            if i == 0:
                conv = nn.Conv1d(in_channels=in_c, out_channels=f,
                                 kernel_size=interaction_len, padding=0)
            else:
                conv = nn.Conv1d(in_channels=in_c, out_channels=f,
                                 kernel_size=1, padding=0)
            layers.append(conv)
            layers.append(nn.ReLU())
            in_c = f
        layers.append(nn.Conv1d(in_channels=in_c, out_channels=1,
                                kernel_size=1, padding=0))
        layers.append(nn.ReLU())
        self.feat = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

    def forward(self, x):
        z = self.feat(x)
        z = self.gap(z)
        z = self.flatten(z)
        return z  # shape (N,1)


class SiameseDiffModel(nn.Module):
    """
    Single-head Siamese:
        output = E(s1) - E(s2)
    """

    def __init__(self, base: BaseFeatureNet):
        super().__init__()
        self.base = base

    def forward(self, x1, x2):
        e1 = self.base(x1)
        e2 = self.base(x2)
        return e1 - e2


def train_diff_model(model: SiameseDiffModel,
                     X1: np.ndarray, X2: np.ndarray, y: np.ndarray,
                     batch_size: int = 128,
                     epochs: int = 80,
                     lr: float = 1e-3,
                     patience: int = 8,
                     verbose: bool = False):
    ds = PairDataset(X1, X2, y)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.SmoothL1Loss()
    es = EarlyStopping(patience=patience)

    for ep in range(epochs):
        model.train()
        loss_sum, n = 0.0, 0
        for a, b, t in dl:
            a = a.to(DEVICE)
            b = b.to(DEVICE)
            t = t.to(DEVICE)
            optimizer.zero_grad()
            pred = model(a, b)
            loss = crit(pred, t)
            loss.backward()
            optimizer.step()
            bs = a.shape[0]
            loss_sum += loss.item() * bs
            n += bs
        epoch_loss = loss_sum / max(1, n)
        if verbose:
            print(f"Epoch {ep+1}/{epochs} - loss={epoch_loss:.6f}")
        if es.step(epoch_loss):
            if verbose:
                print("Early stopping.")
            break
    return model


@torch.no_grad()
def predict_diff(model: SiameseDiffModel,
                 X1: np.ndarray, X2: np.ndarray,
                 batch_size: int = 512) -> np.ndarray:
    ds = PairDataset(X1, X2, np.zeros_like(X1[:, 0, 0]))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.eval().to(DEVICE)
    outs = []
    for a, b, _ in dl:
        a = a.to(DEVICE)
        b = b.to(DEVICE)
        p = model(a, b)
        outs.append(p.cpu().numpy())
    return np.concatenate(outs, axis=0).squeeze(-1)


def safe_pearson(x, y) -> float:
    x = np.asarray(x)
    y = np.asarray(y)
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return pearsonr(x, y)[0]


def cv_siamese_diff_k(X1, X2, y,
                      interaction_len: int,
                      n_splits: int = 20,
                      epochs: int = 80,
                      batch_size: int = 128,
                      lr: float = 1e-3,
                      patience: int = 8,
                      verbose: bool = False):
    """
    20-fold CV for a given population.
    Returns:
        summary dict (mean/std) and list of per-fold dicts.
    """
    N = X1.shape[0]
    idx_all = np.arange(N)

    pearsons = []
    mses = []
    details = []

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=1337)
    for fold, (tr, te) in enumerate(kf.split(idx_all), start=1):
        XL1, XL2, y_tr = X1[tr], X2[tr], y[tr]
        XT1, XT2, y_te = X1[te], X2[te], y[te]

        base = BaseFeatureNet([8, 8, 8], interaction_len=interaction_len)
        model = SiameseDiffModel(base)
        model = train_diff_model(model, XL1, XL2, y_tr,
                                 batch_size=batch_size,
                                 epochs=epochs,
                                 lr=lr,
                                 patience=patience,
                                 verbose=verbose)

        pred = predict_diff(model, XT1, XT2)
        p = safe_pearson(pred, y_te)
        m = float(np.mean((pred - y_te) ** 2))

        pearsons.append(p)
        mses.append(m)

        details.append({
            "k": interaction_len,
            "fold": fold,
            "pearson": p,
            "mse": m,
            "n_test": len(y_te)
        })

        if verbose:
            print(f"[CV] k={interaction_len} fold={fold} Pearson={p:.4f}, MSE={m:.4e}")

    pearsons = np.array(pearsons)
    mses = np.array(mses)

    summary = {
        "k": interaction_len,
        "pearson_mean": float(np.nanmean(pearsons)),
        "pearson_std": float(np.nanstd(pearsons, ddof=1)),
        "mse_mean": float(np.nanmean(mses)),
        "mse_std": float(np.nanstd(mses, ddof=1)),
    }
    return summary, details


# ---------------------------------------------------------------------
# ENERGY EXTRACTION
# ---------------------------------------------------------------------

def infer_energies_for_sequences(base_net: BaseFeatureNet,
                                 sequences: List[str],
                                 batch_size: int = 512) -> Dict[str, float]:
    """
    Given a trained BaseFeatureNet and a list of sequences (all same length),
    returns a dict seq -> E(seq).
    """
    X = np.array([one_hot_list(s) for s in sequences], dtype=np.float32)
    X_t = to_channels_first(X)
    ds = torch.utils.data.TensorDataset(X_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    base_net.eval().to(DEVICE)
    energies = []
    with torch.no_grad():
        for (xb,) in dl:
            xb = xb.to(DEVICE)
            e = base_net(xb)
            energies.append(e.cpu().numpy())
    energies = np.concatenate(energies, axis=0).squeeze(-1)
    return {s: float(e) for s, e in zip(sequences, energies)}


# ---------------------------------------------------------------------
# ANALYSIS / PLOTTING HELPERS
# ---------------------------------------------------------------------

def savefig(name: str):
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    plt.savefig(path, bbox_inches="tight")
    print(f"[FIG] saved {path}")


def fmt_y(ax):
    def _fmt(x, pos):
        return f"{x:.2f}"
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt))


# ---------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------

def main():
    print("=== Population-specific energies – start ===")

    # 1) Load "mean" dataset to define the canonical list of 7-mers
    print("[LOAD] mean dataset to define sequence universe")
    d_mean = get_data_2(DATA_CSV, which="mean")
    seq_set = set()
    for (s1, s2) in d_mean.keys():
        seq_set.add(s1)
        seq_set.add(s2)
    seq_list = sorted(seq_set)
    print(f"  Found {len(seq_list)} unique 7-mers")

    # store population-specific dictionaries for later use
    pop_defs = {
        "afr": 2,
        "asn": 3,
        "eur": 4
    }

    pop_colors = {
        "afr": COLOR_AFR,
        "asn": COLOR_ASN,
        "eur": COLOR_EUR
    }

    # for later performance comparison
    pop_datasets = {}
    pop_energies = {}
    pop_cv_summaries = {}

    # 2) Per-population CV + final model + energies
    for pop_name, col_idx in pop_defs.items():
        print(f"\n=== Population: {pop_name.upper()} ===")
        d_pop = get_data_2(DATA_CSV, which=col_idx)
        X1, X2, y = make_input_list(d_pop)
        pop_datasets[pop_name] = (d_pop, X1, X2, y)

        print(f"  Dataset size: {X1.shape[0]} pairs")

        # 2a) 20-fold CV
        summary, details = cv_siamese_diff_k(
            X1, X2, y,
            interaction_len=7,
            n_splits=20,
            epochs=80,
            batch_size=128,
            lr=1e-3,
            patience=8,
            verbose=False
        )
        pop_cv_summaries[pop_name] = summary
        df_details = pd.DataFrame(details)
        df_details.to_csv(
            os.path.join(OUTPUT_DIR, f"cv_folds_{pop_name}.csv"),
            index=False
        )
        print(f"  CV Pearson={summary['pearson_mean']:.4f}±{summary['pearson_std']:.4f}, "
              f"MSE={summary['mse_mean']:.4e}±{summary['mse_std']:.4e}")

        # 2b) final model on ALL data
        base = BaseFeatureNet([8, 8, 8], interaction_len=7)
        model = SiameseDiffModel(base)
        model = train_diff_model(model, X1, X2, y,
                                 batch_size=128,
                                 epochs=100,
                                 lr=1e-3,
                                 patience=10,
                                 verbose=False)
        # 2c) extract energies E_pop(w) on the common sequence list
        E_pop = infer_energies_for_sequences(model.base, seq_list)
        pop_energies[pop_name] = E_pop

        df_E = pd.DataFrame({"kmer": seq_list,
                             f"E_{pop_name}": [E_pop[s] for s in seq_list]})
        df_E.to_csv(
            os.path.join(OUTPUT_DIR, f"energies_{pop_name}.csv"),
            index=False
        )
        print(f"  Saved energies for {pop_name}.")

    # 3) Merge energies across populations + shared energy
    print("\n=== Building merged energies and shared E_mean ===")
    df_all = pd.DataFrame({"kmer": seq_list})
    for pop_name in pop_defs.keys():
        df_all[f"E_{pop_name}"] = [pop_energies[pop_name][s] for s in seq_list]
    df_all["E_mean"] = df_all[[f"E_{p}" for p in pop_defs.keys()]].mean(axis=1)

    df_all.to_csv(os.path.join(OUTPUT_DIR, "energies_all_pops.csv"), index=False)

    # convenience arrays
    E_afr = df_all["E_afr"].values
    E_asn = df_all["E_asn"].values
    E_eur = df_all["E_eur"].values
    E_mean = df_all["E_mean"].values

    # 4) ΔE_p = E_p - E_mean histograms
    print("\n=== Plot: ΔE_p(w) histograms per population ===")
    plt.figure(figsize=(8, 5))
    bins = 50
    for pop_name, color in pop_colors.items():
        delta = df_all[f"E_{pop_name}"].values - E_mean
        plt.hist(delta, bins=bins, alpha=0.4, color=color,
                 label=f"{pop_name.upper()}", density=False)
    plt.xlabel(r"$\Delta E_p(w) = E_p(w) - E_{\mathrm{mean}}(w)$")
    plt.ylabel("Number of 7-mers")
    plt.title("Out-of-equilibrium energy deviations per population")
    plt.legend()
    savefig("deltaE_hist_per_population")
    plt.close()

    # 5) Std across populations
    print("=== Plot: std across populations of E(w) ===")
    E_stack = np.vstack([E_afr, E_asn, E_eur])  # shape (3, N)
    std_across = E_stack.std(axis=0)
    plt.figure(figsize=(8, 5))
    plt.hist(std_across, bins=50, color=COLOR_ROSE, alpha=0.7)
    plt.xlabel("Std across populations for E(w)")
    plt.ylabel("Number of 7-mers")
    plt.title("Distribution of inter-population variability in E(w)")
    savefig("std_E_across_pops")
    plt.close()

    # 6) Scatter plots between populations
    print("=== Plot: pairwise E_p vs E_q scatter ===")
    pairs = [
        ("afr", "asn"),
        ("afr", "eur"),
        ("asn", "eur")
    ]
    for p, q in pairs:
        x = df_all[f"E_{p}"].values
        y = df_all[f"E_{q}"].values
        pear = safe_pearson(x, y)

        plt.figure(figsize=(6, 5))
        plt.scatter(x, y, alpha=0.25, s=10, color=COLOR_KDE)
        plt.xlabel(f"E_{p.upper()}(w)")
        plt.ylabel(f"E_{q.upper()}(w)")
        plt.title(f"E_{p.upper()} vs E_{q.upper()}\nPearson = {pear:.3f}")
        savefig(f"E_{p}_vs_E_{q}")
        plt.close()

    # 7) Own vs shared energy model performance
    print("=== Own vs shared energy performance ===")
    perf_rows = []
    for pop_name, col_idx in pop_defs.items():
        d_pop, X1, X2, y = pop_datasets[pop_name]
        # map sequences -> E_p, E_mean
        E_p_dict = pop_energies[pop_name]
        # E_mean from df_all
        E_mean_dict = {s: e for s, e in zip(seq_list, E_mean)}

        # iterate over ORIGINAL pairs (s1,s2) with directions as in make_input_list
        # To be consistent, rebuild y_true, pred_own, pred_shared in the same order:
        s1_list = []
        s2_list = []
        y_true_list = []
        seen = set()
        for (s1, s2) in d_pop.keys():
            if (s1, s2) in seen or (s2, s1) not in d_pop:
                continue
            p12 = d_pop[(s1, s2)]
            p21 = d_pop[(s2, s1)]
            # direction s1->s2
            s1_list.append(s1)
            s2_list.append(s2)
            y_true_list.append(math.log(p12 / p21))
            # direction s2->s1
            s1_list.append(s2)
            s2_list.append(s1)
            y_true_list.append(math.log(p21 / p12))
            seen.add((s1, s2))
            seen.add((s2, s1))

        y_true_arr = np.array(y_true_list, dtype=np.float32)
        pred_own = np.array([E_p_dict[a] - E_p_dict[b]
                             for a, b in zip(s1_list, s2_list)], dtype=np.float32)
        pred_shared = np.array([E_mean_dict[a] - E_mean_dict[b]
                                for a, b in zip(s1_list, s2_list)], dtype=np.float32)

        pear_own = safe_pearson(y_true_arr, pred_own)
        pear_shared = safe_pearson(y_true_arr, pred_shared)

        perf_rows.append({
            "population": pop_name,
            "pearson_own": pear_own,
            "pearson_shared": pear_shared
        })
        print(f"  {pop_name.upper()}: own={pear_own:.4f}, shared={pear_shared:.4f}")

    df_perf = pd.DataFrame(perf_rows)
    df_perf.to_csv(os.path.join(OUTPUT_DIR, "metrics_pop_vs_shared.csv"),
                   index=False)

    # bar plot
    plt.figure(figsize=(7, 5))
    x = np.arange(len(df_perf))
    width = 0.35

    plt.bar(x - width / 2, df_perf["pearson_own"],
            width=width, color=COLOR_GREEN, alpha=0.8, label="Own E_p")
    plt.bar(x + width / 2, df_perf["pearson_shared"],
            width=width, color=COLOR_ROSE, alpha=0.8, label="Shared E_mean")

    plt.xticks(x, [p.upper() for p in df_perf["population"]])
    plt.ylabel("Pearson correlation")
    plt.title("Own vs shared energy model performance")
    plt.ylim(0.0, 1.0)
    plt.legend()
    savefig("pearson_own_vs_shared")
    plt.close()

    print("\n=== Population-specific energies – done.")
    print(f"All CSVs and figures are in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()


"""
Unified script for cross-validation on Chargaff models:

- Loads / builds the X1, X2, y datasets from ng-Copy1.3511-tab8.csv
- Saves mutation_pairs.npz if it does not already exist
- Performs 20-fold cross-validation for k = 1..7 with:
    * BASE model (siamese E(a|c) - E(b|c))
    * Chargaff-aware TWO-HEADS model (w / rc(w) symmetry)

Use:
    python chargaff_cv_train.py --mode base
    python chargaff_cv_train.py --mode twoheads
    python chargaff_cv_train.py --mode both
"""

import os
import csv
import math
import random
from typing import Dict, Tuple, List

import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import argparse

# ============================================================
# CONFIG & DEVICE
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

RESULTS_DIR = "results_twoheads"
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed(seed=1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(1337)

# ============================================================
# Utility biologiche / dati
# ============================================================

def rev_com(s, bc={"A": "T", "C": "G", "G": "C", "T": "A"}):
    return "".join([bc[b] for b in s[::-1]])


def one_hot(b):
    bases = "ACGT"
    v = [0.0] * 4
    v[bases.index(b)] = 1.0
    return v


def one_hot_list(seq):
    return [one_hot(b) for b in seq]


def get_data_2(fname: str) -> Dict[Tuple[str, str], float]:
    """
    Carica mutation rates 7-mer → 7-mer.
    Ritorna un dict:
        d[(s1, s2)] = mean_mut_rate
    """
    d = {}
    with open(fname) as f:
        for line in f:
            if line.startswith("Reference-sequences"):
                continue
            ref, mref, afr, asi, eur, rref, ralt = line.strip().split(";")
            m = (float(afr) + float(asi) + float(eur)) / 3.0
            d[(ref, mref)] = m
            d[(rref, ralt)] = m
    return d


def make_input_list(d: Dict[Tuple[str, str], float]):
    """
    Genera X1, X2, y dove:
      y = log(P(a→b)/P(b→a)).
    Con duplicazione simmetrica (s1->s2 e s2->s1).
    """
    seen = set()
    X1, X2, y = [], [], []
    for s1, s2 in d:
        if (s1, s2) not in seen and (s2, s1) in d:
            r12 = d[(s1, s2)]
            r21 = d[(s2, s1)]
            X1.append(one_hot_list(s1))
            X2.append(one_hot_list(s2))
            y.append(np.log(r12 / r21))

            X1.append(one_hot_list(s2))
            X2.append(one_hot_list(s1))
            y.append(np.log(r21 / r12))

            seen.add((s1, s2))
            seen.add((s2, s1))
    return np.array(X1, dtype=np.float32), np.array(X2, dtype=np.float32), np.array(y, dtype=np.float32)


# ============================================================
# Utility Torch / Dataset
# ============================================================

def to_channels_first(x: np.ndarray) -> torch.Tensor:
    # (N, L, C) -> (N, C, L)
    return torch.tensor(x, dtype=torch.float32).permute(0, 2, 1).contiguous()


class PairDataset(Dataset):
    def __init__(self, X1, X2, y):
        self.X1 = to_channels_first(X1)
        self.X2 = to_channels_first(X2)
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    def __len__(self):
        return self.X1.shape[0]

    def __getitem__(self, i):
        return self.X1[i], self.X2[i], self.y[i]


class QuadDataset(Dataset):
    """
    Per il modello two-heads:
      (X1, X1c, X2, X2c, y_main, y_aux)
    """
    def __init__(self, X1, X1c, X2, X2c, y_main):
        self.X1 = to_channels_first(X1)
        self.X1c = to_channels_first(X1c)
        self.X2 = to_channels_first(X2)
        self.X2c = to_channels_first(X2c)
        self.y_main = torch.tensor(y_main, dtype=torch.float32).reshape(-1, 1)
        self.y_aux = torch.zeros_like(self.y_main)  # target 0 per E(w)-E(rc(w))

    def __len__(self):
        return self.X1.shape[0]

    def __getitem__(self, i):
        return (self.X1[i], self.X1c[i],
                self.X2[i], self.X2c[i],
                self.y_main[i], self.y_aux[i])


def revcomp_onehot_batch(X):
    """
    X: array (N, L, 4) con canali [A,C,G,T].
    Ritorna array (N, L, 4) reverse complement.
    """
    X = np.asarray(X, dtype=np.float32)
    X_rev = X[:, ::-1, :]
    idx = np.array([3, 2, 1, 0], dtype=int)
    X_rc = X_rev[:, :, idx]
    return X_rc


# ============================================================
# Modelli neurali — PATCH STABILE
# ============================================================

class BaseFeatureNet(nn.Module):
    """
    Backbone stabile:
    - Conv1d con padding ~'same' per il primo layer
    - BatchNorm1d dopo ogni conv intermedio
    - ReLU sui layer intermedi
    - Uscita LINEARE (nessuna ReLU sull'energia)
    """
    def __init__(self, filters=[8, 8, 8], interaction_len=1):
        super().__init__()
        layers = []
        in_c = 4

        # Primo conv: kernel = interaction_len, padding ~ 'same'
        conv0 = nn.Conv1d(
            in_c,
            filters[0],
            kernel_size=interaction_len,
            padding=interaction_len // 2,
        )
        layers.append(conv0)
        layers.append(nn.BatchNorm1d(filters[0]))
        layers.append(nn.ReLU())
        in_c = filters[0]

        # Conv 1×1 intermedi con BN+ReLU
        for f in filters[1:]:
            conv = nn.Conv1d(in_c, f, kernel_size=1)
            layers.append(conv)
            layers.append(nn.BatchNorm1d(f))
            layers.append(nn.ReLU())
            in_c = f

        # Ultimo layer 1×1 → 1 canale, SENZA BN, SENZA ReLU (uscita lineare)
        last_conv = nn.Conv1d(in_c, 1, kernel_size=1)
        layers.append(last_conv)

        self.net = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

        # Inizializzazione Kaiming
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        z = self.net(x)      # (B, 1, L')
        z = self.gap(z)      # (B, 1, 1)
        z = self.flatten(z)  # (B,)
        return z


class SiameseDiff(nn.Module):
    """Modello BASE: output = E(x1) - E(x2)."""
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x1, x2):
        return self.base(x1) - self.base(x2)


class SiameseTwoHeads(nn.Module):
    """
    Modello edotto di Chargaff:
      out_main = 0.5*(E(w)+E(rc(w))) - 0.5*(E(w')+E(rc(w')))
      out_aux  = E(w) - E(rc(w))  (che vorremmo ≈ 0)
    """
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x1, x1c, x2, x2c):
        e1 = self.base(x1)
        e1c = self.base(x1c)
        e2 = self.base(x2)
        e2c = self.base(x2c)

        main = 0.5 * (e1 + e1c) - 0.5 * (e2 + e2c)
        aux = e1 - e1c
        return main, aux


# ============================================================
# Training & Prediction
# ============================================================

def safe_pearson(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    if x.size < 3 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan
    return pearsonr(x, y)[0]


def train_base(model, X1, X2, y, lr=1e-3, batch=128, epochs=80, patience=12):
    """
    Training stabile per modello BASE.
    """
    ds = PairDataset(X1, X2, y)
    dl = DataLoader(ds, batch_size=batch, shuffle=True)

    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.SmoothL1Loss()

    best = float("inf")
    wait = 0

    for ep in range(epochs):
        model.train()
        ls = 0.0
        n = 0
        for a, b, t in dl:
            a = a.to(DEVICE)
            b = b.to(DEVICE)
            t = t.to(DEVICE)

            opt.zero_grad()
            pred = model(a, b)
            loss = crit(pred, t)
            loss.backward()
            opt.step()

            ls += loss.item() * a.size(0)
            n += a.size(0)

        ls /= max(1, n)

        if ls < best - 1e-6:
            best = ls
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    return model


@torch.no_grad()
def predict_base(model, X1, X2):
    ds = PairDataset(X1, X2, np.zeros(len(X1)))
    dl = DataLoader(ds, batch_size=512, shuffle=False)

    model.eval().to(DEVICE)
    out = []
    for a, b, _ in dl:
        a = a.to(DEVICE)
        b = b.to(DEVICE)
        pred = model(a, b)
        out.append(pred.cpu().numpy())
    return np.concatenate(out).squeeze(-1)


def train_twoheads(model, X1, X1c, X2, X2c, y,
                   lr=1e-3, batch=128, epochs=80, patience=12,
                   aux_weight=1.0):
    """
    Training modello two-heads:
      loss = L_main + aux_weight * L_aux
    """
    ds = QuadDataset(X1, X1c, X2, X2c, y)
    dl = DataLoader(ds, batch_size=batch, shuffle=True)

    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = nn.SmoothL1Loss()

    best = float("inf")
    wait = 0

    for ep in range(epochs):
        model.train()
        ls = 0.0
        n = 0
        for x1, x1c, x2, x2c, y_main, y_aux in dl:
            x1 = x1.to(DEVICE)
            x1c = x1c.to(DEVICE)
            x2 = x2.to(DEVICE)
            x2c = x2c.to(DEVICE)
            y_m = y_main.to(DEVICE)
            y_a = y_aux.to(DEVICE)

            opt.zero_grad()
            pred_main, pred_aux = model(x1, x1c, x2, x2c)
            L_main = crit(pred_main, y_m)
            L_aux = crit(pred_aux, y_a)
            loss = L_main + aux_weight * L_aux
            loss.backward()
            opt.step()

            ls += loss.item() * x1.size(0)
            n += x1.size(0)

        ls /= max(1, n)

        if ls < best - 1e-6:
            best = ls
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    return model


@torch.no_grad()
def predict_twoheads_main(model, X1, X2):
    """
    Usa la testa MAIN del modello two-heads (simmetrizzata).
    """
    X1c = revcomp_onehot_batch(X1)
    X2c = revcomp_onehot_batch(X2)

    ds = QuadDataset(X1, X1c, X2, X2c, np.zeros(len(X1)))
    dl = DataLoader(ds, batch_size=512, shuffle=False)

    model.eval().to(DEVICE)
    out = []
    for x1, x1c, x2, x2c, _, _ in dl:
        x1 = x1.to(DEVICE)
        x1c = x1c.to(DEVICE)
        x2 = x2.to(DEVICE)
        x2c = x2c.to(DEVICE)
        pred_main, _ = model(x1, x1c, x2, x2c)
        out.append(pred_main.cpu().numpy())
    return np.concatenate(out).squeeze(-1)


# ============================================================
# 20-fold CV
# ============================================================

def run_cv_base(X1, X2, y, k):
    kf = KFold(n_splits=20, shuffle=True, random_state=1337)
    results = []

    model_dir = os.path.join(RESULTS_DIR, "models", "base", f"k{k}")
    pred_dir = os.path.join(RESULTS_DIR, "predictions", "base", f"k{k}")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    for fold, (tr, te) in enumerate(kf.split(X1), start=1):
        model = SiameseDiff(BaseFeatureNet([8, 8, 8], interaction_len=k))
        model = train_base(model, X1[tr], X2[tr], y[tr])

        pred = predict_base(model, X1[te], X2[te])
        p = safe_pearson(pred, y[te])
        m = mean_squared_error(y[te], pred)

        mp = os.path.join(model_dir, f"fold{fold}.pt")
        torch.save(model.state_dict(), mp)

        np.save(os.path.join(pred_dir, f"pred_fold{fold}.npy"), pred)
        np.save(os.path.join(pred_dir, f"true_fold{fold}.npy"), y[te])

        results.append({
            "k": k,
            "fold": fold,
            "pearson": p,
            "mse": m,
            "model_path": mp,
        })

        print(f"[BASE] k={k} fold={fold} → Pearson={p:.4f}, MSE={m:.4f}")

    return results


def run_cv_twoheads(X1, X2, y, k):
    kf = KFold(n_splits=20, shuffle=True, random_state=1337)
    results = []

    model_dir = os.path.join(RESULTS_DIR, "models", "twoheads", f"k{k}")
    pred_dir = os.path.join(RESULTS_DIR, "predictions", "twoheads", f"k{k}")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)

    # Precompute reverse complement per tutto il dataset
    X1c_all = revcomp_onehot_batch(X1)
    X2c_all = revcomp_onehot_batch(X2)

    for fold, (tr, te) in enumerate(kf.split(X1), start=1):
        model = SiameseTwoHeads(BaseFeatureNet([8, 8, 8], interaction_len=k))
        model = train_twoheads(
            model,
            X1[tr], X1c_all[tr],
            X2[tr], X2c_all[tr],
            y[tr],
        )

        pred = predict_twoheads_main(model, X1[te], X2[te])
        p = safe_pearson(pred, y[te])
        m = mean_squared_error(y[te], pred)

        mp = os.path.join(model_dir, f"fold{fold}.pt")
        torch.save(model.state_dict(), mp)

        np.save(os.path.join(pred_dir, f"pred_fold{fold}.npy"), pred)
        np.save(os.path.join(pred_dir, f"true_fold{fold}.npy"), y[te])

        results.append({
            "k": k,
            "fold": fold,
            "pearson": p,
            "mse": m,
            "model_path": mp,
        })

        print(f"[TWOHEADS] k={k} fold={fold} → Pearson={p:.4f}, MSE={m:.4f}")

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["base", "twoheads", "both"],
        default="base",
        help="Quali modelli allenare: base, twoheads o both.",
    )
    args = parser.parse_args()

    # 1) Carica / costruisce X1, X2, y
    if os.path.exists("mutation_pairs.npz"):
        print("Loading mutation_pairs.npz...")
        data = np.load("mutation_pairs.npz")
        X1, X2, y = data["X1"], data["X2"], data["y"]
    else:
        print("mutation_pairs.npz non trovato, carico ng-Copy1.3511-tab8.csv...")
        d = get_data_2("ng-Copy1.3511-tab8.csv")
        X1, X2, y = make_input_list(d)
        np.savez("mutation_pairs.npz", X1=X1, X2=X2, y=y)
        print("Saved mutation_pairs.npz")

    print("Dati:", X1.shape, X2.shape, y.shape)

    # 2) MODE: BASE
    if args.mode in ("base", "both"):
        all_base = []
        for k in range(1, 8):
            print(f"\n===== CV BASE MODEL — k={k} =====")
            res = run_cv_base(X1, X2, y, k)
            all_base.extend(res)

        # folds_base.csv
        with open(os.path.join(RESULTS_DIR, "folds_base.csv"), "w", newline="") as f:
            c = csv.writer(f)
            c.writerow(["k", "fold", "pearson", "mse", "model_path"])
            for r in all_base:
                c.writerow([r["k"], r["fold"], r["pearson"], r["mse"], r["model_path"]])

        # summary_base.csv
        with open(os.path.join(RESULTS_DIR, "summary_base.csv"), "w", newline="") as f:
            c = csv.writer(f)
            c.writerow(["k", "pearson_mean", "pearson_std", "mse_mean", "mse_std"])
            for k in range(1, 8):
                vals = [r for r in all_base if r["k"] == k]
                p = [r["pearson"] for r in vals if not np.isnan(r["pearson"])]
                m = [r["mse"] for r in vals]
                c.writerow([
                    k,
                    float(np.nanmean(p)) if p else float("nan"),
                    float(np.nanstd(p)) if p else float("nan"),
                    float(np.mean(m)) if m else float("nan"),
                    float(np.std(m)) if m else float("nan"),
                ])

        print("\nFINISHED TRAINING — BASE MODELS.")

    # 3) MODE: TWOHEADS
    if args.mode in ("twoheads", "both"):
        all_two = []
        for k in range(1, 8):
            print(f"\n===== CV TWO-HEADS MODEL — k={k} =====")
            res = run_cv_twoheads(X1, X2, y, k)
            all_two.extend(res)

        # folds_twoheads.csv
        with open(os.path.join(RESULTS_DIR, "folds_twoheads.csv"), "w", newline="") as f:
            c = csv.writer(f)
            c.writerow(["k", "fold", "pearson", "mse", "model_path"])
            for r in all_two:
                c.writerow([r["k"], r["fold"], r["pearson"], r["mse"], r["model_path"]])

        # summary_twoheads.csv
        with open(os.path.join(RESULTS_DIR, "summary_twoheads.csv"), "w", newline="") as f:
            c = csv.writer(f)
            c.writerow(["k", "pearson_mean", "pearson_std", "mse_mean", "mse_std"])
            for k in range(1, 8):
                vals = [r for r in all_two if r["k"] == k]
                p = [r["pearson"] for r in vals if not np.isnan(r["pearson"])]
                m = [r["mse"] for r in vals]
                c.writerow([
                    k,
                    float(np.nanmean(p)) if p else float("nan"),
                    float(np.nanstd(p)) if p else float("nan"),
                    float(np.mean(m)) if m else float("nan"),
                    float(np.std(m)) if m else float("nan"),
                ])

        print("\nFINISHED TRAINING — TWO-HEADS MODELS.")

    print("\nAll done. Results in:", RESULTS_DIR)


if __name__ == "__main__":
    main()


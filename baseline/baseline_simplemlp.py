#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Baseline SimpleMLP – 20 random train/test splits

- Carica le mutazioni da ng-Copy1.3511-tab8.csv
- Costruisce (X1, X2, y) con make_input_list
- Esegue 20 run:
    * train_test_split (75% train, 25% test, random_state diverso)
    * allena SimpleMLP su train
    * valuta Pearson e MSE su test
    * salva le predizioni di test (opzionale, ma utile per scatter)
- Salva:
    baseline_simplemlp_20runs_metrics.csv
    baseline_simplemlp_run{r}_test_predictions.csv
"""

import math, random
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn

# ============================================================
# 0. Utility di base (copiate dal tuo script)
# ============================================================

def get_data_2(fname, which="mean"):
    """
    Legge il file ng-Copy1.3511-tab8.csv e costruisce il dizionario:
        d[(s1, s2)] = prob
    dove prob è:
      - media delle 3 popolazioni se which="mean"
      - oppure la colonna specifica (2=afr, 3=asn, 4=eur)
    """
    d = {}
    for line in open(fname):
        if line.find("Reference-sequences") < 0:
            v = line.strip().split(";")
            s1, ms1, african, asian, eu, s2, ms2 = v
            if which == "mean":
                m = (float(african) + float(asian) + float(eu)) / 3.0
            else:
                m = float(v[which])
            d[s1, ms1] = m
            d[s2, ms2] = m
    return d


def one_hot(b: str):
    bases = "ACGT"
    x = [0.0] * 4
    x[bases.index(b)] = 1.0
    return x


def one_hot_list(s: str):
    x = []
    for b in s:
        x.append(one_hot(b))
    return x


def make_input_list(d: Dict[Tuple[str, str], float]):
    """
    Costruisce:
        X1: (N, L, 4)
        X2: (N, L, 4)
        y:  (N,)
    con y = log( P(s1->s2) / P(s2->s1) ), simmetrico
    """
    XL, XR = [], []
    y = []
    s = set([])
    for s1, s2 in d:
        if (s1, s2) not in s and (s2, s1) in d:
            XL.append(one_hot_list(s1))
            XR.append(one_hot_list(s2))
            y.append(np.log(d[s1, s2] / d[s2, s1]))
            XL.append(one_hot_list(s2))
            XR.append(one_hot_list(s1))
            y.append(np.log(d[s2, s1] / d[s1, s2]))
        s.add((s1, s2))
        s.add((s2, s1))
    return np.array(XL), np.array(XR), np.array(y)


# ============================================================
# 1. Setup PyTorch + SimpleMLP
# ============================================================

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", _device)

def set_seed(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(1337)


def _concat_flatten(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """
    Appiattisce X1 e X2 e li concatena:
      X1: (N, L, 4) -> (N, L*4)
      X2: idem
    Output: (N, 2*L*4)
    """
    X1f = X1.reshape(len(X1), -1).astype("float32")
    X2f = X2.reshape(len(X2), -1).astype("float32")
    return np.concatenate([X1f, X2f], axis=1)


class SimpleMLP(nn.Module):
    def __init__(self, in_features: int, layers=(8, 16, 32)):
        super().__init__()
        sizes = (in_features,) + tuple(layers) + (1,)
        mods = []
        for a, b in zip(sizes, sizes[1:]):
            mods.append(nn.Linear(a, b))
            if b != 1:
                mods.append(nn.ReLU())
        self.net = nn.Sequential(*mods)

    def forward(self, x):  # x: (N, F)
        return self.net(x)


def fit_simple(model: SimpleMLP,
               X1: np.ndarray, X2: np.ndarray, y: np.ndarray,
               epochs: int = 100, batch_size: int = 64,
               lr: float = 1e-3, patience: int = 5, verbose: int = 0):
    """
    Allena SimpleMLP su (X1,X2)->y con SmoothL1Loss.
    Early stopping grezza basata sulla loss di training.
    """
    X = torch.from_numpy(_concat_flatten(X1, X2))
    Y = torch.as_tensor(y, dtype=torch.float32).unsqueeze(1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.SmoothL1Loss()
    device = next(model.parameters()).device

    best = float("inf")
    wait = 0

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        loss_sum = 0.0

        for i in range(0, len(X), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X[idx].to(device), Y[idx].to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)

        epoch_loss = loss_sum / len(X)
        if verbose:
            print(f"[SimpleMLP] Epoch {ep+1}/{epochs} - loss = {epoch_loss:.6f}")

        # early stopping molto semplice
        if epoch_loss < best - 1e-7:
            best = epoch_loss
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"[SimpleMLP] Early stopping at epoch {ep+1}")
                break


@torch.no_grad()
def predict_simple(model: SimpleMLP, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    X = torch.from_numpy(_concat_flatten(X1, X2))
    out = model(X.to(next(model.parameters()).device)).cpu().squeeze().numpy()
    return out


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x); y = np.asarray(y)
    if x.size < 2 or y.size < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    return pearsonr(x, y)[0]


# ============================================================
# 2. LOOP 20 RUN BASELINE
# ============================================================

def main():
    # 1) Carica dati mutazioni
    csv_path = "ng-Copy1.3511-tab8.csv"   # modifica se è in un'altra cartella
    d = get_data_2(fname=csv_path, which="mean")

    X1, X2, y = make_input_list(d)
    print("Pair arrays:", X1.shape, X2.shape, y.shape)

    # 2) Dimensione input per SimpleMLP
    in_features = X1.reshape(len(X1), -1).shape[1] + X2.reshape(len(X2), -1).shape[1]
    print("SimpleMLP in_features:", in_features)

    metrics = []

    # 3) 20 run con diversi split
    N_RUNS = 20

    for run in range(1, N_RUNS + 1):
        print(f"\n=== SimpleMLP baseline – RUN {run}/{N_RUNS} ===")

        # Random seed diverso per ogni run
        rs = 123 + run

        XL1, XT1, XL2, XT2, y_train, y_test = train_test_split(
            X1, X2, y,
            test_size=0.25,
            random_state=rs,
            shuffle=True,
        )

        # Crea modello nuovo per ogni run
        model = SimpleMLP(in_features, layers=(8, 16, 32)).to(_device)

        # Allena
        fit_simple(
            model,
            XL1, XL2, y_train,
            epochs=100,
            batch_size=64,
            lr=1e-3,
            patience=5,
            verbose=0
        )

        # Predici su test
        y_pred = predict_simple(model, XT1, XT2)

        pear = safe_pearson(y_pred, y_test)
        mse = mean_squared_error(y_test, y_pred)

        print(f"[RUN {run}] Pearson = {pear:.4f}, MSE = {mse:.6f}")

        # Salva predizioni di test (opzionale ma utile)
        pred_fname = f"baseline_simplemlp_run{run}_test_predictions.csv"
        df_pred = pd.DataFrame({
            "y_true": y_test.astype(float),
            "y_pred": y_pred.astype(float)
        })
        df_pred.to_csv(pred_fname, index=False)
        print(f"[RUN {run}] Saved predictions to {pred_fname}")

        metrics.append({
            "run": run,
            "pearson": float(pear),
            "mse": float(mse),
            "random_state": rs
        })

    # 4) Salva le metriche e fai un piccolo riassunto
    df_metrics = pd.DataFrame(metrics)
    df_metrics.to_csv("baseline_simplemlp_20runs_metrics.csv", index=False)
    print("\n=== Summary over 20 runs ===")
    print(df_metrics.describe())

    pear_mean = df_metrics["pearson"].mean()
    pear_std  = df_metrics["pearson"].std(ddof=1)
    mse_mean  = df_metrics["mse"].mean()
    mse_std   = df_metrics["mse"].std(ddof=1)

    print(f"\nPearson  mean ± std = {pear_mean:.4f} ± {pear_std:.4f}")
    print(f"MSE      mean ± std = {mse_mean:.6f} ± {mse_std:.6f}")
    print("\nBaseline SimpleMLP 20-run evaluation completed.")


if __name__ == "__main__":
    main()


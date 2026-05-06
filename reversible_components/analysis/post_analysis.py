"""
Objective:
    - evaluate how well the energy landscape satisfies Chargaff symmetry
      (P(w) vs P(rc(w)))
    - evaluate how well the model-derived P_k(w) distributions match
      k-mer frequencies in the human genome.

What this script does:
    1) loads/builds X1, X2, y from mutation_pairs.npz / ng-Copy1.3511-tab8.csv
    2) trains:
         - BASE model (SiameseDiff)
         - Chargaff-aware TWO-HEADS model
    3) for each model and for k = 1..7:
         - computes P_k(w) ∝ exp(-E_k(w))
         - measures:
              * Chargaff_corr_k  (P(w) vs P(rc(w)))
              * corr_genome_k    (P(w) vs genome k-mer frequencies)
         - saves detailed results to CSV files
    4) generates summary figures in the "results_kmer_twoheads" directory
"""

import os
import math
import random
from typing import Dict, Tuple, List

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

OUT_DIR = "results_kmer_twoheads"
os.makedirs(OUT_DIR, exist_ok=True)


def set_seed(seed=1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(1337)

# ---------------------------------------------------------------------
# Utility biologiche / dati
# ---------------------------------------------------------------------

def rev_com(s, bc={"A": "T", "C": "G", "G": "C", "T": "A"}):
    return "".join([bc[b] for b in s[::-1]])


def one_hot(b):
    bases = "ACGT"
    v = [0.0] * 4
    v[bases.index(b)] = 1.0
    return v


def one_hot_list(seq: str):
    return [one_hot(b) for b in seq]


def get_data_2(fname: str) -> Dict[Tuple[str, str], float]:
    """
    Carica mutation rates 7-mer -> 7-mer dal file ng-Copy1.3511-tab8.csv.
    Restituisce:
        d[(ref, alt)] = mean_mut_rate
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
    Crea X1, X2, y con:
        y = log(P(a->b)/P(b->a))
    duplicando le coppie in entrambe le direzioni.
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


# ---------------------------------------------------------------------
# Torch utilities / dataset
# ---------------------------------------------------------------------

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


def revcomp_onehot_batch(X):
    """
    X: (N, L, 4) in ordine [A,C,G,T]
    Ritorna (N, L, 4) reverse complement.
    """
    X = np.asarray(X, dtype=np.float32)
    X_rev = X[:, ::-1, :]
    idx = np.array([3, 2, 1, 0], dtype=int)
    return X_rev[:, :, idx]


class QuadDataset(Dataset):
    """
    Per modello two-heads:
        (X1, X1c, X2, X2c, y_main, y_aux)
    y_aux = 0 (target per E(w)-E(rc(w))).
    """
    def __init__(self, X1, X1c, X2, X2c, y_main):
        self.X1 = to_channels_first(X1)
        self.X1c = to_channels_first(X1c)
        self.X2 = to_channels_first(X2)
        self.X2c = to_channels_first(X2c)
        self.y_main = torch.tensor(y_main, dtype=torch.float32).reshape(-1, 1)
        self.y_aux = torch.zeros_like(self.y_main)

    def __len__(self):
        return self.X1.shape[0]

    def __getitem__(self, i):
        return (self.X1[i], self.X1c[i],
                self.X2[i], self.X2c[i],
                self.y_main[i], self.y_aux[i])


# ---------------------------------------------------------------------
# Modelli neurali (PATCH STABILE)
# ---------------------------------------------------------------------

class BaseFeatureNet(nn.Module):
    """
    Backbone:
      - primo Conv1d: kernel = interaction_len, padding 'same'
      - conv 1x1 intermedie con BN+ReLU
      - ultimo Conv1d 1x1 -> 1 canale, uscita lineare
      - GAP + flatten
    """
    def __init__(self, filters=[8, 8, 8], interaction_len=1):
        super().__init__()
        layers = []
        in_c = 4

        conv0 = nn.Conv1d(in_c, filters[0],
                          kernel_size=interaction_len,
                          padding=interaction_len // 2)
        layers.append(conv0)
        layers.append(nn.BatchNorm1d(filters[0]))
        layers.append(nn.ReLU())
        in_c = filters[0]

        for f in filters[1:]:
            conv = nn.Conv1d(in_c, f, kernel_size=1)
            layers.append(conv)
            layers.append(nn.BatchNorm1d(f))
            layers.append(nn.ReLU())
            in_c = f

        last_conv = nn.Conv1d(in_c, 1, kernel_size=1)
        layers.append(last_conv)

        self.net = nn.Sequential(*layers)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        z = self.net(x)      # (B,1,L)
        z = self.gap(z)      # (B,1,1)
        z = self.flatten(z)  # (B,)
        return z


class SiameseDiff(nn.Module):
    """Modello base: output = E(x1) - E(x2)."""
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x1, x2):
        return self.base(x1) - self.base(x2)


class SiameseTwoHeads(nn.Module):
    """
    Modello edotto di Chargaff:
        main = 0.5*(E(w)+E(rc(w))) - 0.5*(E(w')+E(rc(w')))
        aux  = E(w) - E(rc(w))   (che vogliamo ≈ 0)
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


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def train_base(model, X1, X2, y,
               lr=1e-3, batch=128, epochs=100, patience=10):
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

        print(f"[BASE] Epoch {ep+1}/{epochs} - loss={ls:.4f}")

    return model


def train_twoheads(model, X1, X2, y,
                   lr=1e-3, batch=128, epochs=100, patience=10,
                   aux_weight=1.0):
    X1c = revcomp_onehot_batch(X1)
    X2c = revcomp_onehot_batch(X2)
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
            p_main, p_aux = model(x1, x1c, x2, x2c)
            L_main = crit(p_main, y_m)
            L_aux = crit(p_aux, y_a)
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

        print(f"[TWO-HEADS] Epoch {ep+1}/{epochs} - loss={ls:.4f}")

    return model


# ---------------------------------------------------------------------
# Energia → P_k(w) (come eval_Pk_general)
# ---------------------------------------------------------------------

@torch.no_grad()
def base_predict(base_net: BaseFeatureNet, X_np: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    X = to_channels_first(np.asarray(X_np, dtype=np.float32))
    ds = torch.utils.data.TensorDataset(X)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    base_net.eval().to(DEVICE)
    outs = []
    for (xb,) in dl:
        y = base_net(xb.to(DEVICE))
        outs.append(y.cpu().numpy())
    return np.concatenate(outs, axis=0).squeeze(-1)


def eval_Pk_general(base_net: BaseFeatureNet,
                    d: Dict[Tuple[str, str], float],
                    k_mer: int,
                    center_index: int = 3,
                    batch_size: int = 1024):
    """
    Raggruppa le 7-mer in bucket per k-mer w di lunghezza k_mer che
    contiene la base centrale, e calcola:

        E_m(w) = -log sum_s exp(-E(s))  (free energy marginalizzata)
        P_k(w) ∝ exp(-E_m(w))

    Restituisce:
        Pk: dict w -> P_k(w)
        Em: dict w -> E_m(w)
    """
    buckets = {}
    seen = set()
    any_key = next(iter(d))
    L = len(any_key[0])

    for (s1, s2) in d:
        for s in (s1, s2):
            if s in seen:
                continue
            seen.add(s)
            start_min = max(0, center_index - (k_mer - 1))
            start_max = min(center_index, L - k_mer)
            for j in range(start_min, start_max + 1):
                w = s[j:j + k_mer]
                if len(w) != k_mer:
                    continue
                buckets.setdefault(w, []).append(one_hot_list(s))

    Em = {}
    Z = 0.0
    for w, seqs in buckets.items():
        X_w = np.asarray(seqs, dtype=np.float32)
        E_vals = base_predict(base_net, X_w, batch_size=batch_size)
        Emin = E_vals.min()
        Em_w = Emin - np.log(np.sum(np.exp(Emin - E_vals)))
        Em[w] = Em_w
        Z += math.exp(-Em_w)

    Pk = {w: math.exp(-Em[w]) / Z for w in Em}
    return Pk, Em


# ---------------------------------------------------------------------
# Chargaff & frequenze genomiche
# ---------------------------------------------------------------------

def evaluate_chargaff(P: Dict[str, float]) -> float:
    v, vrc = [], []
    for k in P:
        rc = rev_com(k)
        if rc not in P:
            continue
        v.append(P[k])
        vrc.append(P[rc])
    if len(v) < 2:
        return float("nan")
    return pearsonr(v, vrc)[0]


def load_kmer_frequencies(fname: str) -> Dict[str, Tuple[float, float]]:
    """
    Legge Human_DNA.kmX.txt nel formato:
        kmer  freq [std]
    separati da spazio o tab.
    """
    freqs = {}
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            kmer = parts[0]
            try:
                freq = float(parts[1])
            except ValueError:
                continue
            if len(parts) > 2:
                try:
                    std = float(parts[2])
                except ValueError:
                    std = 0.0
            else:
                std = 0.0
            freqs[kmer] = (freq, std)
    return freqs


def compare_Pk_with_genome(Pk: Dict[str, float],
                           genome_freqs: Dict[str, Tuple[float, float]]) -> float:
    xs, ys = [], []
    for w, p in Pk.items():
        if w in genome_freqs:
            xs.append(p)
            ys.append(genome_freqs[w][0])
    if len(xs) < 2:
        return float("nan")
    return pearsonr(xs, ys)[0]


def save_kmer_stats(k_mer: int,
                    Pk: Dict[str, float],
                    Em: Dict[str, float],
                    genome_freqs: Dict[str, Tuple[float, float]] | None,
                    model_name: str):
    """
    Salva un CSV per ogni modello/k con:
        kmer, Pk, Em, genome_freq, genome_std
    """
    out_path = os.path.join(OUT_DIR, f"{model_name}_kmer{k_mer}_stats.csv")
    with open(out_path, "w") as f:
        f.write("kmer,Pk,Em,genome_freq,genome_std\n")
        for w in sorted(Pk.keys()):
            Em_w = Em.get(w, float("nan"))
            if genome_freqs is not None and w in genome_freqs:
                gf, gs = genome_freqs[w]
            else:
                gf, gs = float("nan"), float("nan")
            f.write(f"{w},{Pk[w]},{Em_w},{gf},{gs}\n")
    print("Saved", out_path)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    # 1) Carica / costruisce X1,X2,y
    if os.path.exists("mutation_pairs.npz"):
        data = np.load("mutation_pairs.npz")
        X1, X2, y = data["X1"], data["X2"], data["y"]
        print("Loaded mutation_pairs.npz:", X1.shape, X2.shape, y.shape)
    else:
        print("mutation_pairs.npz non trovato, leggo ng-Copy1.3511-tab8.csv...")
        d = get_data_2("ng-Copy1.3511-tab8.csv")
        X1, X2, y = make_input_list(d)
        np.savez("mutation_pairs.npz", X1=X1, X2=X2, y=y)
        print("Saved mutation_pairs.npz")

    # anche d serve per eval_Pk_general
    d = get_data_2("ng-Copy1.3511-tab8.csv")

    # 2) allena modello BASE e TWO-HEADS con k nel plateau (es. 4)
    chosen_k = 4
    print(f"\n=== Training modello BASE con interaction_len={chosen_k} ===")
    base_model = SiameseDiff(BaseFeatureNet([8, 8, 8], interaction_len=chosen_k))
    base_model = train_base(base_model, X1, X2, y)

    print(f"\n=== Training modello TWO-HEADS con interaction_len={chosen_k} ===")
    two_model = SiameseTwoHeads(BaseFeatureNet([8, 8, 8], interaction_len=chosen_k))
    two_model = train_twoheads(two_model, X1, X2, y)

    base_net_base: BaseFeatureNet = base_model.base
    base_net_two: BaseFeatureNet = two_model.base

    # 3) per k_mer = 1..7: Pk(w), Chargaff, corr_genoma per entrambi i modelli
    k_list = [1, 2, 3, 4, 5, 6, 7]
    summary_rows = []

    for k_mer in k_list:
        print(f"\n=== k-mer = {k_mer} ===")

        # ----- MODELLO BASE -----
        Pk_base, Em_base = eval_Pk_general(base_net_base, d, k_mer=k_mer, center_index=3)
        chargaff_base = evaluate_chargaff(Pk_base)

        freq_file = f"Human_DNA.km{k_mer}.txt"
        if os.path.exists(freq_file):
            freqs = load_kmer_frequencies(freq_file)
            corr_genome_base = compare_Pk_with_genome(Pk_base, freqs)
        else:
            freqs = None
            corr_genome_base = float("nan")

        save_kmer_stats(k_mer, Pk_base, Em_base, freqs, model_name=f"base")

        # ----- MODELLO TWO-HEADS -----
        Pk_two, Em_two = eval_Pk_general(base_net_two, d, k_mer=k_mer, center_index=3)
        chargaff_two = evaluate_chargaff(Pk_two)

        if freqs is not None:
            corr_genome_two = compare_Pk_with_genome(Pk_two, freqs)
        else:
            corr_genome_two = float("nan")

        save_kmer_stats(k_mer, Pk_two, Em_two, freqs, model_name=f"twoheads")

        summary_rows.append({
            "k_mer": k_mer,
            "chargaff_base": chargaff_base,
            "chargaff_twoheads": chargaff_two,
            "corr_genome_base": corr_genome_base,
            "corr_genome_twoheads": corr_genome_two,
        })

        print(f"  BASE:     Chargaff={chargaff_base:.4f}, corr_genome={corr_genome_base:.4f}")
        print(f"  TWOHEADS: Chargaff={chargaff_two:.4f}, corr_genome={corr_genome_two:.4f}")

    # 4) salviamo riassunto e facciamo figure
    import csv
    summary_path = os.path.join(OUT_DIR, "summary_kmer_chargaff_twoheads.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k_mer", "chargaff_base", "chargaff_twoheads",
                    "corr_genome_base", "corr_genome_twoheads"])
        for r in summary_rows:
            w.writerow([r["k_mer"], r["chargaff_base"], r["chargaff_twoheads"],
                        r["corr_genome_base"], r["corr_genome_twoheads"]])
    print("Saved", summary_path)

    # Figure Chargaff
    ks = [r["k_mer"] for r in summary_rows]
    cb = [r["chargaff_base"] for r in summary_rows]
    ct = [r["chargaff_twoheads"] for r in summary_rows]

    plt.figure(figsize=(8, 5))
    plt.plot(ks, cb, "-o", label="Siamese Network", color = "#8FA98F")
    plt.plot(ks, ct, "-o", label="Two-Heads Network", color = "#B98F8F")
    plt.xlabel("k_mer")
    plt.ylabel("Pearson(P(w), P(rc(w)))")
    plt.title("Chargaff Symmetry (P_k) — Siamese vs Two-Heads")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "kmer_chargaff_base_vs_twoheads.png"), dpi=150)
    plt.close()

    # Figure correlazione con frequenze genomiche
    gb = [r["corr_genome_base"] for r in summary_rows]
    gt = [r["corr_genome_twoheads"] for r in summary_rows]

    plt.figure(figsize=(8, 5))
    plt.plot(ks, gb, "-o", label="Siamese Network" , color = "#8FA98F")
    plt.plot(ks, gt, "-o", label="Two-Heads Network" ,color = "#B98F8F")
    plt.xlabel("k_mer")
    plt.ylabel("Pearson(P_k(w), freq_genoma(w))")
    plt.title("Genomic Frequencies Correlation — Siamese vs Two-Heads")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "kmer_genomecorr_base_vs_twoheads.png"), dpi=150)
    plt.close()

    print("\n=== Fine analisi 4.1 + 4.2 ===")
    print("Risultati in:", OUT_DIR)


if __name__ == "__main__":
    main()


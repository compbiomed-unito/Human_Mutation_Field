#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Full analysis script for the Chargaff project.

Reads the CSV files produced by the training scripts and generates:

1. CV plateau figures (Pearson, MSE vs interaction length k)
2. Per–fold distribution (boxplot of Pearson vs k)
3. Scatter plots y_true vs y_pred for the best Siamese models k=1..7
   (with KDE overlays)
4. k-mer summary: Chargaff symmetry and correlation with genomic frequencies
   vs k
5. Detailed k-mer plots:
   - Scatter P(w) vs P(rc(w)) (Chargaff) with KDE
   - Scatter P(w) vs genomic frequency with KDE
6. Dinucleotide comparison figure (k=2): P₂(model) vs genomic frequencies.

All figures are saved into ./figures/ as PNG and PDF.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.stats import pearsonr
import seaborn as sns

# ---------------------------------------------------------------------
# Global config & colors
# ---------------------------------------------------------------------

DATA_DIR = "."          # directory containing CSV files
FIG_DIR = "figures"     # output directory for figures
os.makedirs(FIG_DIR, exist_ok=True)

# Aesthetics for the paper
plt.rcParams["figure.figsize"] = (6, 4)
plt.rcParams["axes.grid"] = True
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.linewidth"] = 1.1
plt.rcParams["font.size"] = 12
sns.set_style("whitegrid")

# Colors
COLOR_GREEN = "#8FA98F"   # main model color
COLOR_ROSE  = "#B98F8F"   # baseline / reference
COLOR_KDE   = "#4B5C4B"   # KDE contour color (as requested)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def savefig(name: str):
    """Save current figure as PNG and PDF in FIG_DIR."""
    png = os.path.join(FIG_DIR, f"{name}.png")
    pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    plt.savefig(png, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    print(f"[FIG] Saved: {png}")
    print(f"[FIG] Saved: {pdf}")


def load_csv(fname: str) -> pd.DataFrame:
    """Load a CSV from DATA_DIR; return None if missing."""
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print(f"[WARN] File not found: {path}")
        return None
    print(f"[LOAD] {path}")
    return pd.read_csv(path)


def add_kde(ax, x, y, log=False):
    """
    Add a 2D KDE on top of a scatter.

    Parameters
    ----------
    ax : matplotlib Axes
    x, y : array-like
    log : bool
        If True, KDE is computed in log10 space (x>0, y>0 required).
    """
    x = np.asarray(x)
    y = np.asarray(y)

    if log:
        mask = (x > 0) & (y > 0)
        x = np.log10(x[mask])
        y = np.log10(y[mask])

    if x.size < 5:
        return

    try:
        sns.kdeplot(
            x=x,
            y=y,
            levels=6,
            color=COLOR_KDE,
            linewidths=1.0,
            alpha=0.7,
            ax=ax
        )
    except Exception as e:
        print(f"[WARN] KDE skipped: {e}")


# ---------------------------------------------------------------------
# 1. CV plateau & per-fold distribution
# ---------------------------------------------------------------------

def plot_cv_plateau():
    df = load_csv("cv_summary_results.csv")
    if df is None:
        return

    # Pearson plateau
    plt.figure()
    plt.errorbar(
        df["k"], df["pearson_mean"],
        yerr=df["pearson_std"],
        marker="o",
        color=COLOR_GREEN,
        ecolor=COLOR_GREEN,
        capsize=4,
        linestyle="-",
        linewidth=1.5
    )
    plt.xlabel("Interaction length k")
    plt.ylabel("Pearson (mean ± std)")
    plt.title("Cross-validation plateau – Pearson vs k")
    savefig("plateau_pearson")
    plt.close()

    # MSE plateau
    plt.figure()
    plt.errorbar(
        df["k"], df["mse_mean"],
        yerr=df["mse_std"],
        marker="o",
        color=COLOR_GREEN,
        ecolor=COLOR_GREEN,
        capsize=4,
        linestyle="-",
        linewidth=1.5
    )
    plt.xlabel("Interaction length k")
    plt.ylabel("MSE (mean ± std)")
    plt.title("Cross-validation plateau – MSE vs k")
    savefig("plateau_mse")
    plt.close()


def plot_cv_fold_distribution():
    df = load_csv("cv_per_fold_results.csv")
    if df is None:
        return

    k_values = sorted(df["k"].dropna().unique())
    data_box = [df.loc[df["k"] == k, "pearson"].dropna().values
                for k in k_values]

    plt.figure()
    bp = plt.boxplot(
        data_box, positions=k_values,
        patch_artist=True,
        widths=0.6
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(COLOR_GREEN)
        patch.set_alpha(0.6)
        patch.set_edgecolor("black")
        patch.set_linewidth(1.0)

    plt.xticks(k_values)
    plt.xlabel("Interaction length k")
    plt.ylabel("Pearson correlation")
    plt.title("Cross-validation – Pearson distribution per k")
    savefig("boxplot_cv_pearson")
    plt.close()


# ---------------------------------------------------------------------
# 2. Scatter y_true vs y_pred for Siamese models
# ---------------------------------------------------------------------

def scatter_pred(true: np.ndarray, pred: np.ndarray, name: str, title: str):
    pear = pearsonr(true, pred)[0]
    mse = np.mean((true - pred) ** 2)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(
        true, pred,
        alpha=0.3,
        s=15,
        color=COLOR_GREEN,
        edgecolor="black",
        linewidth=0.3
    )

    # KDE in real space
    add_kde(ax, true, pred, log=False)

    ax.set_xlabel("True Δlog mutation rate")
    ax.set_ylabel("Predicted Δlog mutation rate")
    ax.set_title(f"{title}\nPearson = {pear:.3f}, MSE = {mse:.3f}")
    savefig(name)
    plt.close()


def plot_siamese_scatters():
    for k in [1, 2, 3, 4, 5, 6, 7]:
        fname = f"siamese_k{k}_test_predictions.csv"
        df = load_csv(fname)
        if df is None:
            continue
        print(f"[SCATTER] k={k}")
        y_true = df["y_true"].values
        y_pred = df["y_pred"].values
        scatter_pred(
            y_true, y_pred,
            name=f"scatter_siamese_k{k}",
            title=f"Siamese model (k = {k})"
        )


# ---------------------------------------------------------------------
# 3. k-mer summary: Chargaff + genomic correlation
# ---------------------------------------------------------------------

def plot_kmer_summary():
    df = load_csv("summary_kmer_correlations.csv")
    if df is None:
        return

    # Chargaff correlation vs k
    plt.figure()
    plt.plot(
        df["k_mer"], df["chargaff_corr"],
        marker="o",
        color=COLOR_GREEN,
        linewidth=1.5
    )
    plt.xlabel("k-mer length k")
    plt.ylabel("Pearson(P(w), P(rc(w)))")
    plt.title("Chargaff symmetry of P_k(w) vs k")
    savefig("kmer_chargaff_vs_k")
    plt.close()

    # Correlation with genomic frequencies
    if "corr_genome" in df.columns:
        plt.figure()
        plt.plot(
            df["k_mer"][0:4], df["corr_genome"][0:4],
            marker="o",
            color=COLOR_GREEN,
            linewidth=1.5
        )
        plt.xlabel("k-mer length k")
        plt.ylabel("Pearson(P(w), genomic frequency)")
        plt.title("Correlation between P_k(w) and genomic frequencies")
        plt.xticks(np.arange(1, 5))
        savefig("kmer_corr_genome_vs_k")
        plt.close()


# ---------------------------------------------------------------------
# 4. Detailed k-mer plots (Chargaff & model vs genome)
# ---------------------------------------------------------------------

def rev_complement(w: str) -> str:
    table = {"A": "T", "T": "A", "C": "G", "G": "C"}
    return "".join(table[b] for b in w[::-1])


def plot_kmer_detailed(k_mer: int):
    """
    For a given k_mer:
      - Chargaff: scatter P(w) vs P(rc(w)) with KDE (log-log)
      - Model vs genome: P(w) vs genomic frequency with KDE (log-log)
    """
    fname_gen = f"kmer{k_mer}_energies_vs_genome.csv"
    fname_nogen = f"kmer{k_mer}_energies.csv"

    if os.path.exists(os.path.join(DATA_DIR, fname_gen)):
        df = load_csv(fname_gen)
        has_genome = True
    elif os.path.exists(os.path.join(DATA_DIR, fname_nogen)):
        df = load_csv(fname_nogen)
        has_genome = False
    else:
        print(f"[WARN] No k-mer file found for k={k_mer}.")
        return

    # ---- Chargaff: P(w) vs P(rc(w)) ---------------------------------
    Pk = dict(zip(df["kmer"], df["Pk"]))
    xs, ys = [], []
    seen = set()
    for w, p in Pk.items():
        rc = rev_complement(w)
        # avoid counting both (w,rc) and (rc,w)
        key_pair = tuple(sorted([w, rc]))
        if rc in Pk and key_pair not in seen:
            xs.append(p)
            ys.append(Pk[rc])
            seen.add(key_pair)

    xs = np.array(xs)
    ys = np.array(ys)
    mask = (xs > 0) & (ys > 0)
    xs = xs[mask]
    ys = ys[mask]

    pear = pearsonr(xs, ys)[0] if xs.size > 1 else np.nan

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(
        xs, ys,
        alpha=0.35,
        s=20,
        color=COLOR_GREEN,
        edgecolor="black",
        linewidth=0.3
    )

    # KDE in real space
    add_kde(ax, xs, ys, log=False)
    # KDE in log space
    add_kde(ax, xs, ys, log=True)

    ax.set_xscale("log")
    ax.set_yscale("log")

    if xs.size > 0:
        mn = xs.min()
        mx = xs.max()
        ax.plot([mn, mx], [mn, mx], linestyle="--",
                color="gray", linewidth=1.0)

    ax.set_xlabel("P(w)")
    ax.set_ylabel("P(rc(w))")
    ax.set_title(f"Chargaff scatter, k = {k_mer}\nPearson = {pear:.3f}")
    savefig(f"kmer{k_mer}_chargaff_scatter")
    plt.close()

    # ---- Model vs genomic frequencies --------------------------------
    if has_genome and "genome_freq" in df.columns:
        mask2 = df["genome_freq"].notna() & (df["Pk"] > 0) & (df["genome_freq"] > 0)
        xs2 = df.loc[mask2, "Pk"].values
        ys2 = df.loc[mask2, "genome_freq"].values

        pear2 = pearsonr(xs2, ys2)[0] if xs2.size > 1 else np.nan

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(
            xs2, ys2,
            alpha=0.35,
            s=20,
            color=COLOR_GREEN,
            edgecolor="black",
            linewidth=0.3
        )

        # KDE in real space
        add_kde(ax, xs2, ys2, log=False)
        # KDE in log space
        add_kde(ax, xs2, ys2, log=True)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("P(w) (model)")
        ax.set_ylabel("Genomic frequency")
        ax.set_title(f"P(w) vs genomic frequency, k = {k_mer}\nPearson = {pear2:.3f}")
        savefig(f"kmer{k_mer}_model_vs_genome")
        plt.close()
    else:
        print(f"[INFO] No genomic frequencies for k={k_mer}.")


def plot_all_kmer_detailed(kmer_list=None):
    if kmer_list is None:
        kmer_list = [1, 2, 3, 4, 5, 6, 7]
    for k in kmer_list:
        print(f"[KMER] Detailed analysis for k = {k}")
        plot_kmer_detailed(k)


# ---------------------------------------------------------------------
# 5. Dinucleotide (k=2) figure – model vs genomic frequencies
# ---------------------------------------------------------------------

def plot_k2_dinucleotide_comparison():
    """
    Recreates the Keras notebook figure:
    comparison between P₂(model) and genomic frequencies for dinucleotides.

    Needs kmer2_energies_vs_genome.csv with columns:
        kmer, Pk, Em, genome_freq, genome_std
    """
    fname = "kmer2_energies_vs_genome.csv"
    df = load_csv(fname)
    if df is None:
        print("[WARN] Dinucleotide file not found.")
        return

    # Canonical order of 16 dinucleotides
    kmers = [
        "AA","AC","AG","AT",
        "CA","CC","CG","CT",
        "GA","GC","GG","GT",
        "TA","TC","TG","TT"
    ]

    df = df.set_index("kmer").loc[kmers].reset_index()

    P_model  = df["Pk"].values
    P_real   = df["genome_freq"].values
    std_real = df["genome_std"].values

    x = np.arange(len(kmers))

    plt.figure(figsize=(8, 4))
    plt.errorbar(
        x, P_model,
        yerr=None,
        fmt="-o",
        label="P₂ (model)",
        color=COLOR_GREEN,
        capsize=4
    )
    plt.errorbar(
        x, P_real,
        yerr=std_real,
        fmt="-o",
        label="Genomic frequency (± SD)",
        color=COLOR_ROSE,
        capsize=4
    )

    plt.xticks(x, kmers)
    plt.ylabel("Value")
    plt.xlabel("Dinucleotide")
    plt.title("Dinucleotides: P₂(model) vs genomic frequencies")
    plt.legend()
    savefig("dinucleotides_P2_vs_genome")
    plt.close()


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

def main():
    print("=== Chargaff analysis: start ===")

    print("\n[STEP] CV plateau (Pearson & MSE)")
    plot_cv_plateau()

    print("\n[STEP] CV per-fold distribution")
    plot_cv_fold_distribution()

    print("\n[STEP] Siamese scatter plots (k = 1..7)")
    plot_siamese_scatters()

    print("\n[STEP] k-mer summary (Chargaff & genomic correlation)")
    plot_kmer_summary()

    print("\n[STEP] Detailed k-mer analysis (Chargaff & model vs genome)")
    plot_all_kmer_detailed()

    print("\n[STEP] Dinucleotide figure (k = 2)")
    plot_k2_dinucleotide_comparison()

    print("\n=== Chargaff analysis: done. Figures saved in ./figures ===")


if __name__ == "__main__":
    main()


#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Energy vs -log(genome frequency) analysis for k-mers.

Assumes the existence of CSV files:
    kmer{k}_energies_vs_genome.csv

with columns:
    kmer, Pk, Em, genome_freq, genome_std

For each k, this script:
    - filters k-mers with valid genome_freq > 0 and finite Em
    - computes Y = -log(genome_freq)
    - computes Pearson correlation between Em and Y
    - produces scatter + KDE plots
    - collects all correlations in a summary CSV
    - plots Pearson vs k

Output directory: ./figures_energy_logfreq/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------

DATA_DIR = "."   # directory where kmer{k}_energies_vs_genome.csv live
FIG_DIR  = "figures_energy_logfreq"
os.makedirs(FIG_DIR, exist_ok=True)

# Colors (as requested)
COLOR_GREEN = "#8FA98F"   # main model color
COLOR_ROSE  = "#B98F8F"   # not strictly needed here, but kept for consistency
COLOR_KDE   = "#4B5C4B"   # KDE contour color

# Global plotting style
sns.set_style("whitegrid")
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["font.size"] = 13


def savefig(name: str):
    """Save current figure as PNG and PDF into FIG_DIR."""
    png = os.path.join(FIG_DIR, f"{name}.png")
    pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    plt.savefig(png, bbox_inches="tight", dpi=350)
    plt.savefig(pdf, bbox_inches="tight")
    print(f"[FIG] Saved: {png}")
    print(f"[FIG] Saved: {pdf}")


def analyze_energy_vs_logfreq_for_k(k: int) -> dict:
    """
    For a given k, load kmer{k}_energies_vs_genome.csv, compute
    correlation between Em and -log(genome_freq), and produce plots.

    Returns a dict with summary stats for that k:
        {
          "k": k,
          "pearson_E_logfreq": r,
          "n_points": n
        }
    or None if the file does not exist or if there are < 2 valid points.
    """
    fname = os.path.join(DATA_DIR, f"kmer{k}_energies_vs_genome.csv")
    if not os.path.exists(fname):
        print(f"[WARN] File not found for k={k}: {fname}")
        return None

    print(f"[LOAD] k={k} from {fname}")
    df = pd.read_csv(fname)

    # We need valid genome_freq > 0 and finite Em
    mask = (
        df["genome_freq"].notna() &
        (df["genome_freq"] > 0) &
        df["Em"].notna() &
        np.isfinite(df["Em"])
    )
    dfv = df.loc[mask].copy()

    if len(dfv) < 2:
        print(f"[WARN] Not enough valid points for k={k} (n={len(dfv)})")
        return None

    # X = Em, Y = -log(freq)
    X = dfv["Em"].values
    Y = -np.log(dfv["genome_freq"].values)

    # Pearson correlation
    r = pearsonr(X, Y)[0]
    print(f"[INFO] k={k}: Pearson(Em, -log freq) = {r:.4f} (n={len(X)})")

    # ------------------------------------------------------------------
    # SCATTER + KDE (jointplot style, but implemented manually)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))

    # Scatter
    ax.scatter(
        X, Y,
        color=COLOR_GREEN,
        alpha=0.4,
        edgecolor="black",
        s=20,
        linewidth=0.5
    )

    # 2D KDE (if enough points)
    if len(dfv) > 50:
        try:
            sns.kdeplot(
                x=X,
                y=Y,
                levels=5,
                color=COLOR_KDE,
                linewidths=1.0,
                fill=False,
                ax=ax
            )
        except Exception as e:
            print(f"[WARN] KDE failed for k={k}: {e}")

    ax.set_xlabel("Energy E(w)", fontsize=14)
    ax.set_ylabel("-log genome frequency", fontsize=14)
    ax.set_title(
        f"k-mer length = {k}\nPearson(Em, -log freq) = {r:.3f}",
        fontsize=14
    )
    ax.set_facecolor("white")
    plt.grid(True, linestyle="--", alpha=0.5)

    savefig(f"energy_vs_logfreq_k{k}")
    plt.close()

    return {
        "k": k,
        "pearson_E_logfreq": float(r),
        "n_points": int(len(X))
    }


def main(k_list=None):
    """
    Run the analysis for all desired k values and build a summary
    correlation vs k plot.
    """
    if k_list is None:
        k_list = [1, 2, 3, 4, 5, 6, 7]

    results = []
    for k in k_list:
        res = analyze_energy_vs_logfreq_for_k(k)
        if res is not None:
            results.append(res)

    if not results:
        print("[ERROR] No valid results, nothing to summarize.")
        return

    summary_df = pd.DataFrame(results).sort_values("k")
    summary_path = os.path.join(FIG_DIR, "summary_energy_vs_logfreq.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"[CSV] Saved summary to {summary_path}")

    # Plot Pearson vs k
    plt.figure(figsize=(6, 4))
    plt.plot(
        summary_df["k"],
        summary_df["pearson_E_logfreq"],
        marker="o",
        color=COLOR_GREEN,
        linewidth=2
    )
    plt.xlabel("k-mer length", fontsize=14)
    plt.ylabel("Pearson(Em, -log genome freq)", fontsize=14)
    plt.title("Correlation between energy and -log genome frequency", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    savefig("pearson_energy_vs_logfreq_vs_k")
    plt.close()

    print("\n[DONE] Energy vs -log(freq) analysis complete.")


if __name__ == "__main__":
    main()


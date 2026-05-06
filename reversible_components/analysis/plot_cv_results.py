"""

Reads:
    folds_base.csv
    folds_twoheads.csv
    summary_base.csv
    summary_twoheads.csv

Produces:
    - Pearson and MSE "plateau" plots (per k) in the style:
        * boxplot per k
        * median trend line
        * ± std band
        * optional baseline line (for Pearson)
    - direct comparison base vs two-heads (errorbar-style)
    - delta performance (two-heads - base)
    - boxplots of per-fold distributions
    - summary_comparison.csv

All outputs are saved in:
    results_twoheads_analysis/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
import matplotlib.patches as mpatches

# =============================================================================
# CONFIG & PATHS
# =============================================================================

OUT_DIR = "results_twoheads_analysis"
os.makedirs(OUT_DIR, exist_ok=True)

path = ".../Human_Mutation_Field/results_twoheads/"
FOLDS_BASE = path + "folds_base.csv"
FOLDS_TWOH = path + "folds_twoheads.csv"
SUM_BASE   = path + "summary_base.csv"
SUM_TWOH   = path + "summary_twoheads.csv"

# Upper bound (baseline MLP) Pearson – change if needed
BASELINE_PEARSON = 0.946

# Colors
COLOR_BASE   = "#8FA98F"  # green – base model
COLOR_TWOH   = "#B98F8F"  # rose – two-heads model
COLOR_KDE    = "#4B5C4B"  # (not used here, but for consistency if needed)

# Global style
sns.set_style("whitegrid")
plt.rcParams["axes.linewidth"] = 1.2
plt.rcParams["font.size"] = 13


# =============================================================================
# LOAD DATA
# =============================================================================

dfb  = pd.read_csv(FOLDS_BASE)
dft  = pd.read_csv(FOLDS_TWOH)
sumb = pd.read_csv(SUM_BASE)
sumt = pd.read_csv(SUM_TWOH)

# Ensure ordering
dfb = dfb.sort_values(["k", "fold"])
dft = dft.sort_values(["k", "fold"])

ks = sorted(dfb["k"].unique())

# Means and std per k
mean_base = dfb.groupby("k")[["pearson", "mse"]].mean()
std_base  = dfb.groupby("k")[["pearson", "mse"]].std()

mean_twoh = dft.groupby("k")[["pearson", "mse"]].mean()
std_twoh  = dft.groupby("k")[["pearson", "mse"]].std()


# Small helper for nice y-axis formatting
def fmt_y(x, pos):
    return f"{x:.2f}"


# =============================================================================
# 1. PLATEAU STYLE PLOTS (BASE model only, Pearson & MSE)
# =============================================================================

def plot_plateau_metric(
    df_folds: pd.DataFrame,
    metric: str,
    color: str,
    baseline_value: float = None,
    baseline_label: str = None,
    fname: str = "plateau_base_metric.png",
    ylabel: str = "Score",
    title: str = "",
):
    """
    Plateau-style plot:
      - boxplot for each k
      - median line with markers
      - ± std band
      - optional horizontal baseline
    """
    df_plot = df_folds.rename(columns={metric: "score"}).copy()
    df_plot["k"] = df_plot["k"].astype(int)
    unique_k = sorted(df_plot["k"].unique())

    fig, ax = plt.subplots(figsize=(8, 6))

    # --- boxplot per k ---
    sns.boxplot(
        x="k",
        y="score",
        data=df_plot,
        showfliers=False,
        width=0.6,
        boxprops={
            "facecolor": color,
            "alpha": 0.55,
            "edgecolor": "black",
            "linewidth": 1,
        },
        medianprops={"color": "black", "linewidth": 1},
        whiskerprops={"linewidth": 1},
        capprops={"linewidth": 1},
        ax=ax,
    )

    # --- baseline line (optional) ---
    handles = []
    if baseline_value is not None:
        baseline_line = ax.axhline(
            y=baseline_value,
            color=COLOR_TWOH,
            linestyle="--",
            linewidth=2,
            label=baseline_label if baseline_label else "Baseline",
        )
        handles.append(baseline_line)

    # --- median & std per k (from df_plot) ---
    median_values = df_plot.groupby("k")["score"].median()
    std_values    = df_plot.groupby("k")["score"].std()

    median_scores = median_values.values
    std_scores    = std_values.values

    # positions used by seaborn : 0..len(unique_k)-1
    positions = np.arange(len(unique_k))

    # median trend line
    median_line = ax.plot(
        positions,
        median_scores,
        color=color,
        marker="o",
        markersize=7,
        linewidth=2,
        label="Median across folds",
    )[0]
    handles.append(
        mpatches.Patch(
            facecolor=color,
            edgecolor="black",
            label="Per-k distribution (boxplot)",
        )
    )

    # std band
    ax.fill_between(
        positions,
        median_scores - std_scores,
        median_scores + std_scores,
        color=color,
        alpha=0.20,
        linewidth=0,
    )

    # --- labels & formatting ---
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_y))
    ax.set_xlabel("Interaction length k", fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_xticks(positions)
    ax.set_xticklabels(unique_k, fontsize=13)
    ax.set_yticklabels([fmt_y(y, None) for y in ax.get_yticks()], fontsize=13)
    ax.set_facecolor("white")
    plt.grid(True, linestyle="--", alpha=0.5)

    if title:
        ax.set_title(title, fontsize=15)

    # legend
    if baseline_value is not None:
        ax.legend(
            handles=[handles[-1], baseline_line],
            fontsize=13,
            loc="lower right",
            frameon=True,
        )
    else:
        ax.legend(
            fontsize=13,
            loc="lower right",
            frameon=True,
        )

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=350, bbox_inches="tight")
    plt.close()


# Pearson plateau for BASE (with baseline)
plot_plateau_metric(
    df_folds=dfb,
    metric="pearson",
    color=COLOR_BASE,
    baseline_value=BASELINE_PEARSON,
    baseline_label="Baseline model (upper bound)",
    fname="pearson_plateau_base.png",
    ylabel="Pearson correlation",
    title="Base model – Pearson vs k (20-fold CV)",
)

# MSE plateau for BASE (no baseline here, unless you have a reference MSE)
plot_plateau_metric(
    df_folds=dfb,
    metric="mse",
    color=COLOR_BASE,
    baseline_value=None,
    fname="mse_plateau_base.png",
    ylabel="MSE",
    title="Base model – MSE vs k (20-fold CV)",
)


# =============================================================================
# 2. DIRECT COMPARISON BASE vs TWO-HEADS (MEANS ± STD – ERRORBAR STYLE)
# =============================================================================

# Pearson comparison
plt.figure(figsize=(8, 6))
plt.errorbar(
    ks,
    mean_base["pearson"],
    yerr=std_base["pearson"],
    marker="o",
    label="Base model",
    capsize=4,
    color=COLOR_BASE,
    linewidth=1.8,
)
plt.errorbar(
    ks,
    mean_twoh["pearson"],
    yerr=std_twoh["pearson"],
    marker="s",
    label="Two-heads model",
    capsize=4,
    color=COLOR_TWOH,
    linewidth=1.8,
)
plt.xlabel("Interaction length k")
plt.ylabel("Pearson (mean ± std)")
plt.title("Base vs two-heads – Pearson over cross-validation")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pearson_base_vs_twoheads.png"), dpi=350)
plt.close()

# MSE comparison
plt.figure(figsize=(8, 6))
plt.errorbar(
    ks,
    mean_base["mse"],
    yerr=std_base["mse"],
    marker="o",
    label="Base model",
    capsize=4,
    color=COLOR_BASE,
    linewidth=1.8,
)
plt.errorbar(
    ks,
    mean_twoh["mse"],
    yerr=std_twoh["mse"],
    marker="s",
    label="Two-heads model",
    capsize=4,
    color=COLOR_TWOH,
    linewidth=1.8,
)
plt.xlabel("Interaction length k")
plt.ylabel("MSE (mean ± std)")
plt.title("Base vs two-heads – MSE over cross-validation")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "mse_base_vs_twoheads.png"), dpi=350)
plt.close()


# =============================================================================
# 3. DELTA PERFORMANCE (two-heads - base)
# =============================================================================

delta_pear = mean_twoh["pearson"] - mean_base["pearson"]
delta_mse  = mean_twoh["mse"]     - mean_base["mse"]

# Delta Pearson
plt.figure(figsize=(8, 6))
plt.plot(ks, delta_pear, marker="o", color=COLOR_TWOH, linewidth=2)
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Interaction length k")
plt.ylabel("Δ Pearson (two-heads – base)")
plt.title("Effect of Chargaff-aware architecture on Pearson")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "delta_pearson.png"), dpi=350)
plt.close()

# Delta MSE
plt.figure(figsize=(8, 6))
plt.plot(ks, delta_mse, marker="o", color=COLOR_TWOH, linewidth=2)
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.xlabel("Interaction length k")
plt.ylabel("Δ MSE (two-heads – base)")
plt.title("Effect of Chargaff-aware architecture on MSE")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "delta_mse.png"), dpi=350)
plt.close()


# =============================================================================
# 4. BOXplots of per-fold distributions
# =============================================================================

# Base model – Pearson per fold
plt.figure(figsize=(10, 6))
sns.boxplot(
    x="k",
    y="pearson",
    data=dfb,
    showfliers=False,
    width=0.6,
    boxprops={"facecolor": COLOR_BASE, "alpha": 0.55, "edgecolor": "black", "linewidth": 1},
    medianprops={"color": "black", "linewidth": 1},
    whiskerprops={"linewidth": 1},
    capprops={"linewidth": 1},
)
plt.title("Base model – Pearson distribution across folds")
plt.xlabel("Interaction length k")
plt.ylabel("Pearson")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pearson_box_base.png"), dpi=350)
plt.close()

# Two-heads model – Pearson per fold
plt.figure(figsize=(10, 6))
sns.boxplot(
    x="k",
    y="pearson",
    data=dft,
    showfliers=False,
    width=0.6,
    boxprops={"facecolor": COLOR_TWOH, "alpha": 0.55, "edgecolor": "black", "linewidth": 1},
    medianprops={"color": "black", "linewidth": 1},
    whiskerprops={"linewidth": 1},
    capprops={"linewidth": 1},
)
plt.title("Two-heads model – Pearson distribution across folds")
plt.xlabel("Interaction length k")
plt.ylabel("Pearson")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pearson_box_twoheads.png"), dpi=350)
plt.close()


# =============================================================================
# 5. SUMMARY CSV
# =============================================================================

summary_df = pd.DataFrame({
    "k": ks,
    "pearson_base_mean": mean_base["pearson"].values,
    "pearson_base_std":  std_base["pearson"].values,
    "pearson_twoh_mean": mean_twoh["pearson"].values,
    "pearson_twoh_std":  std_twoh["pearson"].values,
    "delta_pearson":     delta_pear.values,
    "mse_base_mean":     mean_base["mse"].values,
    "mse_base_std":      std_base["mse"].values,
    "mse_twoh_mean":     mean_twoh["mse"].values,
    "mse_twoh_std":      std_twoh["mse"].values,
    "delta_mse":         delta_mse.values,
})

summary_df.to_csv(os.path.join(OUT_DIR, "summary_comparison.csv"), index=False)

print("\n=== ANALYSIS COMPLETED ===")
print(f"All results saved in: {OUT_DIR}")


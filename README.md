# Human Mutation Field

## Reversible and Irreversible Components of the Human Mutational Field

> Computational analysis of context-dependent human germline mutation rates using energy-based neural models, Chargaff symmetry, and irreversible-cycle diagnostics.

---

# Graphical Abstract

<p align="center">
  <img src="graphical_abstract.png" width="900">
</p>

The graphical abstract summarizes the reversible and irreversible structure of the human mutational field, including energy-based representations, Chargaff symmetry, and cycle-based non-equilibrium components.

---

# Overview

This repository contains the code used to study reversible and irreversible structure in the human context-dependent mutational field.

The project models directional mutation asymmetries between 7-mers using energy-based neural architectures and analyzes:

* mutation log-ratio fields;
* Chargaff symmetry;
* effective energy landscapes;
* genomic k-mer statistics;
* population-specific mutational energies;
* irreversible cycle structure;
* Hodge decomposition of mutational flows.

The core object of study is:

```math
\phi(s_1,s_2) = \log \frac{P(s_1 \to s_2)}{P(s_2 \to s_1)}
```

which is interpreted as a mutation flow on sequence space.

---

# Repository Structure

```text
Human_Mutation_Field/
├── data/
│   ├── ng-Copy1.3511-tab8.csv
│   ├── mutation_pairs.npz
│   ├── Human_DNA.km1.txt
│   ├── Human_DNA.km2.txt
│   ├── ...
│   └── Human_DNA.km7.txt
│
├── baseline/
│   └── baseline_simplemlp.py
│
├── reversible_components/
│   ├── training/
│   │   └── energy_models_training.py
│   │
│   └── analysis/
│       ├── plot_cv_results.py
│       ├── post_analysis.py
│       ├── population_energy_results.py
│       ├── energy_vs_logfreq_analysis.py
│       └── paper_figures.py
│
└── irreversible_components/
    └── irreversible_components.ipynb
```

---

# Data

The `data/` folder contains:

| File                                        | Description                               |
| ------------------------------------------- | ----------------------------------------- |
| `ng-Copy1.3511-tab8.csv`                    | Human 7-mer mutation-rate dataset         |
| `mutation_pairs.npz`                        | Preprocessed `(X1, X2, y)` mutation pairs |
| `Human_DNA.km1.txt` ... `Human_DNA.km7.txt` | Human genomic k-mer frequencies           |

The mutation dataset contains:

* reference 7-mer;
* mutated 7-mer;
* African mutation probability;
* Asian mutation probability;
* European mutation probability;
* reverse-complement sequences.

---

# Installation

## 1. Create conda environment

```bash
conda create -n human-mutation-field python=3.10 -y
conda activate human-mutation-field
```

---

## 2. Install dependencies

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn torch jupyter
```

If you have a CUDA GPU, install the appropriate CUDA-enabled PyTorch version from:

```text
https://pytorch.org/get-started/locally/
```

---

# Quick Start

## Baseline model

```bash
python baseline/baseline_simplemlp.py
```

---

## Train energy-based models

```bash
python reversible_components/training/energy_models_training.py --mode base
```

or

```bash
python reversible_components/training/energy_models_training.py --mode twoheads
```

or

```bash
python reversible_components/training/energy_models_training.py --mode both
```

---

## Generate cross-validation analysis

```bash
python reversible_components/analysis/plot_cv_results.py
```

---

## Run Chargaff and k-mer analysis

```bash
python reversible_components/analysis/post_analysis.py
```

---

## Population-specific energy landscapes

```bash
python reversible_components/analysis/population_energy_results.py
```

---

## Energy vs genome frequency analysis

```bash
python reversible_components/analysis/energy_vs_logfreq_analysis.py
```

---

## Generate paper figures

```bash
python reversible_components/analysis/paper_figures.py
```

---

## Irreversible component analysis

Open:

```text
irreversible_components/irreversible_components.ipynb
```

or execute the exported Python version.

---

# Baseline Model

File:

```text
baseline/baseline_simplemlp.py
```

Implements a standard fully-connected MLP baseline.

Features:

* 20 random train/test splits;
* Pearson and MSE evaluation;
* prediction CSV export;
* unconstrained mutation prediction baseline.

Outputs:

```text
baseline_simplemlp_20runs_metrics.csv
baseline_simplemlp_run*_test_predictions.csv
```

---

# Reversible Components

## Energy-Based Siamese Models

File:

```text
reversible_components/training/energy_models_training.py
```

Main training pipeline.

Implements:

### Base Siamese model

```math
\Delta E = E(s_1) - E(s_2)
```

### Chargaff-aware two-heads model

The two-heads architecture explicitly enforces approximate reverse-complement symmetry:

```math
E(w) \approx E(rc(w))
```

using an auxiliary loss:

```math
E(w) - E(rc(w)) \to 0
```

---

## Cross-validation analysis

File:

```text
reversible_components/analysis/plot_cv_results.py
```

Produces:

* Pearson plateau curves;
* MSE plateau curves;
* fold-by-fold boxplots;
* base vs two-heads comparisons;
* delta-performance plots.

---

## Chargaff and k-mer analysis

File:

```text
reversible_components/analysis/post_analysis.py
```

Main biological/statistical analysis.

For k = 1..7:

* computes effective probabilities:

```math
P_k(w) \propto e^{-E_k(w)}
```

* evaluates Chargaff symmetry:

```math
P(w) \leftrightarrow P(rc(w))
```

* compares inferred probabilities with real genomic k-mer frequencies.

Produces:

* k-mer probability tables;
* genome correlation analysis;
* Chargaff correlation analysis;
* summary figures.

---

## Population-specific energies

File:

```text
reversible_components/analysis/population_energy_results.py
```

Builds population-specific energy landscapes:

```math
E_{AFR}(w), E_{ASN}(w), E_{EUR}(w)
```

and compares them with the shared equilibrium energy:

```math
E_{mean}(w)
```

Analyses include:

* energy deviations;
* inter-population variability;
* pairwise energy correlations;
* shared vs population-specific predictive power.

---

## Energy vs genomic frequency

File:

```text
reversible_components/analysis/energy_vs_logfreq_analysis.py
```

Tests the statistical-mechanics interpretation:

```math
E(w) \sim -\log P_{genome}(w)
```

by comparing inferred energies against genomic k-mer frequencies.

---

## Paper figures

File:

```text
reversible_components/analysis/paper_figures.py
```

Generates final publication-style figures:

* predicted vs true scatter plots;
* Chargaff scatter plots;
* model vs genome scatter plots;
* KDE overlays;
* dinucleotide analyses;
* cross-validation summaries.

---

# Irreversible Components

File:

```text
irreversible_components/irreversible_components.ipynb
```

This notebook studies non-equilibrium structure in the mutation field.

---

## Kolmogorov cycle analysis

Computes 3-cycle affinities:

```math
\Sigma = \phi_{ab} + \phi_{bc} + \phi_{ca}
```

where:

```math
\phi_{ab} = \log \frac{k_{ab}}{k_{ba}}
```

The notebook evaluates:

* cycle violations;
* median absolute cycle affinity:

```math
median(|\Sigma|)
```

* fraction of large cycles;
* context-specific irreversibility.

---

## Hodge decomposition

Performs a discrete Hodge decomposition of the mutation flow.

Decomposes:

```math
\phi = \nabla E + \phi_{curl}
```

into:

* reversible gradient component;
* irreversible curl component.

The notebook estimates:

* fraction of reversible variance;
* fraction of curl variance;
* context-specific irreversibility strength.

---

## Theoretical ceiling analysis

Computes the maximum reversible correlation achievable by a pure energy model.

This estimates the theoretical ceiling:

```math
r_{max}
```

obtainable using only gradient/reversible structure.

---

# Outputs

Most scripts generate:

* CSV result tables;
* PNG/PDF figures;
* model checkpoints;
* prediction arrays.

Recommended directories to exclude from Git tracking:

```gitignore
results*/
figures*/
*.pt
*.pth
*.npy
__pycache__/
.ipynb_checkpoints/
```

---

# Scientific Interpretation

The project suggests that:

* a large fraction of the human mutational field is approximately reversible;
* mutation asymmetries can be represented through short-range effective energies;
* Chargaff symmetry emerges naturally from the learned energy landscape;
* residual irreversibility survives in the form of cycle affinities and curl structure.

This connects:

* statistical mechanics;
* sequence evolution;
* mutational processes;
* non-equilibrium dynamics;
* geometric decomposition of biological flows.

---

# Citation

If you use this repository, please cite:

```text
[Paper title here]
```

---

# Authors

Human Mutation Field project.

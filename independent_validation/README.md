# Independent validation of the human mutation field

Reproduction code for the rare-variant and family-based de novo mutation analyses (Figure 7, Results II E and Methods IV F). The original validation workflows were developed by Piero Fariselli; the extended analysis includes conservative non-CpG filtering and grouped held-out prediction.

## Installation

Run all command-line examples from this directory (`independent_validation/`). Python 3.12 is recommended (the original local workflow used Python 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

See [data/README.md](../data/README.md) for the original data sources, required filenames and download instructions. No datasets are distributed here. All inputs are shared in the repository root `data/` directory.

## Reproduce Figure 7

```bash
python prepare_dnm_counts.py
python extended_validation.py --data-dir ../data --output-dir results --bootstrap 1000
```

The first command extracts the Jónsson archive, filters events, retrieves hg38 contexts and writes directed counts. The second reproduces the original conditional fits, performs the common-support and non-CpG analyses, evaluates five-fold grouped cross-validation, and saves the final figure and numerical summaries. The checkpoints are intentionally strict: 98,579 events, 16,384 cycles, 1,823 complete cycles, and agreement with the original reference-specific fitted coefficients and likelihood ratios.

To regenerate the figure without repeating the statistical analyses:

```bash
python plot_figure7.py --results-dir results --output-dir results
```

## Files

| File | Purpose |
|---|---|
| `prepare_dnm_counts.py` | Original DNM preprocessing, adapted for local execution |
| `mutation_field_utils.py` | Reference loaders, cycle affinities, Hodge projection and likelihood helpers |
| `extended_validation.py` | Numerical analyses, replication checks and grouped cross-validation |
| `plot_figure7.py` | Single final Figure 7 plotting implementation |
| `carlson_validation.py` | Original Carlson validation, including rate checks, masked spectra and robustness controls |
| `jonsson_validation.py` | Original Jónsson validation, including complete-cycle comparisons, product-difference sensitivity and conditional fits |

## Original validation diagnostics (optional)

The original workflows by Piero Fariselli are provided as standalone Python scripts, with notebook display calls replaced by saved figures and console output. They retain their original statistical calculations. They are not prerequisites for Figure 7, which uses the main pipeline above.

```bash
python carlson_validation.py
python jonsson_validation.py
```

Outputs are written to `results/carlson_clean_outputs/` and `results/jonsson_original/`, respectively. The Jónsson script independently repeats preprocessing and therefore requires hg38.2bit.

## Results

- Panel a: `carlson_cycle_summary.csv`.
- Panel b: `dnm_cycle_summary.csv`, `figure7b_points.csv`.
- Panel c: `multinomial_fits.csv` (native-support replication and common-support fits, standardized and unscaled coefficients, robust intervals).
- Panel d: `cv_summary.csv`, `cv_folds.csv`, `cv_group_scores.csv`, `cv_training_scales.csv`, `fold_assignment.csv`.
- Reproduction audit: `replication_check.csv`.
- Figure: `Figure7_extended.pdf`, `.svg`, `.png`.

## Statistical scope

New fits use common support across AV, ERV and MAC10+. Non-CpG flanks exclude cytosine immediately upstream or guanine immediately downstream of the mutable base; this is stricter than the cycle-specific CpG annotation used in panels a and b. Cross-validation uses five reverse-complement flank-block folds, seed 20261124, with training-only standardization. Panel c uses cluster-robust Wald intervals and panel d uses a block bootstrap of out-of-fold contributions conditional on the fitted models. The model predicts mutation destinations conditional on an observed mutation, not absolute mutation rates or generalization to independent family cohorts. Reference-rate uncertainty is not propagated. The reference loaders use the reverse-complement expansion of the original validation notebooks; this does not independently validate strand symmetry.

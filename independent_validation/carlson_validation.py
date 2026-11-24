"""Original validation workflow by Piero Fariselli, adapted from the notebook for command-line execution."""
from __future__ import annotations
from pathlib import Path

BASE = Path(__file__).resolve().parent

if __name__ == "__main__":

    # # Carlson 2018: clean 7-mer validation of mutation-field non-equilibrium
    #
    # This notebook contains only the analyses needed to test the mutation-field result with the independent 7-mer table from Carlson *et al.* (2018). It does **not** train a neural network.
    #
    # For each 6-base flanking context and central substitution $x\to y$, the table provides a relative rate estimate
    #
    # $$m_{x\to y}=\frac{\text{number of observed variants}}{\text{number of genomic opportunities}}.$$
    #
    # The directed field, triangle affinity and Hodge decomposition are then
    #
    # $$\phi_{xy}=\log\frac{m_{x\to y}}{m_{y\to x}},\qquad
    # \mathcal A_{xyz}=\phi_{xy}+\phi_{yz}+\phi_{zx},\qquad
    # \phi=\phi_{\mathrm{grad}}+\phi_{\mathrm{curl}}.$$
    #
    # An absolute per-generation mutation probability is not required: any common multiplicative normalization cancels from $\phi$ and therefore from $\mathcal A$. The three Carlson spectra are kept separate:
    #
    # - **ERV**: extremely rare variants (the primary Carlson map);
    # - **ERV masked**: the masking-based sensitivity analysis;
    # - **MAC10+**: variants with minor allele count at least 10.
    #
    # Important implementation detail: Carlson's classes are base-pair classes. In particular, `GC_AT` means C>T / G>A, whereas `GC_TA` means C>A / G>T. Reverse-complement observations are expanded, but reverse-complement-equivalent cycles and contexts are counted only once in scalar summaries.
    #
    # Reference: Carlson J. *et al.*, *Nature Communications* **9**, 3753 (2018), DOI 10.1038/s41467-018-05936-5.


    # ## 1. Analysis functions
    #
    # The next cell implements loading, validation, reverse-complement expansion, cycle affinities, the $K_4$ Hodge decomposition, reverse-complement orbit reduction, CpG annotation and paired comparisons. It normally does not need editing.



    import itertools
    import re
    from collections import defaultdict
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from scipy.stats import fisher_exact, mannwhitneyu, pearsonr, spearmanr


    BASES = tuple("ACGT")
    COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
    UNDIRECTED_EDGES = tuple(itertools.combinations(BASES, 2))
    TRIPLETS = tuple(itertools.combinations(BASES, 3))

    # Carlson base-pair mutation classes. The second tuple is the same physical
    # event read on the reverse-complement strand.
    TYPE_TO_MUTATIONS = {
        "AT_CG": (("A", "C"), ("T", "G")),
        "AT_GC": (("A", "G"), ("T", "C")),
        "AT_TA": (("A", "T"), ("T", "A")),
        "GC_AT": (("C", "T"), ("G", "A")),
        "GC_CG": (("C", "G"), ("G", "C")),
        "GC_TA": (("C", "A"), ("G", "T")),
    }

    MOTIF_RE = re.compile(r"^([ACGT]{7})\(([ACGT]{7})\)$")


    def revcomp(seq: str) -> str:
        return "".join(COMP[x] for x in seq[::-1])


    def rc_flank(context: str) -> str:
        assert len(context) == 6
        return revcomp(context)


    def mutate_center(seq: str, alt: str) -> str:
        return seq[:3] + alt + seq[4:]


    def parse_motif(value: str) -> tuple[str, str]:
        match = MOTIF_RE.match(str(value).strip())
        if match is None:
            raise ValueError(f"Cannot parse Carlson motif {value!r}")
        motif, motif_rc = match.groups()
        if revcomp(motif) != motif_rc:
            raise ValueError(f"Motif pair is not reverse-complement: {value!r}")
        return motif, motif_rc


    def validate_rate_columns(df: pd.DataFrame) -> pd.DataFrame:
        checks = []
        definitions = [
            ("ERV_rel_rate", "nERVs", "nMotifs"),
            ("ERV_rel_rate_mask", "nERVs_mask", "nMotifs_mask"),
            ("MAC10_rel_rate", "nMAC10", "nMotifs"),
        ]
        for rate, count, opportunity in definitions:
            calc = df[count].astype(float) / df[opportunity].astype(float)
            diff = np.abs(calc - df[rate].astype(float))
            checks.append(
                {
                    "rate_column": rate,
                    "count_column": count,
                    "opportunity_column": opportunity,
                    "max_abs_difference": float(diff.max()),
                    "all_close": bool(
                        np.allclose(calc, df[rate].astype(float), equal_nan=True)
                    ),
                }
            )
        return pd.DataFrame(checks)


    def load_carlson_table(path: str | Path, sheet: str = "7-mers") -> pd.DataFrame:
        df = pd.read_excel(path, sheet_name=sheet)
        required = {
            "Type", "Motif", "nERVs", "nMotifs", "ERV_rel_rate",
            "nERVs_mask", "nMotifs_mask", "ERV_rel_rate_mask",
            "nMAC10", "MAC10_rel_rate",
        }
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing Carlson columns: {sorted(missing)}")
        if not set(df["Type"]).issubset(TYPE_TO_MUTATIONS):
            raise ValueError("Unexpected Carlson mutation class")
        return df


    def missing_canonical_rows(df: pd.DataFrame) -> pd.DataFrame:
        observed = defaultdict(set)
        for row in df.itertuples(index=False):
            motif, _ = parse_motif(row.Motif)
            observed[row.Type].add(motif)
        rows = []
        for mutation_type, ((reference, _), _) in TYPE_TO_MUTATIONS.items():
            expected = {
                "".join(x)
                for x in itertools.product(BASES, repeat=7)
                if x[3] == reference
            }
            for motif in sorted(expected - observed[mutation_type]):
                rows.append({"Type": mutation_type, "Motif": motif})
        return pd.DataFrame(rows)


    def build_transitions(df: pd.DataFrame, rate_column: str) -> dict[tuple[str, str], float]:
        transitions = {}
        for row in df.itertuples(index=False):
            rate = float(getattr(row, rate_column))
            if not np.isfinite(rate) or rate <= 0:
                continue
            motif, motif_rc = parse_motif(row.Motif)
            (ref1, alt1), (ref2, alt2) = TYPE_TO_MUTATIONS[row.Type]
            if motif[3] != ref1 or motif_rc[3] != ref2:
                raise ValueError(
                    f"Center mismatch for {row.Type}: {motif}, {motif_rc}; "
                    f"expected {ref1}, {ref2}"
                )
            for source, target in (
                (motif, mutate_center(motif, alt1)),
                (motif_rc, mutate_center(motif_rc, alt2)),
            ):
                key = (source, target)
                if key in transitions and not np.isclose(transitions[key], rate):
                    raise ValueError(f"Conflicting duplicate transition: {key}")
                transitions[key] = rate
        return transitions


    def context_rates(transitions: dict[tuple[str, str], float]):
        result = defaultdict(dict)
        for (source, target), rate in transitions.items():
            if source[:3] != target[:3] or source[4:] != target[4:]:
                raise ValueError(f"Not a central substitution: {source}, {target}")
            context = source[:3] + source[4:]
            result[context][(source[3], target[3])] = float(rate)
        return result


    def build_phi(transitions: dict[tuple[str, str], float]):
        rates = context_rates(transitions)
        phi = {}
        for context, local in rates.items():
            values = {}
            for a, b in UNDIRECTED_EDGES:
                rab = local.get((a, b))
                rba = local.get((b, a))
                if rab is not None and rba is not None and rab > 0 and rba > 0:
                    values[(a, b)] = float(np.log(rab / rba))
            phi[context] = values
        return phi


    def phi_value(local_phi: dict[tuple[str, str], float], a: str, b: str) -> float:
        if a < b:
            return local_phi[(a, b)]
        return -local_phi[(b, a)]


    def field_dataframe(phi, label: str) -> pd.DataFrame:
        rows = []
        for context, local in phi.items():
            for a, b in UNDIRECTED_EDGES:
                if (a, b) in local:
                    rows.append({"context": context, "edge": f"{a}>{b}", f"phi_{label}": local[(a, b)]})
        return pd.DataFrame(rows)


    def cycle_dataframe(phi, label: str) -> pd.DataFrame:
        rows = []
        for context, local in phi.items():
            for a, b, c in TRIPLETS:
                required = {(min(x, y), max(x, y)) for x, y in ((a, b), (b, c), (c, a))}
                affinity = np.nan
                if required.issubset(local):
                    affinity = (
                        phi_value(local, a, b)
                        + phi_value(local, b, c)
                        + phi_value(local, c, a)
                    )
                rows.append(
                    {
                        "context": context,
                        "triplet": "".join((a, b, c)),
                        f"affinity_{label}": affinity,
                    }
                )
        return pd.DataFrame(rows)


    def cycle_orbit_key(context: str, triplet: str):
        partner = (rc_flank(context), "".join(sorted(COMP[x] for x in triplet)))
        return min((context, triplet), partner)


    def deduplicate_cycles(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["orbit_key"] = [cycle_orbit_key(c, t) for c, t in zip(out.context, out.triplet)]
        out = out.sort_values(["context", "triplet"]).drop_duplicates("orbit_key")
        return out.drop(columns="orbit_key").reset_index(drop=True)


    def deduplicate_contexts(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["orbit_context"] = [min(x, rc_flank(x)) for x in out.context]
        out = out.sort_values("context").drop_duplicates("orbit_context")
        return out.drop(columns="orbit_context").reset_index(drop=True)


    def hodge_dataframe(phi, label: str):
        incidence = np.zeros((len(UNDIRECTED_EDGES), len(BASES)))
        for row, (a, b) in enumerate(UNDIRECTED_EDGES):
            incidence[row, BASES.index(a)] = -1.0
            incidence[row, BASES.index(b)] = 1.0
        reduced = incidence[:, 1:]  # A-pinned gauge

        rows = []
        all_phi, all_grad = [], []
        for context, local in phi.items():
            if not all(edge in local for edge in UNDIRECTED_EDGES):
                continue
            y = np.asarray([local[e] for e in UNDIRECTED_EDGES], dtype=float)
            g_reduced = np.linalg.lstsq(reduced, y, rcond=None)[0]
            gradient = reduced @ g_reduced
            curl = y - gradient
            phi_power = float(np.mean(y**2))
            grad_power = float(np.mean(gradient**2))
            curl_power = float(np.mean(curl**2))
            total = grad_power + curl_power
            rows.append(
                {
                    "context": context,
                    f"phi_power_{label}": phi_power,
                    f"grad_power_{label}": grad_power,
                    f"curl_power_{label}": curl_power,
                    f"frac_curl_{label}": curl_power / total if total > 0 else 0.0,
                }
            )
            all_phi.append(y)
            all_grad.append(gradient)
        df = pd.DataFrame(rows)
        x = np.concatenate(all_phi)
        y = np.concatenate(all_grad)
        r_max = float(pearsonr(x, y).statistic)
        return df, r_max


    def correlation_stats(x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        keep = np.isfinite(x) & np.isfinite(y)
        return {
            "n": int(keep.sum()),
            "pearson_r": float(pearsonr(x[keep], y[keep]).statistic),
            "spearman_rho": float(spearmanr(x[keep], y[keep]).statistic),
        }


    def context_rms_cycles(cycles: pd.DataFrame, label: str) -> pd.DataFrame:
        value = f"affinity_{label}"
        out = cycles.groupby("context")[value].apply(
            lambda z: float(np.sqrt(np.nanmean(np.asarray(z, float) ** 2)))
        )
        return out.rename(f"cycle_rms_{label}").reset_index()


    def pairwise_comparison(products_a, products_b, label_a: str, label_b: str):
        rows = []

        field = products_a["field"].merge(products_b["field"], on=["context", "edge"])
        stats = correlation_stats(field[f"phi_{label_a}"], field[f"phi_{label_b}"])
        rows.append({"quantity": "phi", **stats})

        cycles = deduplicate_cycles(
            products_a["cycles"].merge(products_b["cycles"], on=["context", "triplet"])
        )
        a = cycles[f"affinity_{label_a}"]
        b = cycles[f"affinity_{label_b}"]
        rows.append({"quantity": "signed_cycle_affinity", **correlation_stats(a, b)})
        rows.append({"quantity": "absolute_cycle_affinity", **correlation_stats(np.abs(a), np.abs(b))})

        rms_a = context_rms_cycles(products_a["cycles"], label_a)
        rms_b = context_rms_cycles(products_b["cycles"], label_b)
        rms = deduplicate_contexts(rms_a.merge(rms_b, on="context"))
        rows.append(
            {
                "quantity": "context_cycle_rms",
                **correlation_stats(rms[f"cycle_rms_{label_a}"], rms[f"cycle_rms_{label_b}"]),
            }
        )

        hodge = deduplicate_contexts(products_a["hodge"].merge(products_b["hodge"], on="context"))
        rows.append(
            {
                "quantity": "hodge_frac_curl",
                **correlation_stats(hodge[f"frac_curl_{label_a}"], hodge[f"frac_curl_{label_b}"]),
            }
        )
        rows.append(
            {
                "quantity": "hodge_curl_power",
                **correlation_stats(hodge[f"curl_power_{label_a}"], hodge[f"curl_power_{label_b}"]),
            }
        )
        out = pd.DataFrame(rows)
        out.insert(0, "comparison", f"{label_a}_vs_{label_b}")
        return out


    def state_has_cpg(context: str, base: str) -> bool:
        return context[2] + base == "CG" or base + context[3] == "CG"


    def annotate_cpg(cycles: pd.DataFrame, label: str) -> pd.DataFrame:
        out = cycles.dropna(subset=[f"affinity_{label}"]).copy()
        out["cpg_state"] = [any(state_has_cpg(c, b) for b in t) for c, t in zip(out.context, out.triplet)]
        out["cpg_transition_pair"] = [
            ((c[3] == "G" and "C" in t and "T" in t) or (c[2] == "C" and "G" in t and "A" in t))
            for c, t in zip(out.context, out.triplet)
        ]
        return out


    def cpg_summary(cycles: pd.DataFrame, label: str) -> pd.DataFrame:
        value = f"affinity_{label}"
        out = annotate_cpg(deduplicate_cycles(cycles), label)
        magnitude = np.abs(out[value].to_numpy(float))
        high = magnitude >= np.quantile(magnitude, 0.90)
        rows = []
        for annotation in ("cpg_state", "cpg_transition_pair"):
            flag = out[annotation].to_numpy(bool)
            table = np.array(
                [
                    [np.sum(high & flag), np.sum((~high) & flag)],
                    [np.sum(high & (~flag)), np.sum((~high) & (~flag))],
                ]
            )
            odds_ratio, fisher_p = fisher_exact(table)
            u = mannwhitneyu(magnitude[flag], magnitude[~flag], alternative="two-sided")
            rows.append(
                {
                    "dataset": label,
                    "annotation": annotation,
                    "n_annotated": int(flag.sum()),
                    "median_abs_affinity_annotated": float(np.median(magnitude[flag])),
                    "median_abs_affinity_other": float(np.median(magnitude[~flag])),
                    "top_decile_odds_ratio": float(odds_ratio),
                    "fisher_p": float(fisher_p),
                    "mannwhitney_p": float(u.pvalue),
                }
            )
        return pd.DataFrame(rows)


    def analyze_transition_dict(transitions, label: str):
        phi = build_phi(transitions)
        field = field_dataframe(phi, label)
        cycles = cycle_dataframe(phi, label)
        hodge, r_max = hodge_dataframe(phi, label)
        complete_cycles = cycles[f"affinity_{label}"].notna()
        dedup_cycles = deduplicate_cycles(cycles.loc[complete_cycles])
        dedup_hodge = deduplicate_contexts(hodge)
        summary = {
            "dataset": label,
            "directed_transitions": len(transitions),
            "contexts_any": len(phi),
            "valid_cycles": int(complete_cycles.sum()),
            "rc_independent_valid_cycles": len(dedup_cycles),
            "complete_hodge_contexts": len(hodge),
            "rc_independent_hodge_contexts": len(dedup_hodge),
            "cycle_sd": float(dedup_cycles[f"affinity_{label}"].std(ddof=1)),
            "median_abs_cycle_affinity": float(np.median(np.abs(dedup_cycles[f"affinity_{label}"]))),
            "mean_frac_curl": float(dedup_hodge[f"frac_curl_{label}"].mean()),
            "median_frac_curl": float(dedup_hodge[f"frac_curl_{label}"].median()),
            "r_max": r_max,
        }
        return {"phi": phi, "field": field, "cycles": cycles, "hodge": hodge, "summary": summary}


    def run_carlson_analysis(xlsx_path: str | Path):
        df = load_carlson_table(xlsx_path)
        rate_checks = validate_rate_columns(df)
        missing = missing_canonical_rows(df)

        labels = {
            "ERV_rel_rate": "ERV",
            "ERV_rel_rate_mask": "ERV_masked",
            "MAC10_rel_rate": "MAC10plus",
        }
        products = {}
        for rate_column, label in labels.items():
            products[label] = analyze_transition_dict(build_transitions(df, rate_column), label)

        summaries = pd.DataFrame([products[x]["summary"] for x in labels.values()])
        comparisons = pd.concat(
            [
                pairwise_comparison(products["ERV"], products["ERV_masked"], "ERV", "ERV_masked"),
                pairwise_comparison(products["ERV"], products["MAC10plus"], "ERV", "MAC10plus"),
            ],
            ignore_index=True,
        )
        cpg = pd.concat(
            [cpg_summary(products[label]["cycles"], label) for label in labels.values()],
            ignore_index=True,
        )
        return df, rate_checks, missing, products, summaries, comparisons, cpg



    # ## 2. Input file
    #
    # Place `41467_2018_5936_MOESM3_ESM.xlsx` in the repository root data/ directory. The fallback path below is only for the present workspace. The optional Aggarwala--Voight CSV is used only in the final section if available.

    XLSX_NAME = "41467_2018_5936_MOESM3_ESM.xlsx"
    CARLSON_XLSX = BASE.parent / "data" / XLSX_NAME
    AV_CSV = BASE.parent / "data" / "ng-Copy1.3511-tab8.csv"
    OUTPUT_DIR = BASE / "results" / "carlson_clean_outputs"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (CARLSON_XLSX, AV_CSV):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}. See data/README.md.")
    print("Carlson input:", CARLSON_XLSX)
    print("AV input:", AV_CSV)



    # ## 3. Integrity checks and the single missing 7-mer
    #
    # The notebook verifies the definitions of all three rate columns directly against the count and opportunity columns. It also enumerates the expected canonical 7-mers rather than silently imputing absent rows.

    carlson_df = load_carlson_table(CARLSON_XLSX)
    rate_checks = validate_rate_columns(carlson_df)
    missing_rows = missing_canonical_rows(carlson_df)

    print(f"Rows in 7-mer sheet: {len(carlson_df):,} (expected full grid: 24,576)")
    print("\nRate definitions:")
    print(rate_checks.to_string(index=False))
    print("\nMissing canonical rows:")
    print(missing_rows.to_string(index=False) if len(missing_rows) else "None")

    assert rate_checks["all_close"].all(), "A rate column does not equal count/opportunity."
    assert len(missing_rows) == 1, "The supplied Carlson table differs from the expected one-row omission."

    rate_checks.to_csv(OUTPUT_DIR / "carlson_rate_checks.csv", index=False)
    missing_rows.to_csv(OUTPUT_DIR / "carlson_missing_rows.csv", index=False)



    # ## 4. Cycle affinities and Hodge decomposition
    #
    # The primary analysis uses complete forward/reverse pairs. Missing or non-positive rates are excluded without pseudocounts. This is preferable here because the loss of support is negligible and avoids making the result depend on an arbitrary imputation.

    (
        carlson_df,
        rate_checks,
        missing_rows,
        products,
        dataset_summary,
        pairwise_summary,
        cpg_results,
    ) = run_carlson_analysis(CARLSON_XLSX)

    summary_columns = [
        "dataset", "directed_transitions", "valid_cycles",
        "rc_independent_valid_cycles", "complete_hodge_contexts",
        "rc_independent_hodge_contexts", "cycle_sd",
        "median_abs_cycle_affinity", "mean_frac_curl",
        "median_frac_curl", "r_max",
    ]
    print(dataset_summary[summary_columns].round(6).to_string(index=False))

    dataset_summary.to_csv(OUTPUT_DIR / "carlson_dataset_summary.csv", index=False)
    for label, result in products.items():
        valid_cycles = result["cycles"].dropna(subset=[f"affinity_{label}"])
        deduplicate_cycles(valid_cycles).to_csv(
            OUTPUT_DIR / f"carlson_{label}_cycles_rc_independent.csv", index=False
        )
        deduplicate_contexts(result["hodge"]).to_csv(
            OUTPUT_DIR / f"carlson_{label}_hodge_rc_independent.csv", index=False
        )



    # ## 5. Internal replication across Carlson spectra
    #
    # These are paired, reverse-complement-independent comparisons on common support. ERV versus masked ERV tests technical robustness. ERV versus MAC10+ compares a singleton-based spectrum with a substantially more frequent-variant spectrum.

    print(pairwise_summary.round(6).to_string(index=False))
    pairwise_summary.to_csv(OUTPUT_DIR / "carlson_pairwise_robustness.csv", index=False)



    # ## 6. CpG enrichment
    #
    # Two transparent annotations are reported: whether any state in the triangle contains a CpG at the mutated position, and the stricter presence of the canonical CpG transition pair (C/T next to a 3' G, or the reverse-complement G/A next to a 5' C). The main quantities are medians and top-decile odds ratios; tiny $p$-values should not be over-interpreted because neighboring contexts are not biologically independent.

    cpg_columns = [
        "dataset", "annotation", "n_annotated",
        "median_abs_affinity_annotated", "median_abs_affinity_other",
        "top_decile_odds_ratio", "fisher_p", "mannwhitney_p",
    ]
    print(cpg_results[cpg_columns].round(6).to_string(index=False))
    cpg_results.to_csv(OUTPUT_DIR / "carlson_cpg_summary.csv", index=False)



    # ## 7. Compact diagnostic figure

    import matplotlib.pyplot as plt


    cycle_pair = deduplicate_cycles(
        products["ERV"]["cycles"].merge(
            products["MAC10plus"]["cycles"], on=["context", "triplet"]
        )
    ).dropna(subset=["affinity_ERV", "affinity_MAC10plus"])

    hodge_pair = deduplicate_contexts(
        products["ERV"]["hodge"].merge(
            products["MAC10plus"]["hodge"], on="context"
        )
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    hb = axes[0, 0].hexbin(
        cycle_pair["affinity_ERV"], cycle_pair["affinity_MAC10plus"],
        gridsize=55, mincnt=1, cmap="viridis"
    )
    lim = np.nanmax(np.abs(cycle_pair[["affinity_ERV", "affinity_MAC10plus"]].to_numpy()))
    axes[0, 0].plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    axes[0, 0].set(xlabel="ERV affinity", ylabel="MAC10+ affinity", title="A  Signed cycle affinities")
    fig.colorbar(hb, ax=axes[0, 0], label="cycle count")

    hb = axes[0, 1].hexbin(
        hodge_pair["curl_power_ERV"], hodge_pair["curl_power_MAC10plus"],
        gridsize=45, mincnt=1, bins="log", cmap="magma"
    )
    hi = np.nanmax(hodge_pair[["curl_power_ERV", "curl_power_MAC10plus"]].to_numpy())
    axes[0, 1].plot([0, hi], [0, hi], "k--", lw=0.8)
    axes[0, 1].set(xlabel="ERV curl power", ylabel="MAC10+ curl power", title="B  Context-level curl power")
    fig.colorbar(hb, ax=axes[0, 1], label="log10 count")

    affinity_sets = []
    for label in ("ERV", "ERV_masked", "MAC10plus"):
        valid = deduplicate_cycles(products[label]["cycles"].dropna(subset=[f"affinity_{label}"]))
        affinity_sets.append(np.abs(valid[f"affinity_{label}"].to_numpy()))
    axes[1, 0].boxplot(affinity_sets, tick_labels=["ERV", "ERV masked", "MAC10+"], showfliers=False)
    axes[1, 0].set(ylabel=r"$|\mathcal{A}|$", title="C  Non-equilibrium magnitude")

    bar = cpg_results[cpg_results["annotation"] == "cpg_transition_pair"].copy()
    x = np.arange(len(bar))
    w = 0.36
    axes[1, 1].bar(x - w / 2, bar["median_abs_affinity_annotated"], w, label="CpG transition pair")
    axes[1, 1].bar(x + w / 2, bar["median_abs_affinity_other"], w, label="Other cycles")
    axes[1, 1].set_xticks(x, bar["dataset"])
    axes[1, 1].set(ylabel=r"median $|\mathcal{A}|$", title="D  CpG enrichment")
    axes[1, 1].legend(frameon=False, fontsize=8)

    fig.suptitle("Carlson 7-mer mutation field: robustness and circulation", fontsize=14)
    fig.tight_layout()
    figure_path = OUTPUT_DIR / "carlson_clean_diagnostics.png"
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved and displayed:", figure_path)
    print("Saved figure:", figure_path)



    # ## 8. Optional direct comparison with the Aggarwala--Voight table
    #
    # If `ng-Copy1.3511-tab8.csv` is placed in the repository root data/ directory, this cell applies exactly the same definitions and common-support/RC-orbit rules to the original table and Carlson. It is deliberately optional so that the Carlson analysis remains complete and reproducible on its own.

    def load_aggarwala_voight_csv(path: str | Path) -> dict[tuple[str, str], float]:
        transitions = {}
        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if "Reference-sequences" in line or not line.strip():
                    continue
                fields = line.rstrip("\n").split(";")
                if len(fields) != 7:
                    raise ValueError(f"Unexpected AV row {line_number}: {len(fields)} fields")
                source, target, african, asian, european, source_rc, target_rc = fields
                rate = np.mean([float(african), float(asian), float(european)])
                for a, b in ((source, target), (source_rc, target_rc)):
                    if len(a) != 7 or len(b) != 7 or a[:3] != b[:3] or a[4:] != b[4:]:
                        raise ValueError(f"Not a central 7-mer substitution at AV row {line_number}")
                    transitions[(a, b)] = float(rate)
        return transitions


    if AV_CSV.exists():
        av_transitions = load_aggarwala_voight_csv(AV_CSV)
        av_product = analyze_transition_dict(av_transitions, "AV")
        av_comparisons = pd.concat(
            [
                pairwise_comparison(products["ERV"], av_product, "ERV", "AV"),
                pairwise_comparison(products["MAC10plus"], av_product, "MAC10plus", "AV"),
            ],
            ignore_index=True,
        )
        print("AV summary:")
        print(pd.DataFrame([av_product["summary"]]).round(6).to_string(index=False))
        print("\nCarlson--AV comparisons:")
        print(av_comparisons.round(6).to_string(index=False))
        av_comparisons.to_csv(OUTPUT_DIR / "carlson_vs_AV_common_support.csv", index=False)
    else:
        print("AV CSV not present: optional cross-table comparison skipped.")



    # ## 9. Five robustness controls for the AV--Carlson comparison
    #
    # The high AV--Carlson correlations are encouraging, but they should be tested against simpler explanations. The following analyses ask whether agreement survives:
    #
    # 1. separation of CpG-associated and non-CpG cycles;
    # 2. analysis of the four triangle types (`ACG`, `ACT`, `AGT`, `CGT`) separately;
    # 3. removal of the mean affinity of each triangle type (and, more stringently, of each triangle-by-CpG stratum) in **both** datasets;
    # 4. assessment of numerical agreement using OLS slope, intercept, RMSE and Lin's concordance correlation coefficient (CCC), not correlation alone;
    # 5. reverse-complement context-block bootstrap confidence intervals.
    #
    # These are sensitivity analyses. The raw-rate analysis remains primary: residualization changes the estimand and is used here only to test whether context-specific circulation agreement remains after removing coarse mutation-class structure.


    # ### 9.1 Construct common, reverse-complement-independent cycle tables

    if not AV_CSV.exists():
        raise FileNotFoundError(
            "Section 9 requires ng-Copy1.3511-tab8.csv in the repository root data/ directory. "
            "Add it, then rerun Sections 8 and 9."
        )

    if "av_product" not in globals():
        av_transitions = load_aggarwala_voight_csv(AV_CSV)
        av_product = analyze_transition_dict(av_transitions, "AV")


    def common_cycle_table(carlson_label: str) -> pd.DataFrame:
        value_c = f"affinity_{carlson_label}"
        merged = products[carlson_label]["cycles"].merge(
            av_product["cycles"], on=["context", "triplet"]
        )
        merged = deduplicate_cycles(merged).dropna(
            subset=["affinity_AV", value_c]
        ).reset_index(drop=True)
        merged["cpg_state"] = [
            any(state_has_cpg(context, base) for base in triplet)
            for context, triplet in zip(merged["context"], merged["triplet"])
        ]
        merged["cpg_transition_pair"] = [
            (
                (context[3] == "G" and "C" in triplet and "T" in triplet)
                or (context[2] == "C" and "G" in triplet and "A" in triplet)
            )
            for context, triplet in zip(merged["context"], merged["triplet"])
        ]
        merged["rc_context_block"] = [
            min(context, rc_flank(context)) for context in merged["context"]
        ]
        return merged


    cycle_comparisons = {
        label: common_cycle_table(label) for label in ("ERV", "MAC10plus")
    }

    for label, table in cycle_comparisons.items():
        print(
            f"{label} vs AV: {len(table):,} independent cycles, "
            f"{table['rc_context_block'].nunique():,} RC-context blocks"
        )



    # ### 9.2 Controls 1 and 2: CpG strata and triangle-specific agreement
    #
    # The CpG definition matches the state-based definition used above: at least one of the three central states forms a CpG overlapping the mutable base. Correlations are then calculated independently within the CpG strata and within each of the four triangles.

    def correlation_row(frame, x_column, y_column, **labels):
        stats = correlation_stats(frame[x_column], frame[y_column])
        return {**labels, **stats}


    cpg_rows = []
    triangle_rows = []
    for carlson_label, table in cycle_comparisons.items():
        y_column = f"affinity_{carlson_label}"
        comparison = f"{carlson_label}_vs_AV"

        for cpg_value, stratum in ((False, "non_CpG"), (True, "CpG")):
            subset = table[table["cpg_state"] == cpg_value]
            cpg_rows.append(
                correlation_row(
                    subset, "affinity_AV", y_column,
                    comparison=comparison, stratum=stratum,
                )
            )

        for triplet, subset in table.groupby("triplet", sort=True):
            triangle_rows.append(
                correlation_row(
                    subset, "affinity_AV", y_column,
                    comparison=comparison, triplet=triplet,
                )
            )

    cpg_stratified = pd.DataFrame(cpg_rows)
    triangle_stratified = pd.DataFrame(triangle_rows)

    print("CpG-stratified signed cycle affinities")
    print(cpg_stratified.round(6).to_string(index=False))
    print("\nTriangle-specific signed cycle affinities")
    print(triangle_stratified.round(6).to_string(index=False))

    cpg_stratified.to_csv(
        OUTPUT_DIR / "carlson_AV_cpg_stratified_correlations.csv", index=False
    )
    triangle_stratified.to_csv(
        OUTPUT_DIR / "carlson_AV_triangle_correlations.csv", index=False
    )



    # ### 9.3 Control 3: within-triangle residual agreement
    #
    # For each dataset separately, the appropriate group mean is subtracted from every signed affinity. The first analysis removes the four triangle means. The second also removes separate means for CpG and non-CpG cycles within each triangle. A remaining positive correlation reflects context-specific agreement rather than only global triangle or CpG offsets.

    residual_rows = []
    residual_cycle_tables = {}

    for carlson_label, table in cycle_comparisons.items():
        y_column = f"affinity_{carlson_label}"
        comparison = f"{carlson_label}_vs_AV"
        work = table.copy()

        for analysis, group_columns in (
            ("within_triplet", ["triplet"]),
            ("within_triplet_and_CpG", ["triplet", "cpg_state"]),
        ):
            x_residual = f"AV_residual_{analysis}"
            y_residual = f"{carlson_label}_residual_{analysis}"
            work[x_residual] = (
                work["affinity_AV"]
                - work.groupby(group_columns)["affinity_AV"].transform("mean")
            )
            work[y_residual] = (
                work[y_column]
                - work.groupby(group_columns)[y_column].transform("mean")
            )
            residual_rows.append(
                correlation_row(
                    work, x_residual, y_residual,
                    comparison=comparison, residualization=analysis,
                )
            )

        residual_cycle_tables[carlson_label] = work

    residual_correlations = pd.DataFrame(residual_rows)
    print(residual_correlations.round(6).to_string(index=False))
    residual_correlations.to_csv(
        OUTPUT_DIR / "carlson_AV_residual_correlations.csv", index=False
    )



    # ### 9.4 Control 4: calibration and concordance
    #
    # Pearson correlation measures shared pattern but not equality. Here the OLS regression is explicitly *Carlson on AV*. A slope of one and intercept zero indicate equal scale and location. Lin's CCC additionally penalizes both scale and mean disagreement. Hodge curl power is included because it is more stable than the curl fraction.

    def lin_ccc(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        covariance = np.cov(x, y, ddof=1)[0, 1]
        return float(
            2.0 * covariance
            / (x.var(ddof=1) + y.var(ddof=1) + (x.mean() - y.mean()) ** 2)
        )


    def calibration_row(x, y, **labels):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        slope, intercept = np.polyfit(x, y, 1)
        return {
            **labels,
            "n": len(x),
            "pearson_r": float(pearsonr(x, y).statistic),
            "ols_slope_Carlson_on_AV": float(slope),
            "ols_intercept": float(intercept),
            "lin_CCC": lin_ccc(x, y),
            "RMSE": float(np.sqrt(np.mean((y - x) ** 2))),
            "MAE": float(np.mean(np.abs(y - x))),
            "sd_ratio_Carlson_to_AV": float(y.std(ddof=1) / x.std(ddof=1)),
        }


    calibration_rows = []
    for carlson_label, cycles in cycle_comparisons.items():
        calibration_rows.append(
            calibration_row(
                cycles["affinity_AV"], cycles[f"affinity_{carlson_label}"],
                comparison=f"{carlson_label}_vs_AV",
                quantity="signed_cycle_affinity",
            )
        )

        hodge_common = deduplicate_contexts(
            products[carlson_label]["hodge"].merge(av_product["hodge"], on="context")
        )
        calibration_rows.append(
            calibration_row(
                hodge_common["curl_power_AV"],
                hodge_common[f"curl_power_{carlson_label}"],
                comparison=f"{carlson_label}_vs_AV",
                quantity="hodge_curl_power",
            )
        )

    calibration_summary = pd.DataFrame(calibration_rows)
    print(calibration_summary.round(6).to_string(index=False))
    calibration_summary.to_csv(
        OUTPUT_DIR / "carlson_AV_calibration_and_CCC.csv", index=False
    )



    # ### 9.5 Control 5: reverse-complement context-block bootstrap
    #
    # Cycles sharing a flank also share mutation-field edges and are not independent. The bootstrap therefore resamples reverse-complement context orbits, retaining all cycles in each selected block. Intervals below quantify context-block sampling variability; they do not propagate uncertainty in the original rate estimates.

    def rc_block_bootstrap_pearson(
        frame, x_column, y_column, n_boot=1000, seed=20261117
    ):
        work = frame[["rc_context_block", x_column, y_column]].dropna().copy()
        blocks, block_codes = np.unique(
            work["rc_context_block"].to_numpy(), return_inverse=True
        )
        x = work[x_column].to_numpy(float)
        y = work[y_column].to_numpy(float)
        n_blocks = len(blocks)

        # Per-block sufficient statistics make the block bootstrap fast and exact.
        block_stats = np.zeros((n_blocks, 6), dtype=float)
        np.add.at(block_stats[:, 0], block_codes, 1.0)
        np.add.at(block_stats[:, 1], block_codes, x)
        np.add.at(block_stats[:, 2], block_codes, y)
        np.add.at(block_stats[:, 3], block_codes, x * x)
        np.add.at(block_stats[:, 4], block_codes, y * y)
        np.add.at(block_stats[:, 5], block_codes, x * y)

        rng = np.random.default_rng(seed)
        bootstrap_r = np.empty(n_boot, dtype=float)
        probabilities = np.full(n_blocks, 1.0 / n_blocks)
        for replicate in range(n_boot):
            weights = rng.multinomial(n_blocks, probabilities)
            n, sx, sy, sxx, syy, sxy = weights @ block_stats
            covariance_numerator = sxy - sx * sy / n
            variance_x = sxx - sx * sx / n
            variance_y = syy - sy * sy / n
            bootstrap_r[replicate] = covariance_numerator / np.sqrt(
                variance_x * variance_y
            )

        observed = float(pearsonr(x, y).statistic)
        low, high = np.quantile(bootstrap_r, [0.025, 0.975])
        return {
            "n_cycles": len(work),
            "n_rc_context_blocks": n_blocks,
            "pearson_r": observed,
            "bootstrap_mean_r": float(np.mean(bootstrap_r)),
            "bootstrap_se": float(np.std(bootstrap_r, ddof=1)),
            "ci95_low": float(low),
            "ci95_high": float(high),
            "n_boot": n_boot,
        }


    bootstrap_rows = []
    for comparison_index, (carlson_label, table) in enumerate(cycle_comparisons.items()):
        y_column = f"affinity_{carlson_label}"
        for stratum_index, (stratum, subset) in enumerate(
            (
                ("all", table),
                ("non_CpG", table[~table["cpg_state"]]),
                ("CpG", table[table["cpg_state"]]),
            )
        ):
            result = rc_block_bootstrap_pearson(
                subset, "affinity_AV", y_column,
                n_boot=1000,
                seed=20261117 + 10 * comparison_index + stratum_index,
            )
            bootstrap_rows.append(
                {
                    "comparison": f"{carlson_label}_vs_AV",
                    "stratum": stratum,
                    **result,
                }
            )

    bootstrap_summary = pd.DataFrame(bootstrap_rows)
    print(bootstrap_summary.round(6).to_string(index=False))
    bootstrap_summary.to_csv(
        OUTPUT_DIR / "carlson_AV_RC_block_bootstrap.csv", index=False
    )



    # ### 9.6 Summary figure for the five controls

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # A: CpG-stratified correlations
    cpg_plot = cpg_stratified.copy()
    comparisons = ["ERV_vs_AV", "MAC10plus_vs_AV"]
    strata = ["non_CpG", "CpG"]
    x = np.arange(len(strata))
    width = 0.36
    for offset, comparison in zip((-width / 2, width / 2), comparisons):
        values = [
            cpg_plot.loc[
                (cpg_plot["comparison"] == comparison)
                & (cpg_plot["stratum"] == stratum),
                "pearson_r",
            ].iloc[0]
            for stratum in strata
        ]
        axes[0, 0].bar(x + offset, values, width, label=comparison.replace("_vs_AV", ""))
    axes[0, 0].set_xticks(x, ["non-CpG", "CpG"])
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set(ylabel="Pearson r", title="A  CpG-stratified cycle agreement")
    axes[0, 0].legend(frameon=False)

    # B: triangle-specific correlations
    triplets = sorted(triangle_stratified["triplet"].unique())
    x = np.arange(len(triplets))
    for offset, comparison in zip((-width / 2, width / 2), comparisons):
        values = [
            triangle_stratified.loc[
                (triangle_stratified["comparison"] == comparison)
                & (triangle_stratified["triplet"] == triplet),
                "pearson_r",
            ].iloc[0]
            for triplet in triplets
        ]
        axes[0, 1].bar(x + offset, values, width, label=comparison.replace("_vs_AV", ""))
    axes[0, 1].set_xticks(x, triplets)
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].set(ylabel="Pearson r", title="B  Triangle-specific agreement")
    axes[0, 1].legend(frameon=False)

    # C: strongest residual control, shown for ERV
    residual_table = residual_cycle_tables["ERV"]
    x_res = residual_table["AV_residual_within_triplet_and_CpG"]
    y_res = residual_table["ERV_residual_within_triplet_and_CpG"]
    hb = axes[1, 0].hexbin(x_res, y_res, gridsize=55, mincnt=1, cmap="viridis")
    limit = np.nanmax(np.abs(np.concatenate([x_res.to_numpy(), y_res.to_numpy()])))
    axes[1, 0].plot([-limit, limit], [-limit, limit], "k--", lw=0.8)
    residual_r = pearsonr(x_res, y_res).statistic
    axes[1, 0].set(
        xlabel="AV residual affinity", ylabel="ERV residual affinity",
        title=f"C  Within triangle × CpG residuals (r={residual_r:.3f})",
    )
    fig.colorbar(hb, ax=axes[1, 0], label="cycle count")

    # D: block-bootstrap confidence intervals
    boot_plot = bootstrap_summary.copy()
    positions = np.arange(len(boot_plot))
    colors = ["tab:blue" if x.startswith("ERV") else "tab:orange" for x in boot_plot["comparison"]]
    for position, (_, row), color in zip(positions, boot_plot.iterrows(), colors):
        axes[1, 1].errorbar(
            position,
            row["pearson_r"],
            yerr=[
                [row["pearson_r"] - row["ci95_low"]],
                [row["ci95_high"] - row["pearson_r"]],
            ],
            fmt="o", color=color, ecolor=color, elinewidth=2, capsize=4,
        )
    axes[1, 1].set_xticks(
        positions,
        [f"{c.replace('_vs_AV', '')}\n{s}" for c, s in zip(boot_plot["comparison"], boot_plot["stratum"])],
        rotation=25,
        ha="right",
    )
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set(ylabel="Pearson r (95% block-bootstrap CI)", title="D  RC-context block bootstrap")

    fig.suptitle("AV--Carlson cycle-affinity robustness controls", fontsize=14)
    fig.tight_layout()
    controls_figure_path = OUTPUT_DIR / "carlson_AV_robustness_controls.png"
    fig.savefig(controls_figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved and displayed:", controls_figure_path)
    print("Saved figure:", controls_figure_path)



    # ### How to interpret these controls
    #
    # - High correlations in both CpG strata show that agreement is not confined to the strongest mutational mechanism.
    # - Consistently positive correlations across all four triangles exclude a result driven only by one set of central-base substitutions.
    # - The within-triangle and within-triangle-by-CpG residual correlations are the strictest tests of context-specific circulation agreement.
    # - Pearson $r$ can remain high when scales differ; slope, CCC and RMSE distinguish shared pattern from numerical equality.
    # - Narrow block-bootstrap intervals establish robustness across sequence-context blocks, but are not uncertainty intervals for the underlying Carlson or AV rate estimators.


    # ## Interpretation guardrails
    #
    # 1. **What is established by this notebook.** Carlson independently contains a large non-gradient component; the result is stable to Carlson's masking analysis and is strongly rank-concordant between ERV and MAC10+ spectra.
    # 2. **What the missing 7-mer does.** The absent `AT_CG / CGTATCG` row is excluded. It removes only 4 of 16,384 triangle/context combinations and 2 of 4,096 complete Hodge contexts in the ERV analysis, so imputation is unnecessary.
    # 3. **What should not be claimed.** Carlson variants are proxies for germline mutation rates, not a direct de novo probability table. Agreement across frequency strata is informative, but differences between ERV and MAC10+ cannot by themselves be attributed uniquely to selection, biased gene conversion, demography or ascertainment.
    # 4. **Why no mutation-class centering is used.** Class-specific normalization would remove a biologically meaningful part of the circulation and changes the estimand. If desired, a residual-context sensitivity analysis must be applied symmetrically to every dataset being compared; it should not replace the raw-rate primary analysis.

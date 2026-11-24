"""Selected original helpers from Jonsson_DNM_cycle_analysis.ipynb, supplied by user."""
from __future__ import annotations

import gzip

import itertools

import json

import math

import re

import shutil

import tarfile

import warnings

import zipfile

from collections import defaultdict

from pathlib import Path

import numpy as np

import pandas as pd

from scipy.optimize import minimize

from scipy.special import logsumexp

from scipy.stats import chi2, norm, pearsonr, spearmanr

BASES = tuple("ACGT")

COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}

UNDIRECTED_EDGES = tuple(itertools.combinations(BASES, 2))

TRIPLETS = tuple(itertools.combinations(BASES, 3))

DIRECTED_EDGES = tuple((a, b) for a in BASES for b in BASES if a != b)

TYPE_TO_MUTATIONS = {
    "AT_CG": (("A", "C"), ("T", "G")),
    "AT_GC": (("A", "G"), ("T", "C")),
    "AT_TA": (("A", "T"), ("T", "A")),
    "GC_AT": (("C", "T"), ("G", "A")),
    "GC_CG": (("C", "G"), ("G", "C")),
    "GC_TA": (("C", "A"), ("G", "T")),
}

MOTIF_RE = re.compile(r"^([ACGT]{7})\(([ACGT]{7})\)$")

def revcomp(sequence: str) -> str:
    return "".join(COMP[base] for base in sequence[::-1])

def rc_flank(context: str) -> str:
    return revcomp(context)

def mutate_center(sequence: str, alt: str) -> str:
    return sequence[:3] + alt + sequence[4:]

def state_has_cpg(context: str, base: str) -> bool:
    return context[2] + base == "CG" or base + context[3] == "CG"

COLUMN_ALIASES = {
    "chrom": {"chrom", "chromosome", "chr", "contig", "chromosome_name"},
    "pos": {"pos", "position", "bp", "coordinate", "start", "baseposition"},
    "ref": {"ref", "reference", "referenceallele", "refallele", "allele0"},
    "alt": {"alt", "alternative", "alternate", "alternativeallele", "altallele", "allele1"},
    "proband": {"proband", "probandid", "sample", "sampleid", "individual", "individualid"},
}

def _count_lookup(counts: pd.DataFrame) -> dict[tuple[str, str, str], int]:
    return {
        (row.context, row.source, row.target): int(row.count)
        for row in counts.itertuples(index=False)
    }

def build_dnm_cycles(counts: pd.DataFrame) -> pd.DataFrame:
    lookup = _count_lookup(counts)
    rows = []
    contexts = sorted(counts["context"].unique())
    for context in contexts:
        for a, b, c in TRIPLETS:
            forward_edges = ((a, b), (b, c), (c, a))
            reverse_edges = ((b, a), (c, b), (a, c))
            forward_counts = [lookup[(context, x, y)] for x, y in forward_edges]
            reverse_counts = [lookup[(context, x, y)] for x, y in reverse_edges]
            complete = min(forward_counts + reverse_counts) > 0
            affinity = (
                float(np.log(np.prod(forward_counts) / np.prod(reverse_counts)))
                if complete else np.nan
            )
            forward_product = int(np.prod(forward_counts, dtype=np.int64))
            reverse_product = int(np.prod(reverse_counts, dtype=np.int64))
            rows.append(
                {
                    "context": context,
                    "triplet": a + b + c,
                    "cpg_state": any(state_has_cpg(context, base) for base in (a, b, c)),
                    "complete_six_directions": complete,
                    "min_direction_count": min(forward_counts + reverse_counts),
                    "total_six_counts": sum(forward_counts + reverse_counts),
                    "forward_counts": ",".join(map(str, forward_counts)),
                    "reverse_counts": ",".join(map(str, reverse_counts)),
                    "forward_product": forward_product,
                    "reverse_product": reverse_product,
                    "product_difference": forward_product - reverse_product,
                    "affinity_DNM": affinity,
                }
            )
    return pd.DataFrame(rows)

def parse_carlson_motif(value: str) -> tuple[str, str]:
    match = MOTIF_RE.match(str(value).strip())
    if match is None:
        raise ValueError(f"Cannot parse Carlson motif {value!r}")
    motif, motif_rc = match.groups()
    if revcomp(motif) != motif_rc:
        raise ValueError(f"Invalid reverse-complement motif pair {value!r}")
    return motif, motif_rc

def load_carlson_transitions(
    path: str | Path, rate_column: str, sheet_name: str = "7-mers"
) -> dict[tuple[str, str], float]:
    frame = pd.read_excel(path, sheet_name=sheet_name)
    transitions = {}
    for row in frame.itertuples(index=False):
        rate = float(getattr(row, rate_column))
        if not np.isfinite(rate) or rate <= 0:
            continue
        motif, motif_rc = parse_carlson_motif(row.Motif)
        (ref1, alt1), (ref2, alt2) = TYPE_TO_MUTATIONS[row.Type]
        if motif[3] != ref1 or motif_rc[3] != ref2:
            raise ValueError(f"Carlson center mismatch for {row.Type}, {row.Motif}")
        transitions[(motif, mutate_center(motif, alt1))] = rate
        transitions[(motif_rc, mutate_center(motif_rc, alt2))] = rate
    return transitions

def load_av_transitions(path: str | Path) -> dict[tuple[str, str], float]:
    transitions = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if "Reference-sequences" in line or not line.strip():
                continue
            fields = line.rstrip("\n").split(";")
            if len(fields) != 7:
                raise ValueError(f"Unexpected AV row {line_number}: {len(fields)} fields")
            source, target, african, asian, european, source_rc, target_rc = fields
            rate = float(np.mean([float(african), float(asian), float(european)]))
            for a, b in ((source, target), (source_rc, target_rc)):
                transitions[(a, b)] = rate
    return transitions

def transitions_by_context(transitions: dict[tuple[str, str], float]):
    result = defaultdict(dict)
    for (source, target), rate in transitions.items():
        if len(source) != 7 or len(target) != 7:
            continue
        if source[:3] != target[:3] or source[4:] != target[4:]:
            continue
        context = source[:3] + source[4:]
        result[context][(source[3], target[3])] = float(rate)
    return result

def build_reference_cycles(
    transitions: dict[tuple[str, str], float], label: str
) -> pd.DataFrame:
    rates = transitions_by_context(transitions)
    rows = []
    for context in sorted(rates):
        local = rates[context]
        for a, b, c in TRIPLETS:
            forward = [local.get(edge, np.nan) for edge in ((a, b), (b, c), (c, a))]
            reverse = [local.get(edge, np.nan) for edge in ((b, a), (c, b), (a, c))]
            valid = np.all(np.isfinite(forward + reverse)) and min(forward + reverse) > 0
            affinity = float(np.log(np.prod(forward) / np.prod(reverse))) if valid else np.nan
            rows.append(
                {"context": context, "triplet": a + b + c, f"affinity_{label}": affinity}
            )
    return pd.DataFrame(rows)

def reference_predictors(
    transitions: dict[tuple[str, str], float], label: str
) -> pd.DataFrame:
    rates = transitions_by_context(transitions)
    incidence = np.zeros((len(UNDIRECTED_EDGES), len(BASES)))
    for row, (a, b) in enumerate(UNDIRECTED_EDGES):
        incidence[row, BASES.index(a)] = -1.0
        incidence[row, BASES.index(b)] = 1.0
    reduced = incidence[:, 1:]

    rows = []
    for context, local in rates.items():
        if not all(edge in local and local[edge] > 0 for edge in DIRECTED_EDGES):
            continue
        phi = np.asarray(
            [np.log(local[(a, b)] / local[(b, a)]) for a, b in UNDIRECTED_EDGES],
            dtype=float,
        )
        gradient = reduced @ np.linalg.lstsq(reduced, phi, rcond=None)[0]
        curl = phi - gradient
        phi_map = dict(zip(UNDIRECTED_EDGES, phi))
        grad_map = dict(zip(UNDIRECTED_EDGES, gradient))
        curl_map = dict(zip(UNDIRECTED_EDGES, curl))
        for source, target in DIRECTED_EDGES:
            edge = (min(source, target), max(source, target))
            sign = 1.0 if source < target else -1.0
            symmetric = 0.5 * np.log(local[(source, target)] * local[(target, source)])
            rows.append(
                {
                    "context": context, "source": source, "target": target,
                    f"symmetric_{label}": float(symmetric),
                    f"gradient_{label}": float(sign * grad_map[edge]),
                    f"curl_{label}": float(sign * curl_map[edge]),
                    f"phi_{label}": float(sign * phi_map[edge]),
                }
            )
    return pd.DataFrame(rows)

def rc_block_bootstrap_correlation(
    frame: pd.DataFrame,
    x_column: str,
    y_column: str,
    n_boot: int = 1000,
    seed: int = 20261117,
) -> dict[str, float | int]:
    work = frame[["context", x_column, y_column]].dropna().copy()
    work["block"] = [min(value, rc_flank(value)) for value in work["context"]]
    blocks, codes = np.unique(work["block"], return_inverse=True)
    x = work[x_column].to_numpy(float)
    y = work[y_column].to_numpy(float)
    stats = np.zeros((len(blocks), 6), float)
    np.add.at(stats[:, 0], codes, 1.0)
    np.add.at(stats[:, 1], codes, x)
    np.add.at(stats[:, 2], codes, y)
    np.add.at(stats[:, 3], codes, x * x)
    np.add.at(stats[:, 4], codes, y * y)
    np.add.at(stats[:, 5], codes, x * y)
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    probabilities = np.full(len(blocks), 1 / len(blocks))
    for index in range(n_boot):
        weights = rng.multinomial(len(blocks), probabilities)
        n, sx, sy, sxx, syy, sxy = weights @ stats
        values[index] = (sxy - sx * sy / n) / np.sqrt(
            (sxx - sx * sx / n) * (syy - sy * sy / n)
        )
    low, high = np.quantile(values, [0.025, 0.975])
    return {
        "n": len(work), "n_blocks": len(blocks),
        "pearson_r": float(pearsonr(x, y).statistic),
        "ci95_low": float(low), "ci95_high": float(high),
        "bootstrap_se": float(values.std(ddof=1)), "n_boot": n_boot,
    }

def _conditional_loglik_gradient(theta, x, y):
    eta = np.einsum("gkp,p->gk", x, theta)
    log_denom = logsumexp(eta, axis=1)
    totals = y.sum(axis=1)
    loglik = float(np.sum(y * eta) - np.sum(totals * log_denom))
    probabilities = np.exp(eta - log_denom[:, None])
    residual = totals[:, None] * probabilities - y
    gradient = np.einsum("gkp,gk->p", x, residual)
    return -loglik, gradient

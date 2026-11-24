from __future__ import annotations

from pathlib import Path

BASE = Path(__file__).resolve().parent
JONSSON_INPUT = (BASE / "../data/41586_2017_BFnature24018_MOESM2_ESM.zip")
HG38_2BIT = (BASE / "../data/hg38.2bit")
AV_CSV = (BASE / "../data/ng-Copy1.3511-tab8.csv")
CARLSON_XLSX = (BASE / "../data/41467_2018_5936_MOESM3_ESM.xlsx")

OUTPUT_DIR = (BASE / "../data/jonsson_dnm_cycle_outputs")
EXTRACT_DIR = OUTPUT_DIR / "jonsson_archive_extracted"
CONTEXT_CACHE = OUTPUT_DIR / "jonsson_filtered_hg38_contexts.csv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUTO_DOWNLOAD_HG38 = False
HG38_2BIT_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit"

# Example: {"chrom": "Chromosome", "pos": "Position", "ref": "REF",
#           "alt": "ALT", "proband": "Proband_ID"}
COLUMN_MAP = {}
EXPLICIT_DISCORDANCE_COLUMNS = []

# Keep True for an exact replication. If an assertion fails, inspect the audit
# table instead of weakening the check silently.
STRICT_MICHAEL_CHECKPOINTS = True
BOOTSTRAP_REPS = 1000


import py2bit

print("Jónsson input:", JONSSON_INPUT)
print("hg38 reference:", HG38_2BIT)
print("AV table:", AV_CSV)
print("Carlson table:", CARLSON_XLSX)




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


def normalize_column_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" else open(
        path, "rt", encoding="utf-8", errors="replace"
    )


def _safe_destination(root: Path, member_name: str) -> Path:
    destination = (root / member_name).resolve()
    if root.resolve() not in destination.parents and destination != root.resolve():
        raise ValueError(f"Unsafe archive member path: {member_name}")
    return destination


def extract_nested_archives(archive: str | Path, destination: str | Path) -> list[Path]:
    """Extract ZIP/tar archives recursively and return tabular candidate files."""
    archive = Path(archive)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    queue = [archive]
    visited = set()
    while queue:
        current = queue.pop(0)
        key = current.resolve()
        if key in visited:
            continue
        visited.add(key)
        lower = current.name.lower()

        if lower.endswith(".zip"):
            with zipfile.ZipFile(current) as handle:
                for member in handle.infolist():
                    target = _safe_destination(destination, member.filename)
                    if member.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with handle.open(member) as source, open(target, "wb") as sink:
                        shutil.copyfileobj(source, sink)
                    queue.append(target)
        elif lower.endswith((".tar.gz", ".tgz", ".tar")):
            mode = "r:gz" if lower.endswith((".tar.gz", ".tgz")) else "r:"
            with tarfile.open(current, mode) as handle:
                for member in handle.getmembers():
                    _safe_destination(destination, member.name)
                try:
                    handle.extractall(destination, filter="data")
                except TypeError:  # Python versions predating tar extraction filters
                    handle.extractall(destination)
                for member in handle.getmembers():
                    if member.isfile():
                        queue.append(destination / member.name)

    allowed = (".vcf", ".vcf.gz", ".tsv", ".tsv.gz", ".txt", ".txt.gz", ".csv", ".csv.gz")
    return sorted(
        path for path in destination.rglob("*")
        if path.is_file() and path.name.lower().endswith(allowed)
    )


def read_vcf(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    header = None
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith("#CHROM"):
                header = line.rstrip("\n").lstrip("#").split("\t")
                break
    if header is None:
        raise ValueError(f"VCF header not found in {path}")
    frame = pd.read_csv(
        path, sep="\t", comment="#", names=header, dtype=str, compression="infer"
    )

    # Jónsson Supplementary Table 4 is a collection of one-sample VCFs.
    # Preserve the proband identifier and expose D/SS from FORMAT, because
    # D=Discordant identifies exactly the 279 calls removed in the report.
    sample_columns = [column for column in header[9:] if column in frame.columns]
    if sample_columns:
        sample_column = sample_columns[0]
        frame["proband"] = sample_column
        format_records = []
        for fmt, sample in zip(frame["FORMAT"].fillna(""), frame[sample_column].fillna("")):
            values = dict(zip(str(fmt).split(":"), str(sample).split(":")))
            format_records.append(
                {
                    "discordance_D": values.get("D", ""),
                    "discordance_SS": values.get("SS", ""),
                }
            )
        frame = pd.concat([frame, pd.DataFrame(format_records, index=frame.index)], axis=1)
        frame = frame.drop(columns=sample_columns)

    if "INFO" in frame:
        info_records = []
        for text in frame["INFO"].fillna(""):
            record = {}
            for item in str(text).split(";"):
                if not item or item == ".":
                    continue
                if "=" in item:
                    key, value = item.split("=", 1)
                    record[f"INFO_{key}"] = value
                else:
                    record[f"INFO_{item}"] = True
            info_records.append(record)
        info = pd.DataFrame(info_records, index=frame.index)
        frame = pd.concat([frame, info], axis=1)
    return frame


def read_tabular_candidate(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.name.lower().endswith((".vcf", ".vcf.gz")):
        return read_vcf(path)
    return pd.read_csv(
        path, sep=None, engine="python", dtype=str, compression="infer", comment="#"
    )


COLUMN_ALIASES = {
    "chrom": {"chrom", "chromosome", "chr", "contig", "chromosome_name"},
    "pos": {"pos", "position", "bp", "coordinate", "start", "baseposition"},
    "ref": {"ref", "reference", "referenceallele", "refallele", "allele0"},
    "alt": {"alt", "alternative", "alternate", "alternativeallele", "altallele", "allele1"},
    "proband": {"proband", "probandid", "sample", "sampleid", "individual", "individualid"},
}


def resolve_column(frame: pd.DataFrame, role: str, explicit: str | None = None) -> str | None:
    if explicit is not None:
        if explicit not in frame.columns:
            raise KeyError(f"Configured {role} column {explicit!r} is absent")
        return explicit
    normalized = {normalize_column_name(column): column for column in frame.columns}
    aliases = {normalize_column_name(x) for x in COLUMN_ALIASES[role]}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    for norm, original in normalized.items():
        if any(alias in norm for alias in aliases if len(alias) >= 4):
            return original
    return None


def choose_dnm_candidate(
    candidates: list[str | Path],
    column_map: dict[str, str] | None = None,
    expected_rows: int = 108_778,
) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """Choose the candidate closest to the expected row count with allele columns."""
    column_map = column_map or {}
    diagnostics = []
    viable = []
    for candidate in map(Path, candidates):
        try:
            frame = read_tabular_candidate(candidate)
            resolved = {
                role: resolve_column(frame, role, column_map.get(role))
                for role in ("chrom", "pos", "ref", "alt")
            }
            ok = all(resolved.values())
            diagnostics.append(
                {
                    "file": str(candidate), "rows": len(frame), "columns": len(frame.columns),
                    "has_required_columns": ok, **resolved,
                }
            )
            if ok and len(frame) > 1_000:
                viable.append((abs(len(frame) - expected_rows), candidate, frame))
        except Exception as error:
            diagnostics.append(
                {"file": str(candidate), "rows": np.nan, "columns": np.nan,
                 "has_required_columns": False, "error": repr(error)}
            )
    diagnostics_frame = pd.DataFrame(diagnostics)
    if not viable:
        raise ValueError(
            "No tabular file with chromosome, position, REF and ALT columns was found. "
            "Inspect candidate_diagnostics and set COLUMN_MAP explicitly."
        )
    _, selected, frame = min(viable, key=lambda item: item[0])
    return selected, frame, diagnostics_frame


def standardize_dnm_table(
    frame: pd.DataFrame, column_map: dict[str, str] | None = None
) -> pd.DataFrame:
    column_map = column_map or {}
    mapping = {
        role: resolve_column(frame, role, column_map.get(role))
        for role in ("chrom", "pos", "ref", "alt", "proband")
    }
    if any(mapping[role] is None for role in ("chrom", "pos", "ref", "alt")):
        raise ValueError(f"Could not resolve required columns: {mapping}")
    out = frame.copy()
    out["_chrom"] = out[mapping["chrom"]].astype(str).str.replace(r"^chr", "", regex=True)
    out["_pos"] = pd.to_numeric(out[mapping["pos"]], errors="coerce")
    out["_ref"] = out[mapping["ref"]].astype(str).str.upper()
    out["_alt"] = out[mapping["alt"]].astype(str).str.upper()
    out["_proband"] = (
        out[mapping["proband"]].astype(str)
        if mapping["proband"] is not None
        else pd.Series([f"row_{i}" for i in range(len(out))], index=out.index)
    )
    return out


def discordance_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    name_pattern = re.compile(r"three|third|transmi|segreg|consistent|discord|monozy|twin|(^|_)mz($|_)")
    rows = []
    for column in frame.columns:
        if name_pattern.search(str(column).lower()):
            values = frame[column].fillna("<NA>").astype(str).value_counts().head(12)
            rows.append(
                {
                    "column": column,
                    "n_unique": frame[column].nunique(dropna=False),
                    "top_values": json.dumps(values.to_dict(), ensure_ascii=False),
                }
            )
    return pd.DataFrame(rows)


def detect_discordant_rows(
    frame: pd.DataFrame, explicit_columns: list[str] | None = None
) -> tuple[pd.Series, list[str]]:
    explicit_columns = explicit_columns or []
    candidate_names = []
    name_pattern = re.compile(r"three|third|transmi|segreg|consistent|discord|monozy|twin|(^|_)mz($|_)")
    for column in frame.columns:
        if column in explicit_columns or name_pattern.search(str(column).lower()):
            candidate_names.append(column)

    bad = pd.Series(False, index=frame.index)
    used = []
    bad_token = re.compile(r"discord|inconsist|fail|mismatch", re.I)
    false_tokens = {"0", "false", "f", "no", "n"}
    true_tokens = {"1", "true", "t", "yes", "y"}
    missing_tokens = {"", ".", "na", "nan", "none", "<na>", "unknown", "missing"}

    for column in candidate_names:
        name = str(column).lower()
        values = frame[column].fillna("").astype(str).str.strip()
        lowered = values.str.lower()
        column_bad = values.str.contains(bad_token, na=False)
        if "discord" in name or "inconsist" in name or "fail" in name:
            column_bad |= lowered.isin(true_tokens)
        if "consistent" in name or "concord" in name:
            informative = ~lowered.isin(missing_tokens)
            column_bad |= informative & lowered.isin(false_tokens)
        if column_bad.any():
            bad |= column_bad
            used.append(column)
    return bad, used


def filter_jonsson_dnms(
    standardized: pd.DataFrame,
    explicit_discordance_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = [{"stage": "input", "n": len(standardized)}]
    snv = standardized[
        standardized["_pos"].notna()
        &
        standardized["_ref"].str.fullmatch("[ACGT]")
        & standardized["_alt"].str.fullmatch("[ACGT]")
        & (standardized["_ref"] != standardized["_alt"])
    ].copy()
    rows.append({"stage": "single_base_substitutions", "n": len(snv)})

    autosomes = {str(x) for x in range(1, 23)}
    snv = snv[snv["_chrom"].isin(autosomes)].copy()
    rows.append({"stage": "autosomal_SBS", "n": len(snv)})

    bad, used_columns = detect_discordant_rows(snv, explicit_discordance_columns)
    filtered = snv.loc[~bad].copy()
    rows.append({"stage": "after_discordance_filter", "n": len(filtered)})
    rows.append({"stage": "discordant_removed", "n": int(bad.sum())})

    duplicate_key = ["_proband", "_chrom", "_pos", "_ref", "_alt"]
    duplicates = filtered.duplicated(duplicate_key, keep=False)
    rows.append({"stage": "duplicate_rows", "n": int(duplicates.sum())})
    filtered = filtered.loc[~filtered.duplicated(duplicate_key)].copy()
    rows.append({"stage": "final_unique", "n": len(filtered)})
    audit = pd.DataFrame(rows)
    audit["discordance_columns_used"] = ", ".join(used_columns)
    return filtered, audit, discordance_diagnostics(snv)


def download_with_progress(url: str, destination: str | Path, chunk_size: int = 2**20) -> Path:
    from urllib.request import Request, urlopen

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request) as response, open(destination, "wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        copied = 0
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            output.write(chunk)
            copied += len(chunk)
            if total and copied % (100 * chunk_size) < chunk_size:
                print(f"Downloaded {copied / 2**20:.0f}/{total / 2**20:.0f} MiB")
    return destination


def extract_hg38_contexts(
    dnms: pd.DataFrame,
    two_bit_path: str | Path,
    cache_path: str | Path | None = None,
) -> pd.DataFrame:
    try:
        import py2bit
    except ImportError as error:
        raise ImportError("Install py2bit first: python -m pip install py2bit") from error

    cache_path = Path(cache_path) if cache_path is not None else None
    if cache_path is not None and cache_path.exists():
        cached = pd.read_csv(cache_path, dtype={"_chrom": str})
        if len(cached) == len(dnms):
            return cached
        warnings.warn("Context cache row count differs from the DNM table; rebuilding it.")

    genome = py2bit.open(str(two_bit_path))
    available = genome.chroms()
    records = []
    selected_columns = dnms[["_proband", "_chrom", "_pos", "_ref", "_alt"]]
    for proband, chrom_value_raw, position_raw, reference, alternative in selected_columns.itertuples(
        index=False, name=None
    ):
        chrom_value = str(chrom_value_raw)
        chrom = f"chr{chrom_value}" if f"chr{chrom_value}" in available else chrom_value
        position = int(position_raw)
        start, end = position - 4, position + 3
        sequence = ""
        if chrom in available and start >= 0 and end <= available[chrom]:
            sequence = genome.sequence(chrom, start, end).upper()
        records.append(
            {
                "_proband": proband,
                "_chrom": chrom_value,
                "_pos": position,
                "_ref": reference,
                "_alt": alternative,
                "sequence_7mer": sequence,
                "reference_matches": len(sequence) == 7 and sequence[3] == reference,
                "unambiguous_7mer": bool(re.fullmatch(r"[ACGT]{7}", sequence)),
            }
        )
    genome.close()
    contexts = pd.DataFrame(records)
    if cache_path is not None:
        contexts.to_csv(cache_path, index=False)
    return contexts


def build_dnm_count_table(contexts: pd.DataFrame) -> pd.DataFrame:
    valid = contexts[
        contexts["reference_matches"] & contexts["unambiguous_7mer"]
    ].copy()
    valid["context"] = valid["sequence_7mer"].str[:3] + valid["sequence_7mer"].str[4:]
    observed = (
        valid.groupby(["context", "_ref", "_alt"], observed=True)
        .size().rename("count").reset_index()
        .rename(columns={"_ref": "source", "_alt": "target"})
    )
    all_contexts = ["".join(x) for x in itertools.product(BASES, repeat=6)]
    full = pd.MultiIndex.from_product(
        [all_contexts, DIRECTED_EDGES], names=["context", "edge"]
    ).to_frame(index=False)
    full[["source", "target"]] = pd.DataFrame(full.pop("edge").tolist(), index=full.index)
    full = full.merge(observed, on=["context", "source", "target"], how="left")
    full["count"] = full["count"].fillna(0).astype(int)
    return full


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


def finite_correlation(x, y) -> dict[str, float | int]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return {"n": int(keep.sum()), "pearson_r": np.nan, "spearman_rho": np.nan}
    return {
        "n": int(keep.sum()),
        "pearson_r": float(pearsonr(x[keep], y[keep]).statistic),
        "spearman_rho": float(spearmanr(x[keep], y[keep]).statistic),
    }


def compare_complete_cycles(
    dnm_cycles: pd.DataFrame,
    reference_cycles: dict[str, pd.DataFrame],
    min_count_thresholds: tuple[int, ...] = (1, 2, 3, 5),
) -> pd.DataFrame:
    rows = []
    for label, reference in reference_cycles.items():
        merged = dnm_cycles.merge(reference, on=["context", "triplet"])
        ref_column = f"affinity_{label}"
        for threshold in min_count_thresholds:
            base = merged[
                (merged["min_direction_count"] >= threshold)
                & merged["affinity_DNM"].notna()
                & merged[ref_column].notna()
            ]
            for stratum, subset in (
                ("all", base),
                ("non_CpG", base[~base["cpg_state"]]),
                ("CpG", base[base["cpg_state"]]),
            ):
                rows.append(
                    {
                        "reference": label, "min_count": threshold, "stratum": stratum,
                        **finite_correlation(subset[ref_column], subset["affinity_DNM"]),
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


def bootstrap_complete_cycle_summary(
    dnm_cycles: pd.DataFrame,
    reference_cycles: dict[str, pd.DataFrame],
    n_boot: int = 1000,
) -> pd.DataFrame:
    rows = []
    for label_index, (label, reference) in enumerate(reference_cycles.items()):
        ref_column = f"affinity_{label}"
        merged = dnm_cycles.merge(reference, on=["context", "triplet"])
        merged = merged[
            merged["complete_six_directions"] & merged[ref_column].notna()
        ]
        for stratum_index, (stratum, subset) in enumerate(
            (("all", merged), ("non_CpG", merged[~merged["cpg_state"]]), ("CpG", merged[merged["cpg_state"]]))
        ):
            rows.append(
                {
                    "reference": label, "stratum": stratum,
                    **rc_block_bootstrap_correlation(
                        subset, ref_column, "affinity_DNM", n_boot=n_boot,
                        seed=20261117 + 10 * label_index + stratum_index,
                    ),
                }
            )
    return pd.DataFrame(rows)


def product_difference_summary(
    dnm_cycles: pd.DataFrame,
    reference_cycles: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows = []
    for label, reference in reference_cycles.items():
        ref_column = f"affinity_{label}"
        merged = dnm_cycles.merge(reference, on=["context", "triplet"])
        merged = merged[merged[ref_column].notna()].copy()
        merged["signed_sqrt_product_difference"] = np.sign(merged["product_difference"]) * np.sqrt(
            np.abs(merged["product_difference"])
        )
        informative = merged[merged["product_difference"] != 0]
        for stratum, subset in (
            ("all", informative),
            ("non_CpG", informative[~informative["cpg_state"]]),
            ("CpG", informative[informative["cpg_state"]]),
        ):
            aligned = np.sign(subset[ref_column]) == np.sign(subset["product_difference"])
            rows.append(
                {
                    "reference": label, "stratum": stratum,
                    "n_informative": len(subset),
                    "fraction_sign_aligned": float(aligned.mean()) if len(subset) else np.nan,
                    **finite_correlation(
                        subset[ref_column], subset["signed_sqrt_product_difference"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def prepare_conditional_choice_data(
    counts: pd.DataFrame,
    predictors: pd.DataFrame,
    label: str,
) -> dict:
    merged = counts.merge(predictors, on=["context", "source", "target"], how="inner")
    predictor_columns = [f"symmetric_{label}", f"gradient_{label}", f"curl_{label}"]
    merged = merged.dropna(subset=predictor_columns).copy()
    merged["group"] = merged["context"] + "|" + merged["source"]
    sizes = merged.groupby("group").size()
    valid_groups = sizes[sizes == 3].index
    merged = merged[merged["group"].isin(valid_groups)].copy()
    totals = merged.groupby("group")["count"].transform("sum")
    merged = merged[totals > 0].copy()

    scales = {}
    for column in predictor_columns:
        mean = float(merged[column].mean())
        std = float(merged[column].std(ddof=0))
        merged[column + "_z"] = (merged[column] - mean) / std
        scales[column] = {"mean": mean, "std": std}

    class_columns = []
    for source in BASES:
        targets = sorted(base for base in BASES if base != source)
        for target in targets[1:]:
            name = f"class_{source}>{target}"
            merged[name] = ((merged["source"] == source) & (merged["target"] == target)).astype(float)
            class_columns.append(name)

    feature_columns = class_columns + [column + "_z" for column in predictor_columns]
    merged = merged.sort_values(["group", "target"]).reset_index(drop=True)
    groups = list(merged.groupby("group", sort=False))
    if not all(len(group) == 3 for _, group in groups):
        raise ValueError("Conditional model requires exactly three alternatives per source group")
    y = np.stack([group["count"].to_numpy(float) for _, group in groups])
    x = np.stack([group[feature_columns].to_numpy(float) for _, group in groups])
    context_blocks = np.asarray(
        [min(group.iloc[0]["context"], rc_flank(group.iloc[0]["context"])) for _, group in groups]
    )
    return {
        "frame": merged, "y": y, "x": x,
        "feature_columns": feature_columns, "class_columns": class_columns,
        "scales": scales, "context_blocks": context_blocks,
        "n_groups": len(groups), "n_counts": int(y.sum()),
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


def fit_conditional_choice_model(prepared: dict, include_curl: bool = True) -> dict:
    full_features = prepared["feature_columns"]
    selected = [
        index for index, name in enumerate(full_features)
        if include_curl or not name.endswith("curl_" + full_features[-1].split("curl_")[-1])
    ]
    # The final feature is always curl_<label>_z; remove it in the reduced model.
    if not include_curl:
        selected = list(range(len(full_features) - 1))
    x = prepared["x"][:, :, selected]
    y = prepared["y"]
    features = [full_features[index] for index in selected]
    initial = np.zeros(len(features), float)
    result = minimize(
        lambda theta: _conditional_loglik_gradient(theta, x, y),
        initial, method="L-BFGS-B", jac=True,
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50},
    )
    theta = result.x
    eta = np.einsum("gkp,p->gk", x, theta)
    probabilities = np.exp(eta - logsumexp(eta, axis=1)[:, None])
    totals = y.sum(axis=1)
    hessian = np.zeros((len(theta), len(theta)), float)
    for group_index in range(len(y)):
        p = probabilities[group_index]
        covariance = np.diag(p) - np.outer(p, p)
        hessian += totals[group_index] * x[group_index].T @ covariance @ x[group_index]
    covariance_theta = np.linalg.pinv(hessian)
    standard_errors = np.sqrt(np.clip(np.diag(covariance_theta), 0, np.inf))
    loglik = -_conditional_loglik_gradient(theta, x, y)[0]
    coefficients = pd.DataFrame(
        {
            "feature": features,
            "coefficient": theta,
            "standard_error": standard_errors,
            "z": theta / standard_errors,
            "p_value": 2 * norm.sf(np.abs(theta / standard_errors)),
        }
    )
    return {
        "success": bool(result.success), "message": result.message,
        "loglik": float(loglik), "coefficients": coefficients,
        "n_groups": prepared["n_groups"], "n_counts": prepared["n_counts"],
    }


def conditional_curl_analysis(
    counts: pd.DataFrame,
    predictor_tables: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    summaries = []
    details = {}
    for label, predictors in predictor_tables.items():
        prepared = prepare_conditional_choice_data(counts, predictors, label)
        full = fit_conditional_choice_model(prepared, include_curl=True)
        reduced = fit_conditional_choice_model(prepared, include_curl=False)
        curl_row = full["coefficients"].iloc[-1]
        statistic = max(0.0, 2 * (full["loglik"] - reduced["loglik"]))
        summaries.append(
            {
                "reference": label,
                "n_source_context_groups": full["n_groups"],
                "n_DNM_counts": full["n_counts"],
                "converged_full": full["success"],
                "converged_no_curl": reduced["success"],
                "beta_curl_per_SD": float(curl_row["coefficient"]),
                "se_curl": float(curl_row["standard_error"]),
                "z_curl": float(curl_row["z"]),
                "p_wald_curl": float(curl_row["p_value"]),
                "LRT_curl": float(statistic),
                "p_LRT_curl": float(chi2.sf(statistic, 1)),
                "loglik_full": full["loglik"],
                "loglik_without_curl": reduced["loglik"],
            }
        )
        details[label] = {"prepared": prepared, "full": full, "reduced": reduced}
    return pd.DataFrame(summaries), details


if not JONSSON_INPUT.exists():
    raise FileNotFoundError(f"Required input not found: {JONSSON_INPUT}. See data/README.md.")

if JONSSON_INPUT.name.lower().endswith((".zip", ".tar.gz", ".tgz", ".tar")):
    candidates = extract_nested_archives(JONSSON_INPUT, EXTRACT_DIR)
else:
    candidates = [JONSSON_INPUT]

vcf_candidates = [
    Path(candidate) for candidate in candidates
    if Path(candidate).name.lower().endswith((".vcf", ".vcf.gz"))
]
if len(vcf_candidates) > 1:
    print(f"Reading and combining {len(vcf_candidates):,} proband VCF files ...")
    vcf_frames = [read_vcf(candidate) for candidate in vcf_candidates]
    raw_dnm = pd.concat(vcf_frames, ignore_index=True, sort=False)
    selected_file = f"combined collection of {len(vcf_candidates):,} VCFs"
    candidate_diagnostics = pd.DataFrame(
        {
            "file": [str(candidate) for candidate in vcf_candidates],
            "rows": [len(frame) for frame in vcf_frames],
            "columns": [len(frame.columns) for frame in vcf_frames],
            "has_required_columns": True,
        }
    )
else:
    selected_file, raw_dnm, candidate_diagnostics = choose_dnm_candidate(
        candidates, column_map=COLUMN_MAP, expected_rows=108_778
    )
print("Selected DNM table:", selected_file)
print("\nArchive candidates summary:")
if len(candidate_diagnostics) > 20:
    print(candidate_diagnostics.head(10).to_string(index=False))
    print(f"... {len(candidate_diagnostics) - 10:,} additional files; full audit is saved to CSV.")
else:
    print(candidate_diagnostics.to_string(index=False))

standardized_dnm = standardize_dnm_table(raw_dnm, COLUMN_MAP)
filtered_dnm, dnm_audit, discordance_columns = filter_jonsson_dnms(
    standardized_dnm, EXPLICIT_DISCORDANCE_COLUMNS
)
print("\nFiltering audit:")
print(dnm_audit.to_string(index=False))
print("\nPotential quality-check columns and values:")
print(discordance_columns.to_string(index=False) if len(discordance_columns) else "None detected")

checkpoint_expected = {
    "input": 108_778,
    "single_base_substitutions": 101_377,
    "autosomal_SBS": 98_858,
    "discordant_removed": 279,
    "final_unique": 98_579,
}
checkpoint_observed = dict(zip(dnm_audit["stage"], dnm_audit["n"]))
checkpoint_table = pd.DataFrame(
    [
        {"stage": stage, "expected": expected, "observed": checkpoint_observed.get(stage),
         "matches": checkpoint_observed.get(stage) == expected}
        for stage, expected in checkpoint_expected.items()
    ]
)
print("\nMichael-report checkpoints:")
print(checkpoint_table.to_string(index=False))

if STRICT_MICHAEL_CHECKPOINTS and not checkpoint_table["matches"].all():
    raise RuntimeError(
        "The Jónsson filtering checkpoints do not match Michael's report. "
        "Inspect candidate_diagnostics, COLUMN_MAP and the discordance-column diagnostics before continuing."
    )

candidate_diagnostics.to_csv(OUTPUT_DIR / "jonsson_candidate_files.csv", index=False)
dnm_audit.to_csv(OUTPUT_DIR / "jonsson_filtering_audit.csv", index=False)
discordance_columns.to_csv(OUTPUT_DIR / "jonsson_discordance_column_diagnostics.csv", index=False)


if not HG38_2BIT.exists():
    raise FileNotFoundError(f"Required input not found: {HG38_2BIT}. See data/README.md.")

dnm_contexts = extract_hg38_contexts(filtered_dnm, HG38_2BIT, None)
context_audit = pd.DataFrame(
    {
        "quantity": ["filtered_DNMs", "reference_matches", "unambiguous_7mer", "both_checks"],
        "n": [
            len(dnm_contexts),
            int(dnm_contexts["reference_matches"].sum()),
            int(dnm_contexts["unambiguous_7mer"].sum()),
            int((dnm_contexts["reference_matches"] & dnm_contexts["unambiguous_7mer"]).sum()),
        ],
    }
)
print(context_audit.to_string(index=False))

bad_contexts = dnm_contexts[
    ~(dnm_contexts["reference_matches"] & dnm_contexts["unambiguous_7mer"])
]
if len(bad_contexts):
    print("\nExamples failing the hg38 check:")
    print(bad_contexts.head(20).to_string(index=False))
if STRICT_MICHAEL_CHECKPOINTS and len(bad_contexts):
    raise RuntimeError("Some filtered Jónsson DNMs do not match unambiguous hg38 7-mers.")

context_audit.to_csv(OUTPUT_DIR / "jonsson_hg38_context_audit.csv", index=False)


dnm_counts = build_dnm_count_table(dnm_contexts)
dnm_cycles = build_dnm_cycles(dnm_counts)

cycle_audit = pd.DataFrame(
    {
        "quantity": ["DNM events", "directed context edges", "cycles", "complete six-direction cycles"],
        "n": [
            int(dnm_counts["count"].sum()), len(dnm_counts), len(dnm_cycles),
            int(dnm_cycles["complete_six_directions"].sum()),
        ],
    }
)
print(cycle_audit.to_string(index=False))

if STRICT_MICHAEL_CHECKPOINTS:
    assert int(dnm_counts["count"].sum()) == 98_579
    assert len(dnm_cycles) == 16_384
    assert int(dnm_cycles["complete_six_directions"].sum()) == 1_823

dnm_counts.to_csv(OUTPUT_DIR / "jonsson_DNM_directed_7mer_counts.csv", index=False)
dnm_cycles.to_csv(OUTPUT_DIR / "jonsson_DNM_cycle_counts_and_affinities.csv", index=False)

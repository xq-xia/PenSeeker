from __future__ import annotations

import gzip
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Cross-platform data roots
BASE_DIR_WIN = Path(r"E:\外显率预测课题\基因背景网络\KGPEN")
BASE_DIR = BASE_DIR_WIN if BASE_DIR_WIN.exists() else Path(__file__).resolve().parent.parent
TRIR_DIR = BASE_DIR / "annotation" / "data_source" / "variant" / "transcript_impact_ratio_data"

MANE_GTF_GZ = TRIR_DIR / "MANE.GRCh38.v1.5.ensembl_genomic.gtf.gz"
PEXT_TSV_GZ = TRIR_DIR / "gnomad.pext.gtex_v10.base_level.tsv.gz"


def normalize_chrom(chrom_raw: str) -> str:
    c = str(chrom_raw).strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    c = c.upper()
    return "MT" if c == "M" else c


@lru_cache(maxsize=1)
def _load_mane_buckets_cached(mane_gtf_path_str: str) -> Dict[str, List[Tuple[int, int]]]:
    path = Path(mane_gtf_path_str)
    if not path.exists():
        raise FileNotFoundError(f"未找到 MANE 文件: {path}")

    buckets: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    target_features = {"transcript", "exon", "CDS", "UTR", "five_prime_UTR", "three_prime_UTR"}

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            if "MANE_Select" not in line and "MANE Select" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] not in target_features:
                continue
            buckets[normalize_chrom(parts[0])].append((int(parts[3]), int(parts[4])))

    return buckets


def get_mane_buckets(mane_gtf_gz: Path = MANE_GTF_GZ) -> Dict[str, List[Tuple[int, int]]]:
    return _load_mane_buckets_cached(str(mane_gtf_gz))


@lru_cache(maxsize=4096)
def _pext_for_interval(pext_path_str: str, chrom_norm: str, start: int, end: int) -> Optional[float]:
    """Return mean PEXT for [start, end] at chrom_norm, or None if not found.
    Uses chunked pandas read with usecols to limit IO. Cached by interval.
    """
    p = Path(pext_path_str)
    if not p.exists():
        raise FileNotFoundError(f"未找到 pext 文件: {p}")

    if chrom_norm == "MT":
        prefixes = ["chrMT:", "chrM:", "MT:", "M:"]
    else:
        prefixes = [f"chr{chrom_norm}:", f"{chrom_norm}:"]
    prefix_pattern = "^(?:" + "|".join(re.escape(x) for x in prefixes) + ")"

    collected: List[float] = []

    reader = pd.read_csv(
        p,
        sep="\t",
        comment="#",
        usecols=["locus", "exp_prop_mean"],
        dtype={"locus": "string", "exp_prop_mean": "string"},
        chunksize=500_000,
        engine="c",
    )

    for chunk in reader:
        if chunk is None or chunk.empty:
            continue
        chunk = chunk.dropna(subset=["locus", "exp_prop_mean"])
        if chunk.empty:
            continue
        chunk = chunk[chunk["exp_prop_mean"].str.lower() != "nan"]
        if chunk.empty:
            continue

        # Filter by chromosome prefix first
        chunk = chunk[chunk["locus"].str.match(prefix_pattern, na=False)]
        if chunk.empty:
            continue

        splits = chunk["locus"].str.split(":", n=1, expand=True)
        positions = pd.to_numeric(splits[1], errors="coerce")
        vals = pd.to_numeric(chunk["exp_prop_mean"], errors="coerce")
        valid_mask = positions.notna() & vals.notna()
        if not valid_mask.any():
            continue

        pos_i = positions[valid_mask].astype(int)
        vals_f = vals[valid_mask].astype(float)
        # Keep values only in [start, end]
        in_range = (pos_i >= int(start)) & (pos_i <= int(end))
        if in_range.any():
            collected.extend(vals_f[in_range].tolist())

    if not collected:
        return None
    return round(float(sum(collected)) / len(collected), 6)


def evaluate_pext_mane(
    chrom: str,
    start: int,
    end: int,
    ref: str | None = None,
    alt: str | None = None,
    mane_gtf_gz: Path = MANE_GTF_GZ,
    pext_tsv_gz: Path = PEXT_TSV_GZ,
) -> Dict[str, Optional[float]]:
    """Compute two outputs for a variant interval:
    - is_mane_select: 1 if overlaps any MANE_Select interval on this chrom
    - pext_score: mean exp_prop_mean at base level over [start, end] (or None)
    """
    cn = normalize_chrom(chrom)

    # MANE overlap flag
    buckets = get_mane_buckets(mane_gtf_gz)
    is_mane = 1 if any((s <= end and e >= start) for s, e in buckets.get(cn, [])) else 0

    # PEXT mean
    pext = _pext_for_interval(str(pext_tsv_gz), cn, int(start), int(end))

    return {"is_mane_select": is_mane, "pext_score": pext}

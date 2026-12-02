import gzip
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

MANE_GTF_GZ = Path(
    "/mnt/e/外显率预测课题/基因背景网络/KGPEN/annotation/data_source/variant/transcript_impact_ratio_data/MANE.GRCh38.v1.5.ensembl_genomic.gtf.gz"
)
PEXT_TABIX_GZ = Path(
    "/mnt/e/外显率预测课题/基因背景网络/KGPEN/annotation/data_source/variant/transcript_impact_ratio_data/gnomad.pext.gtex_v10.base_level.tabix.tsv.gz"
)


def normalize_chrom(chrom_raw: str) -> str:
    c = str(chrom_raw).strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    c = c.upper()
    return "MT" if c == "M" else c


def parse_variant_str(var_str: str) -> Tuple[str, int, int, str, str]:
    """解析形如 chr20-63413494-63413494-G-A 的变异字符串。"""
    m = re.match(
        r"^(chr[0-9XYMT]+)-(\d+)-(\d+)-([ACGTN]+)-([ACGTN]+)$",
        var_str.strip(),
        re.IGNORECASE,
    )
    if not m:
        raise ValueError(f"无法解析变异格式: {var_str}")
    chrom, start_s, end_s, ref, alt = m.groups()
    start, end = int(start_s), int(end_s)
    if start > end:
        start, end = end, start
    return normalize_chrom(chrom), start, end, ref.upper(), alt.upper()


def load_mane_select_intervals(mane_gtf_gz: Path) -> Dict[str, List[Tuple[int, int]]]:
    """读取 MANE GTF.gz 中带有 MANE_Select 标签的区间，按染色体分桶。"""
    if not mane_gtf_gz.exists():
        raise FileNotFoundError(f"未找到 MANE 文件: {mane_gtf_gz}")

    buckets: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    target_features = {"transcript", "exon", "CDS", "UTR", "five_prime_UTR", "three_prime_UTR"}

    with gzip.open(mane_gtf_gz, "rt", encoding="utf-8", errors="ignore") as f:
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


def get_exp_prop_mean_idx(pext_tabix_gz: Path) -> int:
    """读取表头，返回 exp_prop_mean 列索引。"""
    with gzip.open(pext_tabix_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("##"):
                continue
            headers = line.rstrip("\n").split("\t")
            return headers.index("exp_prop_mean")
    raise ValueError("无法读取 pext 表头")


def query_pext_tabix_pysam(
    pext_tabix_gz: Path,
    target_queries: Dict[str, List[Tuple[int, int]]],
    exp_idx: int,
) -> Dict[Tuple[str, int, int], Optional[float]]:
    """使用 pysam.TabixFile 按索引随机查询区间（仅提取 exp_prop_mean）。"""
    import pysam

    results: Dict[Tuple[str, int, int], Optional[float]] = {}
    with pysam.TabixFile(str(pext_tabix_gz)) as tbx:
        contigs = set(tbx.contigs)

        for c_norm, intervals in target_queries.items():
            contig = (
                f"chr{c_norm}"
                if f"chr{c_norm}" in contigs
                else (c_norm if c_norm in contigs else None)
            )
            if contig is None:
                for s, e in intervals:
                    results[(c_norm, s, e)] = None
                continue

            for s, e in intervals:
                exp_vals: List[float] = []
                try:
                    for rec in tbx.fetch(contig, max(0, s - 1), e):
                        fields = rec.split("\t")
                        if len(fields) > exp_idx:
                            v_str = fields[exp_idx].strip()
                            if v_str and v_str.lower() != "nan":
                                exp_vals.append(float(v_str))
                except ValueError:
                    pass

                results[(c_norm, s, e)] = (
                    round(sum(exp_vals) / len(exp_vals), 6) if exp_vals else None
                )

    return results


def query_pext_tabix_cli(
    pext_tabix_gz: Path,
    target_queries: Dict[str, List[Tuple[int, int]]],
    exp_idx: int,
) -> Dict[Tuple[str, int, int], Optional[float]]:
    """调用系统 tabix 命令查询区间（仅提取 exp_prop_mean）。"""
    results: Dict[Tuple[str, int, int], Optional[float]] = {}
    for c_norm, intervals in target_queries.items():
        contig = f"chr{c_norm}" if c_norm != "MT" else "chrMT"
        for s, e in intervals:
            region = f"{contig}:{s}-{e}"
            proc = subprocess.run(
                ["tabix", str(pext_tabix_gz), region],
                capture_output=True,
                text=True,
                check=False,
            )
            exp_vals: List[float] = []
            if proc.returncode == 0 and proc.stdout:
                for line in proc.stdout.splitlines():
                    fields = line.split("\t")
                    if len(fields) > exp_idx:
                        v_str = fields[exp_idx].strip()
                        if v_str and v_str.lower() != "nan":
                            exp_vals.append(float(v_str))

            results[(c_norm, s, e)] = (
                round(sum(exp_vals) / len(exp_vals), 6) if exp_vals else None
            )
    return results


def query_pext_with_index(
    pext_tabix_gz: Path,
    target_queries: Dict[str, List[Tuple[int, int]]],
) -> Dict[Tuple[str, int, int], Optional[float]]:
    if not pext_tabix_gz.exists():
        raise FileNotFoundError(f"未找到 pext 索引文件: {pext_tabix_gz}")
    tbi_path = Path(str(pext_tabix_gz) + ".tbi")
    if not tbi_path.exists():
        raise FileNotFoundError(f"未找到 .tbi 索引文件: {tbi_path}")
    if not target_queries:
        return {}

    exp_idx = get_exp_prop_mean_idx(pext_tabix_gz)
    try:
        import pysam  # noqa: F401
        return query_pext_tabix_pysam(pext_tabix_gz, target_queries, exp_idx)
    except ImportError:
        return query_pext_tabix_cli(pext_tabix_gz, target_queries, exp_idx)


def evaluate_variants_tabix(
    var_list: List[str],
    mane_buckets: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    mane_gtf_gz: Path = MANE_GTF_GZ,
    pext_tabix_gz: Path = PEXT_TABIX_GZ,
) -> pd.DataFrame:
    if mane_buckets is None:
        mane_buckets = load_mane_select_intervals(mane_gtf_gz)

    parsed_items = []
    target_queries: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    for v_str in var_list:
        c_norm, start, end, ref, alt = parse_variant_str(v_str)
        parsed_items.append((v_str, c_norm, start, end, ref, alt))
        target_queries[c_norm].append((start, end))

    pext_map = query_pext_with_index(pext_tabix_gz, target_queries)

    rows = []
    for v_str, c_norm, start, end, ref, alt in parsed_items:
        is_mane = (
            1
            if any((s <= end and e >= start) for s, e in mane_buckets.get(c_norm, []))
            else 0
        )
        rows.append({
            "variant": v_str,
            "is_mane_select": is_mane,
            "pext_score": pext_map.get((c_norm, start, end)),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    t_mane_start = time.perf_counter()
    mane_data = load_mane_select_intervals(MANE_GTF_GZ)
    mane_elapsed = time.perf_counter() - t_mane_start

    test_variants = ["chr20-63413494-63413494-G-A"]

    t_query_start = time.perf_counter()
    df_out = evaluate_variants_tabix(test_variants, mane_buckets=mane_data)
    query_elapsed = time.perf_counter() - t_query_start

    per_variant_elapsed = query_elapsed / max(1, len(test_variants))

    print(df_out.to_string(index=False))
    print(f"加载 MANE 区间耗时: {mane_elapsed:.4f} s")
    print(f"查询 {len(test_variants)} 条变异总耗时: {query_elapsed:.4f} s")
    print(f"平均单条变异耗时: {per_variant_elapsed:.4f} s")
import argparse
import gzip
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd
import pyBigWig


DEFAULT_GTF = Path(
    "/mnt/e/外显率预测课题/基因背景网络/KGPEN/annotation/data_source/gene/tss_cpg/gencode.v47.annotation.gtf.gz"
)
DEFAULT_BIGBED = Path(
    "/mnt/e/外显率预测课题/基因背景网络/KGPEN/annotation/data_source/gene/tss_cpg/ENCFF256OFF.bigBed"
)
DEFAULT_OUT = Path(
    "/mnt/e/外显率预测课题/基因背景网络/KGPEN/annotation/data_source/gene/tss_cpg/promoter_meth_ENCFF256OFF.tsv"
)


def normalize_chrom(chrom_raw: str) -> str:
    """统一染色体命名（如 chr7 / 7 -> 7，chrM / MT -> MT）。"""
    c = str(chrom_raw).strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    c = c.upper()
    return "MT" if c == "M" else c


def resolve_bw_chrom(chrom_norm: str, bw_chroms: Dict[str, int]) -> Optional[str]:
    """在 BigBed/BigWig 染色体字典中匹配实际染色体名称。"""
    candidates = (
        ["chrM", f"chr{chrom_norm}"]
        if chrom_norm == "MT"
        else [f"chr{chrom_norm}", chrom_norm]
    )
    for cand in candidates:
        if cand in bw_chroms:
            return cand
    return None


def parse_gtf_attribute(attr: str, keys: Tuple[str, ...]) -> str:
    """从 GTF 第 9 列属性字段提取目标字段值。"""
    for key in keys:
        idx = attr.find(key)
        if idx != -1:
            sub = attr[idx + len(key) :]
            val = sub.split('"', 1)[0].strip()
            if val:
                return val
    return ""


def extract_promoters_from_gtf(
    gtf_path: Path,
    upstream: int = 2000,
    downstream: int = 2000,
    chrom_filter: Optional[Set[str]] = None,
) -> List[Tuple[str, int, int, str]]:
    """
    从 GENCODE GTF(.gz) 提取每个基因的启动子区间（1-based 闭区间）。
    - 正链 ('+')：TSS 为 transcript start，区间 [TSS - upstream, TSS + downstream]
    - 负链 ('-')：TSS 为 transcript end，区间 [TSS - downstream, TSS + upstream]
    同一 (染色体, 基因) 多个转录本启动子取并集范围。
    """
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    spans: Dict[Tuple[str, str], Tuple[int, int]] = {}

    with opener(gtf_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "transcript":
                continue

            chrom_norm = normalize_chrom(parts[0])
            if chrom_filter and chrom_norm not in chrom_filter:
                continue

            try:
                tx_start = int(parts[3])
                tx_end = int(parts[4])
            except ValueError:
                continue

            strand = parts[6]
            gene_symbol = parse_gtf_attribute(parts[8], ('gene_name "', 'gene_id "')).upper()
            if not gene_symbol:
                continue

            if strand == "+":
                tss = tx_start
                p_start = max(1, tss - upstream)
                p_end = tss + downstream
            elif strand == "-":
                tss = tx_end
                p_start = max(1, tss - downstream)
                p_end = tss + upstream
            else:
                continue

            key = (chrom_norm, gene_symbol)
            if key not in spans:
                spans[key] = (p_start, p_end)
            else:
                cur_s, cur_e = spans[key]
                spans[key] = (min(cur_s, p_start), max(cur_e, p_end))

    return [(chrom, s, e, gene) for (chrom, gene), (s, e) in spans.items()]


def build_promoter_meth_table(
    gtf_path: Path,
    bigbed_path: Path,
    out_tsv: Path,
    upstream: int = 2000,
    downstream: int = 2000,
    min_cpgs: int = 3,
    min_read_count: int = 1,
    chrom_filter: Optional[Set[str]] = None,
    log_every: int = 2000,
) -> pd.DataFrame:
    """
    使用 pyBigWig.entries() 查询 .bigBed 区间，计算每个基因启动子平均甲基化水平（0.0~1.0）。
    ENCFF256OFF.bigBed 扩展字段中（以 tab 切分）：
      fields[6] -> readCount
      fields[7] -> percentMeth (0~100)
    """
    if not gtf_path.exists():
        raise FileNotFoundError(f"找不到 GTF 文件: {gtf_path}")
    if not bigbed_path.exists():
        raise FileNotFoundError(f"找不到 bigBed 文件: {bigbed_path}")

    promoters = extract_promoters_from_gtf(
        gtf_path=gtf_path,
        upstream=upstream,
        downstream=downstream,
        chrom_filter=chrom_filter,
    )
    print(f"[INFO] 共提取 {len(promoters)} 个基因启动子区间，正在读取 {bigbed_path.name} ...")

    bw = pyBigWig.open(str(bigbed_path))
    bw_chroms = bw.chroms()

    rows = []
    total = len(promoters)
    for idx, (chrom_norm, start_1b, end_1b, gene) in enumerate(promoters, start=1):
        q_chrom = resolve_bw_chrom(chrom_norm, bw_chroms)
        if q_chrom:
            chrom_len = bw_chroms[q_chrom]
            s_0b = max(0, start_1b - 1)
            e_0b = min(chrom_len, end_1b)

            vals: List[float] = []
            if s_0b < e_0b:
                entries = bw.entries(q_chrom, s_0b, e_0b)
                if entries:
                    for _, _, rest in entries:
                        if not rest:
                            continue
                        fields = rest.split("\t")
                        if len(fields) <= 7:
                            continue
                        try:
                            read_cnt = int(fields[6])
                            pct_meth = float(fields[7])
                        except ValueError:
                            continue
                        if read_cnt < min_read_count:
                            continue
                        vals.append(pct_meth / 100.0)

            meth_level: Optional[float] = (
                round(sum(vals) / len(vals), 4) if len(vals) >= min_cpgs else None
            )
            rows.append(
                {
                    "chrom": q_chrom,
                    "start": start_1b,
                    "end": end_1b,
                    "gene_symbol": gene,
                    "cpg_count": len(vals),
                    "meth_level": meth_level,
                }
            )

        if log_every > 0 and (idx % log_every == 0 or idx == total):
            print(f"[PROGRESS] 已处理 {idx}/{total}")

    bw.close()

    df = pd.DataFrame(
        rows, columns=["chrom", "start", "end", "gene_symbol", "cpg_count", "meth_level"]
    )
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_tsv, sep="\t", index=False, na_rep="NA")
    print(f"[DONE] 结果已写入: {out_tsv} (共 {len(df)} 行)")
    return df


def score_variant_methylation(
    chrom: str,
    pos: int,
    gene_symbol: str,
    promoter_df: pd.DataFrame,
    *,
    hyper_threshold: float = 0.70,
    hypo_threshold: float = 0.20,
    hyper_delta: float = -1.0,
    hypo_delta: float = 0.5,
    overexp_genes: Optional[Set[str]] = None,
) -> Dict[str, object]:
    """根据生成的启动子甲基化表对单个变异计算甲基化加/减分。"""
    c_norm = normalize_chrom(chrom)
    g_norm = str(gene_symbol).strip().upper()
    overexp_set = {g.strip().upper() for g in (overexp_genes or set())}

    sub = promoter_df[
        (promoter_df["chrom"].map(normalize_chrom) == c_norm)
        & (promoter_df["start"] <= pos)
        & (promoter_df["end"] >= pos)
    ]
    if g_norm and "gene_symbol" in sub.columns:
        gene_hits = sub[sub["gene_symbol"].str.upper() == g_norm]
        if not gene_hits.empty:
            sub = gene_hits

    if sub.empty:
        return {
            "in_promoter": 0,
            "meth_level": None,
            "promoter_meth_delta": 0.0,
            "status": "not_in_promoter",
        }

    meth_series = pd.to_numeric(sub["meth_level"], errors="coerce").dropna()
    if meth_series.empty:
        return {
            "in_promoter": 1,
            "meth_level": None,
            "promoter_meth_delta": 0.0,
            "status": "insufficient_cpg",
        }

    mean_meth = round(float(meth_series.mean()), 4)
    if mean_meth >= hyper_threshold:
        return {
            "in_promoter": 1,
            "meth_level": mean_meth,
            "promoter_meth_delta": hyper_delta,
            "status": "hyper_silenced",
        }
    if mean_meth <= hypo_threshold and g_norm in overexp_set:
        return {
            "in_promoter": 1,
            "meth_level": mean_meth,
            "promoter_meth_delta": hypo_delta,
            "status": "hypo_overexp",
        }
    return {
        "in_promoter": 1,
        "meth_level": mean_meth,
        "promoter_meth_delta": 0.0,
        "status": "normal",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="生成基因启动子平均甲基化表 promoter_meth_ENCFF256OFF.tsv"
    )
    parser.add_argument("--gtf", type=Path, default=DEFAULT_GTF, help="GENCODE GTF(.gz) 路径")
    parser.add_argument(
        "--bigbed", type=Path, default=DEFAULT_BIGBED, help="ENCFF256OFF.bigBed 路径"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出 TSV 路径")
    parser.add_argument("--upstream", type=int, default=2000, help="TSS 上游 bp（默认 2000）")
    parser.add_argument("--downstream", type=int, default=2000, help="TSS 下游 bp（默认 2000）")
    parser.add_argument("--min-cpgs", type=int, default=3, help="最少有效 CpG 数（默认 3）")
    parser.add_argument("--min-read-count", type=int, default=1, help="单 CpG 最小覆盖度（默认 1）")
    parser.add_argument(
        "--chroms",
        nargs="*",
        default=None,
        help="可选：仅跑指定染色体（如 --chroms chr7），默认全基因组",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    chrom_set = {normalize_chrom(c) for c in args.chroms} if args.chroms else None
    build_promoter_meth_table(
        gtf_path=args.gtf,
        bigbed_path=args.bigbed,
        out_tsv=args.out,
        upstream=args.upstream,
        downstream=args.downstream,
        min_cpgs=args.min_cpgs,
        min_read_count=args.min_read_count,
        chrom_filter=chrom_set,
    )
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pandas as pd


BASE_DIR_WIN = Path(r"E:\外显率预测课题\基因背景网络\KGPEN")
BASE_DIR = BASE_DIR_WIN if BASE_DIR_WIN.exists() else Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = BASE_DIR / "annotation" / "data_source" / "gene" / "gene_list.xlsx"
DEFAULT_OUTPUT_PATH = BASE_DIR / "annotation" / "gene_annotation_results.xlsx"
DEFAULT_INTRAGENIC_COMPLEMENTATION_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "intragenic_complementation.xlsx"
)
DEFAULT_PARALOG_COMPENSATION_PATH = (
    BASE_DIR
    / "annotation"
    / "data_source"
    / "gene"
    / "gene_paralog"
    / "genes_with_brain_paralog_compensation.txt"
)
DEFAULT_PARALOG_COMPENSATION_DETAIL_PATH = (
    BASE_DIR
    / "annotation"
    / "data_source"
    / "gene"
    / "gene_paralog"
    / "genes_with_brain_paralog_compensation_detail.tsv"
)
DEFAULT_PLI_LOEUF_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "gnomad_v4.1_mane_NM_pli_loeuf.tsv"
)
DEFAULT_PROMOTER_METH_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "tss_cpg" / "promoter_meth_ENCFF256OFF.tsv"
)
DEFAULT_NCRNA_FEATURES_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "gene_ncrna_features.csv"
)
DEFAULT_ARMAE_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "gene_armae.csv"
)

# New data sources
DEFAULT_GENE_EXPRESSION_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "gene_expression.txt"
)
DEFAULT_GENE_INTOLERANCE_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "Gene_intolerance.txt"
)
DEFAULT_DOSAGE_SENSITIVITY_PATH = (
    BASE_DIR / "annotation" / "data_source" / "gene" / "Dosage_Sensitivity.txt"
)

ANNOTATION_COLUMNS: list[tuple[str, str]] = [
    ("cis_trans_regulation", "顺式/反式调控修饰"),
    ("paralog_compensation", "旁系同源代偿机制"),
    ("intragenic_complementation", "基因内互补"),
    ("splicing_rescue", "剪接救援评分"),
    ("pli_loeuf", "概率性单倍体不足评分（pLI / LOEUF）"),
    ("promoter_methylation", "启动子甲基化"),
    ("is_armae", "单等位基因随机表达"),
    ("gene_expression", "基因表达"),
    ("gene_intolerance", "基因不耐受性"),
    ("dosage_sensitivity", "基因剂量敏感性"),
    ("ncrna_regulation", "非编码 RNA 调控"),
]

EXTRA_RESULT_COLUMNS: dict[str, list[str]] = {
    "pli_loeuf": ["pli_loeuf_recorded", "pli_score", "loeuf_score"],
    "gene_expression": [
        "GTEx_MEAN_recorded",
        "CENTRAL_NERVOUS_SYSTEM_MEAN_recorded",
        "BrainSpan_MEAN_recorded",
        "GTEx_MEAN",
        "CENTRAL_NERVOUS_SYSTEM_MEAN",
        "BrainSpan_MEAN",
    ],
    "gene_intolerance": [
        "GDI_recorded",
        "GDI_Phred_recorded",
        "Domino_recorded",
        "s_het_recorded",
        "pLI_recorded",
        "mis_z_recorded",
        "RVIS_recorded",
        "LoFtool_recorded",
        "Aggarwala_Gene_Score_recorded",
        "UNEECON_G_recorded",
        "oe_mis_recorded",
        "oe_syn_recorded",
        "oe_lof_recorded",
        "oe_lof_upper_recorded",
        "GDI",
        "GDI_Phred",
        "Domino",
        "s_het",
        "pLI",
        "mis_z",
        "RVIS",
        "LoFtool",
        "Aggarwala_Gene_Score",
        "UNEECON_G",
        "oe_mis",
        "oe_syn",
        "oe_lof",
        "oe_lof_upper",
    ],
    "ncrna_regulation": [
        "mirna_target_count",
        "mirna_max_strength",
    ],
    "dosage_sensitivity": [
        "GHIS_recorded",
        "Haploinsufficiency_Predictions_recorded",
        "HI_Score_recorded",
        "TS_Score_recorded",
        "GHIS",
        "Haploinsufficiency_Predictions",
        "HI_Score",
        "TS_Score",
    ],
}


@dataclass(slots=True)
class Gene:
    gene_symbol: str
    gene_id: str | None = None
    chromosome: str | None = None
    start: int | None = None
    end: int | None = None
    strand: str | None = None
    transcript_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AnnotationResult:
    name: str
    value: Any = None
    score: float | None = None
    evidence: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_cell(self) -> Any:
        if self.value is not None:
            return self.value
        if self.score is not None or self.evidence or self.details:
            return asdict(self)
        return None


@lru_cache(maxsize=1)
def load_paralog_compensation_gene_set(lookup_path_str: str) -> set[str]:
    lookup_path = Path(lookup_path_str)
    if not lookup_path.exists():
        raise FileNotFoundError(f"Paralog compensation file not found: {lookup_path}")

    genes: set[str] = set()
    with lookup_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            gene_symbol = line.strip()
            if gene_symbol:
                genes.add(gene_symbol)
    return genes


@lru_cache(maxsize=1)
def load_paralog_compensation_detail_map(lookup_path_str: str) -> dict[str, int]:
    p = Path(lookup_path_str)
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, sep="\t", dtype=str)
    except Exception:
        return {}
    if df is None or df.empty:
        return {}

    df = df.copy()
    gene_col = "gene_symbol" if "gene_symbol" in df.columns else df.columns[0]
    df[gene_col] = df[gene_col].astype(str).str.strip()

    # Prefer an explicit numeric count column if present
    count_cols = [c for c in [
        "paralog_comp_count", "paralog_count", "n_paralog", "count", "n"
    ] if c in df.columns]
    if count_cols:
        num = pd.to_numeric(df[count_cols[0]], errors="coerce").fillna(0).astype(int)
        grouped = df.assign(_count=num).groupby(gene_col)["_count"].max()
        return {str(k): int(v) for k, v in grouped.items()}

    # Else, count unique paralog identifiers if available
    paralog_col = None
    for cand in ["paralog", "paralog_symbol", "paralog_gene", "child_gene", "homolog"]:
        if cand in df.columns:
            paralog_col = cand
            break
    if paralog_col is not None:
        df[paralog_col] = df[paralog_col].astype(str).str.strip()
        grouped = (
            df[df[paralog_col] != ""].groupby(gene_col)[paralog_col].nunique(dropna=True)
        )
        return {str(k): int(v) for k, v in grouped.items()}

    # Fallback: count rows per gene
    grouped = df.groupby(gene_col).size()
    return {str(k): int(v) for k, v in grouped.items()}


@lru_cache(maxsize=1)
def load_intragenic_complementation_gene_set(lookup_path_str: str) -> set[str]:
    lookup_path = Path(lookup_path_str)
    if not lookup_path.exists():
        raise FileNotFoundError(f"Intragenic complementation file not found: {lookup_path}")

    df = pd.read_excel(lookup_path, usecols=[0])
    first_column = df.columns[0]
    return {
        str(value).strip()
        for value in df[first_column].dropna().tolist()
        if str(value).strip()
    }


@lru_cache(maxsize=1)
def load_pli_loeuf_map(lookup_path_str: str) -> dict[str, tuple[float, float]]:
    lookup_path = Path(lookup_path_str)
    if not lookup_path.exists():
        raise FileNotFoundError(f"pLI/LOEUF file not found: {lookup_path}")

    df = pd.read_csv(lookup_path, sep="\t")
    if df.shape[1] < 3:
        raise ValueError(f"pLI/LOEUF file must have at least 3 columns: {lookup_path}")

    gene_column = df.columns[0]
    pli_column = df.columns[-2]
    loeuf_column = df.columns[-1]

    result: dict[str, tuple[float, float]] = {}
    for _, row in df[[gene_column, pli_column, loeuf_column]].dropna(subset=[gene_column]).iterrows():
        gene_symbol = str(row[gene_column]).strip()
        if not gene_symbol:
            continue

        pli_value = row[pli_column]
        loeuf_value = row[loeuf_column]
        pli = float(pli_value) if pd.notna(pli_value) else 0.0
        loeuf = float(loeuf_value) if pd.notna(loeuf_value) else 0.0
        result[gene_symbol] = (pli, loeuf)

    return result


@lru_cache(maxsize=1)
def load_promoter_meth_map(lookup_path_str: str) -> dict[str, float]:
    path = Path(lookup_path_str)
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(
            path,
            sep="\t",
            usecols=["gene_symbol", "meth_level"],
        )
    except Exception:
        return {}
    if df is None or df.empty:
        return {}
    df = df.copy()
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.strip()
    df["meth_level_num"] = pd.to_numeric(df["meth_level"], errors="coerce")
    df = df.dropna(subset=["gene_symbol", "meth_level_num"])  # 过滤 NA/空/无法解析
    return dict(zip(df["gene_symbol"], df["meth_level_num"].astype(float)))

@lru_cache(maxsize=1)
def load_gene_expression_map(path_str: str) -> dict[str, tuple[float, float, float, int, int, int]]:
    p = Path(path_str)
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, sep="\t")
    except Exception:
        return {}
    if df is None or df.empty or "Gene" not in df.columns:
        return {}
    # Ensure required columns exist; if missing, create as NA to coerce to 0 after
    for col in [
        "GTEx_MEAN",
        "CENTRAL_NERVOUS_SYSTEM_MEAN",
        "BrainSpan_MEAN",
    ]:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[["Gene", "GTEx_MEAN", "CENTRAL_NERVOUS_SYSTEM_MEAN", "BrainSpan_MEAN"]].copy()
    df["Gene"] = df["Gene"].astype(str).str.strip()
    gtex = pd.to_numeric(df["GTEx_MEAN"], errors="coerce")
    cns = pd.to_numeric(df["CENTRAL_NERVOUS_SYSTEM_MEAN"], errors="coerce")
    bs = pd.to_numeric(df["BrainSpan_MEAN"], errors="coerce")
    rec_gtex = gtex.notna().astype(int)
    rec_cns = cns.notna().astype(int)
    rec_bs = bs.notna().astype(int)
    gtex = gtex.fillna(0.0).astype(float)
    cns = cns.fillna(0.0).astype(float)
    bs = bs.fillna(0.0).astype(float)
    out: dict[str, tuple[float, float, float, int, int, int]] = {}
    for gene, v1, v2, v3, r1, r2, r3 in zip(df["Gene"], gtex, cns, bs, rec_gtex, rec_cns, rec_bs):
        out[gene] = (float(v1), float(v2), float(v3), int(r1), int(r2), int(r3))
    return out

@lru_cache(maxsize=1)
def load_gene_intolerance_map(path_str: str) -> dict[str, tuple]:
    p = Path(path_str)
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, sep="\t")
    except Exception:
        return {}
    if df is None or df.empty or "Gene" not in df.columns:
        return {}
    # Canonicalize column names to match outputs
    rename_map = {
        "GDI-Phred": "GDI_Phred",
    }
    df = df.rename(columns=rename_map)
    expected = [
        "GDI",
        "GDI_Phred",
        "Domino",
        "s_het",
        "pLI",
        "mis_z",
        "RVIS",
        "LoFtool",
        "Aggarwala_Gene_Score",
        "UNEECON-G",
        "oe_mis",
        "oe_syn",
        "oe_lof",
        "oe_lof_upper",
    ]
    for col in expected:
        if col not in df.columns:
            df[col] = pd.NA
    keep = ["Gene"] + expected
    df = df[keep].copy()
    df["Gene"] = df["Gene"].astype(str).str.strip()

    # to_numeric for all metrics
    numeric_cols = expected
    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    recorded = num_df.notna().astype(int)
    num_df = num_df.fillna(0.0).astype(float)

    out: dict[str, tuple] = {}
    for i, row in df.iterrows():
        gene = row["Gene"]
        vals = [float(num_df.at[i, c]) for c in numeric_cols]
        recs = [int(recorded.at[i, c]) for c in numeric_cols]
        out[gene] = tuple(vals + recs)
    return out

@lru_cache(maxsize=1)
def load_dosage_sensitivity_map(path_str: str) -> dict[str, tuple]:
    p = Path(path_str)
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, sep="\t")
    except Exception:
        return {}
    if df is None or df.empty or "Gene" not in df.columns:
        return {}
    rename_map = {
        "Haploinsufficiency Predictions": "Haploinsufficiency_Predictions",
    }
    df = df.rename(columns=rename_map)
    expected = [
        "GHIS",
        "Haploinsufficiency_Predictions",
        "HI Score",
        "TS Score",
    ]
    # Normalize space-containing names for outputs
    output_names = [
        "GHIS",
        "Haploinsufficiency_Predictions",
        "HI_Score",
        "TS_Score",
    ]
    for col in expected:
        if col not in df.columns:
            df[col] = pd.NA
    keep = ["Gene"] + expected
    df = df[keep].copy()
    df["Gene"] = df["Gene"].astype(str).str.strip()

    num_df = df[expected].apply(pd.to_numeric, errors="coerce")
    recorded = num_df.notna().astype(int)
    num_df = num_df.fillna(0.0).astype(float)

    out: dict[str, tuple] = {}
    for i, row in df.iterrows():
        gene = row["Gene"]
        vals = [float(num_df.at[i, c]) for c in expected]
        recs = [int(recorded.at[i, c]) for c in expected]
        out[gene] = tuple(vals + recs)
    return out
@lru_cache(maxsize=1)
def load_armae_gene_set(lookup_path_str: str) -> set[str]:
    p = Path(lookup_path_str)
    if not p.exists():
        return set()
    try:
        df = pd.read_csv(p, dtype=str)
    except Exception:
        return set()
    if df is None or df.empty:
        return set()
    # 兼容列名：优先 gene_symbol，否则第一列
    cols = [c for c in df.columns]
    col = "gene_symbol" if "gene_symbol" in df.columns else cols[0]
    series = df[col].dropna().astype(str).str.strip()
    return set(series[series != ""].tolist())

@lru_cache(maxsize=1)
def load_ncrna_features_map(path_str: str) -> dict[str, tuple[float, float]]:
    p = Path(path_str)
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, dtype=str)
    except Exception:
        return {}
    if df is None or df.empty:
        return {}
    gene_col = "gene" if "gene" in df.columns else df.columns[0]
    df[gene_col] = df[gene_col].astype(str).str.strip()
    # 确保数值列存在
    for c in ["mirna_target_count", "mirna_max_strength"]:
        if c not in df.columns:
            df[c] = pd.NA
    num_mtc = pd.to_numeric(df["mirna_target_count"], errors="coerce").fillna(0.0).astype(float)
    num_mms = pd.to_numeric(df["mirna_max_strength"], errors="coerce").fillna(0.0).astype(float)
    df = df.assign(_mtc=num_mtc, _mms=num_mms)
    # 多行聚合：取最大值（更保守）
    grouped = df.groupby(gene_col).agg({"_mtc": "max", "_mms": "max"})
    return {str(g): (float(r["_mtc"]), float(r["_mms"])) for g, r in grouped.iterrows()}


class GeneAnnotation:
    def __init__(self, gene: Gene, **context: Any) -> None:
        self.gene = gene
        self.context = context
        self.results: dict[str, Any] = {}

    def annotate_cis_trans_regulation(self) -> AnnotationResult | None:
        return None

    def annotate_paralog_compensation(self) -> AnnotationResult | None:
        '''
        查询 Ensembl BioMart 旁系同源树，输出补偿旁系同源基因数量（无则为0）。
        '''
        detail_lookup_path = Path(
            self.context.get(
                "paralog_compensation_detail_lookup_path",
                DEFAULT_PARALOG_COMPENSATION_DETAIL_PATH,
            )
        )
        detail_map = load_paralog_compensation_detail_map(str(detail_lookup_path))
        n = detail_map.get(self.gene.gene_symbol, 0)
        return AnnotationResult(name="paralog_compensation", value=n)

    def annotate_intragenic_complementation(self) -> AnnotationResult | None:
        '''
        查询变异所处基因是否位于PNAS 2026这篇文章提供的Dataset S7中具有基因内互补机制的基因列表中.
        '''
        lookup_path = Path(
            self.context.get(
                "intragenic_complementation_lookup_path",
                DEFAULT_INTRAGENIC_COMPLEMENTATION_PATH,
            )
        )
        gene_set = load_intragenic_complementation_gene_set(str(lookup_path))
        value = 1 if self.gene.gene_symbol in gene_set else 0
        return AnnotationResult(name="intragenic_complementation", value=value)

    def annotate_splicing_rescue(self) -> AnnotationResult | None:
        return None

    def annotate_ncrna_regulation(self) -> AnnotationResult | None:
        '''
        非编码 RNA 调控：读取 gene_ncrna_features.csv，按 gene 精确匹配，
        返回 mirna_target_count 与 mirna_max_strength 两个数值，未匹配则均为 0。
        '''
        lookup_path = Path(self.context.get("ncrna_features_lookup_path", DEFAULT_NCRNA_FEATURES_PATH))
        m = load_ncrna_features_map(str(lookup_path))
        vals = m.get(str(self.gene.gene_symbol).strip())
        if not vals:
            return AnnotationResult(
                name="ncrna_regulation",
                value={
                    "mirna_target_count": 0.0,
                    "mirna_max_strength": 0.0,
                },
            )
        mtc_val, mms_val = vals
        return AnnotationResult(
            name="ncrna_regulation",
            value={
                "mirna_target_count": float(mtc_val),
                "mirna_max_strength": float(mms_val),
            },
        )

    def annotate_pli_loeuf(self) -> AnnotationResult | None:
        '''
        提取 gnomAD 数据库中的 pLI 及 LOEUF 官方评价指标.
        '''
        lookup_path = Path(
            self.context.get(
                "pli_loeuf_lookup_path",
                DEFAULT_PLI_LOEUF_PATH,
            )
        )
        pli_loeuf_map = load_pli_loeuf_map(str(lookup_path))

        if self.gene.gene_symbol in pli_loeuf_map:
            pli, loeuf = pli_loeuf_map[self.gene.gene_symbol]
            return AnnotationResult(
                name="pli_loeuf",
                value={
                    "pli_loeuf_recorded": 1,
                    "pli_score": pli,
                    "loeuf_score": loeuf,
                },
            )

        return AnnotationResult(
            name="pli_loeuf",
            value={
                "pli_loeuf_recorded": 0,
                "pli_score": 0,
                "loeuf_score": 0,
            },
        )


        
    def annotate_polygenic_risk_background(self) -> AnnotationResult | None:
        return None

    def annotate_promoter_methylation(self) -> AnnotationResult | None:
        '''
        启动子甲基化：读取 tss_cpg/promoter_meth_ENCFF256OFF.tsv，按 gene_symbol 精确匹配，
        取 meth_level；若未匹配或值为 NA/空，则输出 0。
        使用缓存映射避免重复读取文件。
        '''
        lookup_path = Path(
            self.context.get(
                "promoter_methylation_lookup_path",
                DEFAULT_PROMOTER_METH_PATH,
            )
        )
        meth_map = load_promoter_meth_map(str(lookup_path))
        val = meth_map.get(str(self.gene.gene_symbol).strip())
        if val is None:
            return AnnotationResult(name="promoter_methylation", value=0)
        return AnnotationResult(name="promoter_methylation", value=float(val))

    def annotate_is_armae(self) -> AnnotationResult | None:
        '''
        单等位基因随机表达：若当前基因出现在 gene_armae.csv 中则返回 1，否则 0。
        走缓存的集合查找以避免重复 IO。
        '''
        lookup_path = Path(self.context.get("armae_lookup_path", DEFAULT_ARMAE_PATH))
        s = load_armae_gene_set(str(lookup_path))
        val = 1 if str(self.gene.gene_symbol).strip() in s else 0
        return AnnotationResult(name="is_armae", value=val)

    def annotate_gene_expression(self) -> AnnotationResult | None:
        '''
        基因表达：读取 gene_expression.txt，按 Gene 精确匹配。
        输出 6 个字段：3 个 *_recorded 标志 + 3 个均值分数；未匹配则全 0。
        '''
        lookup_path = Path(self.context.get("gene_expression_lookup_path", DEFAULT_GENE_EXPRESSION_PATH))
        m = load_gene_expression_map(str(lookup_path))
        vals = m.get(str(self.gene.gene_symbol).strip())
        if not vals:
            return AnnotationResult(
                name="gene_expression",
                value={
                    "GTEx_MEAN_recorded": 0,
                    "CENTRAL_NERVOUS_SYSTEM_MEAN_recorded": 0,
                    "BrainSpan_MEAN_recorded": 0,
                    "GTEx_MEAN": 0.0,
                    "CENTRAL_NERVOUS_SYSTEM_MEAN": 0.0,
                    "BrainSpan_MEAN": 0.0,
                },
            )
        GTEx_MEAN, CNS_MEAN, BS_MEAN, r1, r2, r3 = vals
        return AnnotationResult(
            name="gene_expression",
            value={
                "GTEx_MEAN_recorded": int(r1),
                "CENTRAL_NERVOUS_SYSTEM_MEAN_recorded": int(r2),
                "BrainSpan_MEAN_recorded": int(r3),
                "GTEx_MEAN": float(GTEx_MEAN),
                "CENTRAL_NERVOUS_SYSTEM_MEAN": float(CNS_MEAN),
                "BrainSpan_MEAN": float(BS_MEAN),
            },
        )

    def annotate_gene_intolerance(self) -> AnnotationResult | None:
        '''
        基因不耐受性：读取 Gene_intolerance.txt，按 Gene 精确匹配，
        输出所有数值列及对应 *_recorded 标志；未匹配则全 0。
        '''
        lookup_path = Path(self.context.get("gene_intolerance_lookup_path", DEFAULT_GENE_INTOLERANCE_PATH))
        m = load_gene_intolerance_map(str(lookup_path))
        vals = m.get(str(self.gene.gene_symbol).strip())
        keys_vals = [
            "GDI","GDI_Phred","Domino","s_het","pLI","mis_z","RVIS","LoFtool",
            "Aggarwala_Gene_Score","UNEECON_G","oe_mis","oe_syn","oe_lof","oe_lof_upper",
        ]
        keys_rec = [k + "_recorded" for k in keys_vals]
        if not vals:
            zero_map = {k: 0.0 for k in keys_vals}
            zero_map.update({k: 0 for k in keys_rec})
            return AnnotationResult(name="gene_intolerance", value=zero_map)
        # vals = [values..., recorded_flags...]
        n = len(keys_vals)
        values = vals[:n]
        recs = vals[n:]
        out_map = {k: float(v) for k, v in zip(keys_vals, values)}
        out_map.update({k: int(v) for k, v in zip(keys_rec, recs)})
        return AnnotationResult(name="gene_intolerance", value=out_map)

    def annotate_dosage_sensitivity(self) -> AnnotationResult | None:
        '''
        基因剂量敏感性：读取 Dosage_Sensitivity.txt，按 Gene 精确匹配，
        输出 GHIS/Haploinsufficiency_Predictions/HI_Score/TS_Score 及对应 *_recorded；未匹配则全 0。
        '''
        lookup_path = Path(self.context.get("dosage_sensitivity_lookup_path", DEFAULT_DOSAGE_SENSITIVITY_PATH))
        m = load_dosage_sensitivity_map(str(lookup_path))
        vals = m.get(str(self.gene.gene_symbol).strip())
        keys_vals = ["GHIS","Haploinsufficiency_Predictions","HI_Score","TS_Score"]
        keys_rec = [k + "_recorded" for k in keys_vals]
        if not vals:
            zero_map = {k: 0.0 for k in keys_vals}
            zero_map.update({k: 0 for k in keys_rec})
            return AnnotationResult(name="dosage_sensitivity", value=zero_map)
        n = len(keys_vals)
        values = vals[:n]
        recs = vals[n:]
        out_map = {k: float(v) for k, v in zip(keys_vals, values)}
        out_map.update({k: int(v) for k, v in zip(keys_rec, recs)})
        return AnnotationResult(name="dosage_sensitivity", value=out_map)

    def annotate_all(self) -> dict[str, Any]:
        methods: dict[str, Callable[[], AnnotationResult | None]] = {
            key: getattr(self, f"annotate_{key}") for key, _ in ANNOTATION_COLUMNS
        }
        self.results = {name: method() for name, method in methods.items()}
        return self.results

    def set_context(self, **context: Any) -> None:
        self.context.update(context)

    def get_result(self, name: str) -> Any:
        return self.results.get(name)


def load_gene_list(input_path: Path) -> list[Gene]:
    df = pd.read_excel(input_path, usecols=["gene_symbol"])
    if "gene_symbol" not in df.columns:
        raise ValueError(f"Input file must contain a 'gene_symbol' column: {input_path}")

    genes: list[Gene] = []
    for raw_symbol in df["gene_symbol"].dropna().tolist():
        gene_symbol = str(raw_symbol).strip()
        if not gene_symbol:
            continue
        genes.append(Gene(gene_symbol=gene_symbol))
    return genes


def serialize_result(result: Any) -> Any:
    if result is None:
        return None
    if isinstance(result, AnnotationResult):
        return result.to_cell()
    if isinstance(result, dict):
        return result
    if isinstance(result, (list, tuple, set)):
        return list(result)
    return result


def annotate_genes(genes: list[Gene], **context: Any) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for gene in genes:
        annotator = GeneAnnotation(gene, **context)
        annotation_map = annotator.annotate_all()

        row: dict[str, Any] = {"gene_symbol": gene.gene_symbol}
        for column_name, _ in ANNOTATION_COLUMNS:
            result = serialize_result(annotation_map.get(column_name))
            extra_columns = EXTRA_RESULT_COLUMNS.get(column_name)
            if extra_columns and isinstance(result, dict):
                for extra_column in extra_columns:
                    row[extra_column] = result.get(extra_column)
            else:
                row[column_name] = result
        rows.append(row)

    columns = ["gene_symbol"]
    for column_name, _ in ANNOTATION_COLUMNS:
        extra_columns = EXTRA_RESULT_COLUMNS.get(column_name)
        if extra_columns:
            columns.extend(extra_columns)
        else:
            columns.append(column_name)

    return pd.DataFrame(rows, columns=columns)


def save_annotations(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix.lower() == ".csv":
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(output_path, index=False)


def run_pipeline(input_path: Path = DEFAULT_INPUT_PATH, output_path: Path = DEFAULT_OUTPUT_PATH) -> Path:
    genes = load_gene_list(input_path)
    result_df = annotate_genes(genes)
    save_annotations(result_df, output_path)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run gene annotation on a gene list.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the gene list Excel file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the annotation output file.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    output_path = run_pipeline(args.input, args.output)
    print(f"Annotation file written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

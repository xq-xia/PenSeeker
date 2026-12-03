from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pandas as pd


BASE_DIR_WIN = Path(r"E:\外显率预测课题\基因背景网络\KGPEN")
BASE_DIR = BASE_DIR_WIN if BASE_DIR_WIN.exists() else Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = BASE_DIR / "annotation" / "data_source" / "variant" / "variant_list.xlsx"
DEFAULT_OUTPUT_PATH = BASE_DIR / "annotation" / "variant_annotation_results.xlsx"


ANNOTATION_COLUMNS: list[tuple[str, str]] = [
    ("protein_expression_impact", "变异对蛋白表达量的影响"),
    ("cold_hotspot_region", "变异冷热点区域"),
    ("active_site_localization", "活性中心定位"),
    ("functional_element_domain_overlap", "关键功能元件与结构域重叠"),
    ("protein_folding_ddg", "蛋白质折叠自由能变化"),
    ("grantham_distance", "氨基酸理化性质改变距离（Grantham 距离）"),
    ("splice_site_disruption", "剪切位点破坏预测"),
    ("nmd_trigger_probability", "NMD 触发概率"),
    ("transcript_impact_ratio", "转录本影响比率与主要转录本覆盖"),
    ("translation_reinitiation", "翻译重启动"),
]


EXTRA_RESULT_COLUMNS: dict[str, list[str]] = {
    "transcript_impact_ratio": ["is_mane_select", "pext_score"],
}



@dataclass(slots=True)
class Variant:
    variant_id: str | None = None
    chrom: str | None = None
    pos: int | None = None
    ref: str | None = None
    alt: str | None = None
    gene_symbol: str | None = None
    transcript_id: str | None = None
    protein_change: str | None = None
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


class VariantAnnotation:
    def __init__(self, variant: Variant, **context: Any) -> None:
        self.variant = variant
        self.context = context
        self.results: dict[str, Any] = {}

    def annotate_protein_expression_impact(self) -> AnnotationResult | None:
        '''
        通过 UKB 的 pQTL 数据计算变异对蛋白表达量的影响大小.
        '''
        return None

    def annotate_cold_hotspot_region(self) -> AnnotationResult | None:
        '''
        判断是否位于 HCSeeker 冷/热点：命中返回 1（hotspot）或 -1（coldspot），否则 0；数据缺失时返回 None。
        '''
        v = self.variant
        gene = v.gene_symbol or (v.metadata.get("gene_refgene") if isinstance(v.metadata, dict) else None)
        if not gene:
            return AnnotationResult(name="cold_hotspot_region", value=0)

        # 读取 hcseeker 表（类级缓存）
        df = getattr(VariantAnnotation, "_hcseeker_df_cache", None)
        if df is None:
            path = BASE_DIR / "annotation" / "data_source" / "variant" / "hcseeker.csv"
            loaded = None
            # 先尝试按 CSV 读取
            try:
                tmp = pd.read_csv(path, dtype=str)
                if tmp is not None and not tmp.empty:
                    tmp = tmp.copy()
                    tmp.columns = [str(c).strip().lower() for c in tmp.columns]
                    if {"gene", "iso", "aa_start_pos", "aa_end_pos", "type"}.issubset(set(tmp.columns)):
                        loaded = tmp
            except Exception:
                loaded = None
            # 若失败，按 Excel 再试（文件可能是 xlsx 但误命名为 .csv）
            if loaded is None:
                try:
                    tmp = pd.read_excel(path, dtype=str, engine="openpyxl")
                    if tmp is not None and not tmp.empty:
                        tmp = tmp.copy()
                        tmp.columns = [str(c).strip().lower() for c in tmp.columns]
                        if {"gene", "iso", "aa_start_pos", "aa_end_pos", "type"}.issubset(set(tmp.columns)):
                            loaded = tmp
                except Exception:
                    loaded = None
            if loaded is None:
                return None
            for c in ("gene", "iso", "type"):
                if c in loaded.columns:
                    loaded[c] = loaded[c].astype(str).str.strip()
            VariantAnnotation._hcseeker_df_cache = loaded
            df = loaded

        # 基因筛选（不区分大小写）
        gene_upper = str(gene).strip().upper()
        df_gene = df[df["gene"].str.upper() == gene_upper]
        if df_gene.empty:
            return AnnotationResult(name="cold_hotspot_region", value=0)

        # 解析 AAChange，提取 iso 与氨基酸位点
        aachange_raw = (v.metadata.get("aachange_refgene") if isinstance(v.metadata, dict) else None) or v.protein_change
        if not aachange_raw:
            return AnnotationResult(name="cold_hotspot_region", value=0)

        import re
        entries: list[dict[str, int | str]] = []
        for item in str(aachange_raw).split(";"):
            s = item.strip()
            if not s:
                continue
            # 提取转录本（忽略版本号）
            iso = None
            for token in s.split(":"):
                t = token.strip()
                if t.startswith(("NM_", "NR_", "ENST", "XM_", "XR_")):
                    iso = t
                    break
            m = re.search(r"p\.[A-Za-z\*]{1,3}(\d+)[A-Za-z\*=]{0,3}", s)
            pos = int(m.group(1)) if m else None
            if iso and pos:
                entries.append({"iso": iso, "iso_nover": iso.split(".")[0], "pos": pos})
        if not entries:
            return AnnotationResult(name="cold_hotspot_region", value=0)

        # 为该基因的数据添加无版本号的 iso
        df_gene = df_gene.assign(iso_nover=df_gene["iso"].astype(str).str.split(".").str[0])

        def check_rows(rows: pd.DataFrame, pos_val: int) -> int:
            start = pd.to_numeric(rows["aa_start_pos"], errors="coerce")
            end = pd.to_numeric(rows["aa_end_pos"], errors="coerce")
            mask = start.notna() & end.notna() & (pos_val >= start) & (pos_val <= end)
            if not mask.any():
                return 0
            types = rows.loc[mask, "type"].astype(str).str.strip().str.lower()
            if (types == "hotspot").any():
                return 1
            if (types == "coldspot").any():
                return -1
            return 0

        # 1) 优先按转录本（去版本）精确匹配
        for e in entries:
            sub = df_gene[df_gene["iso_nover"] == e["iso_nover"]]
            if not sub.empty:
                val = check_rows(sub, int(e["pos"]))
                if val != 0:
                    return AnnotationResult(name="cold_hotspot_region", value=val)

        # 2) 回退：取该基因第一个转录本（去版本）的位点，仅在该转录本的区间中匹配；若无该转录本记录再退回全基因
        first = entries[0]
        sub_first = df_gene[df_gene["iso_nover"] == first["iso_nover"]]
        target_df = sub_first if not sub_first.empty else df_gene
        val = check_rows(target_df, int(first["pos"]))
        return AnnotationResult(name="cold_hotspot_region", value=val)

    def annotate_active_site_localization(self) -> AnnotationResult | None:
        '''
        基于 InterPro、Pfam 数据库功能域注释判断变异是否位于蛋白质活性中心.
        '''
        return None

    def annotate_functional_element_domain_overlap(self) -> AnnotationResult | None:
        '''
        检索 Pfam/InterPro 结构域坐标与已知功能元件，判断变异是否位于核心结构域或关键功能元件内.
        '''
        return None

    def annotate_protein_folding_ddg(self) -> AnnotationResult | None:
        '''
        基于 AlphaFold2 预测结构运行 FoldX，计算变异前后折叠自由能变化量 ΔΔG.
        '''
        return None

    def annotate_grantham_distance(self) -> AnnotationResult | None:
        '''
        查表获取变异前后氨基酸的 Grantham Distance，用于衡量理化性质改变幅度.
        '''
        v = self.variant
        aachange_raw = (
            v.metadata.get("aachange_refgene") if isinstance(v.metadata, dict) else None
        ) or v.protein_change
        if not aachange_raw:
            return None

        import re

        tri2one = {
            "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
            "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
            "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
            "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
            "Ter": "*", "Stop": "*",
        }

        def to_one(code: str) -> str | None:
            c = (code or "").strip()
            if len(c) == 1:
                return c.upper()
            key = c[:1].upper() + c[1:3].lower()
            return tri2one.get(key)

        # 解析所有 p.* 片段，允许分号分隔的多转录本
        pairs: list[tuple[str, str]] = []
        for item in str(aachange_raw).split(";"):
            s = item.strip()
            if not s:
                continue
            m1 = re.search(r"p\.([A-Z\*])\d+([A-Z\*])", s)
            if m1:
                a1, a2 = m1.group(1), m1.group(2)
            else:
                m2 = re.search(r"p\.([A-Z][a-z]{2})\d+([A-Z][a-z]{2})", s)
                if not m2:
                    continue
                a1 = to_one(m2.group(1)) or ""
                a2 = to_one(m2.group(2)) or ""
            a1 = to_one(a1) or ""
            a2 = to_one(a2) or ""
            if not a1 or not a2:
                continue
            # 跳过涉及终止或未知氨基酸
            if a1 in {"*", "X"} or a2 in {"*", "X"}:
                continue
            pairs.append((a1, a2))

        if not pairs:
            return None

        # 读取 grantham.csv，构建对称距离映射
        grantham_path = BASE_DIR / "annotation" / "data_source" / "variant" / "grantham.csv"
        try:
            df = pd.read_csv(grantham_path)
        except Exception:
            return None

        first_col = "FIRST" if "FIRST" in df.columns else df.columns[0]
        row_labels = df[first_col].astype(str).str.strip().str.upper().tolist()
        col_labels = [str(c).strip().upper() for c in df.columns if str(c) != first_col]

        dist_map: dict[tuple[str, str], int] = {}
        for i, rlab in enumerate(row_labels):
            row = df.iloc[i]
            for clab in col_labels:
                try:
                    val = pd.to_numeric(row[clab], errors="coerce")
                except Exception:
                    val = None
                if pd.isna(val):
                    continue
                n = int(val)
                # grantham.csv 为三角矩阵：保留对角线 0，忽略其它位置的 0（代表未填）
                if n > 0 or rlab == clab:
                    dist_map[(rlab, clab)] = n
                    dist_map[(clab, rlab)] = n

        vals: list[int] = []
        for a1, a2 in pairs:
            if a1 == a2:
                vals.append(0)
                continue
            n = dist_map.get((a1, a2))
            if n is not None:
                vals.append(int(n))
        if not vals:
            return None

        return AnnotationResult(name="grantham_distance", value=max(vals))

    def annotate_splice_site_disruption(self) -> AnnotationResult | None:
        '''
        提取 SpliceAI 预测评分，判断变异是否破坏经典或隐蔽剪接位点.
        '''
        return None

    def annotate_nmd_trigger_probability(self) -> AnnotationResult | None:
        '''
        计算变异位置是否满足 NMD 触发规则，以判断是否高概率触发无义介导的 mRNA 降解.
        '''
        return None

    def annotate_translation_reinitiation(self) -> AnnotationResult | None:
        '''
        基于 Ensembl VEP/Sequence 接口，在变异位点下游同读码框扫描 ATG，评估是否存在强 Kozak 的翻译重启动位点。
        输出：存在则 1，不存在则 0；字段缺失或外部服务/网络异常时返回 None。
        '''
        v = self.variant
        if not (v.chrom and v.pos and v.ref and v.alt):
            return None

        # 允许通过 context 覆盖窗口大小
        window_bp = int(self.context.get("translation_reinitiation_window_bp", 100))

        try:
            # 绝对导入，依赖于项目根目录在 sys.path 中
            from KGPEN.annotation.translation_reinitiation import (
                evaluate_translation_reinitiation,
            )
        except Exception:
            # 回退：尝试将 BASE_DIR 加入 sys.path 后再导入
            try:
                import sys
                from pathlib import Path as _P
                if str(BASE_DIR.parent) not in sys.path:
                    sys.path.insert(0, str(BASE_DIR.parent))
                if str(BASE_DIR) not in sys.path:
                    sys.path.insert(0, str(BASE_DIR))
                from KGPEN.annotation.translation_reinitiation import (
                    evaluate_translation_reinitiation,
                )
            except Exception:
                return None

        try:
            res = evaluate_translation_reinitiation(
                v.chrom, v.pos, v.pos, v.ref, v.alt, window_bp=window_bp
            )
        except Exception:
            # 外部服务或网络异常 — 返回 None
            return None

        strong = 1 if (res.get("has_inframe_atg_any") and res.get("has_strong_kozak_any")) else 0
        return AnnotationResult(name="translation_reinitiation", value=strong)

    def annotate_transcript_impact_ratio(self) -> AnnotationResult | None:
        '''
        计算该变异是否命中 MANE_Select 转录本与该区间的 PEXT 平均值。
        输出到两列：is_mane_select, pext_score。
        '''
        v = self.variant
        if not (v.chrom and v.pos and v.ref and v.alt):
            return None

        try:
            from KGPEN.annotation.transcript_impact_ratio import evaluate_pext_mane
        except Exception:
            try:
                import sys
                if str(BASE_DIR.parent) not in sys.path:
                    sys.path.insert(0, str(BASE_DIR.parent))
                if str(BASE_DIR) not in sys.path:
                    sys.path.insert(0, str(BASE_DIR))
                from KGPEN.annotation.transcript_impact_ratio import evaluate_pext_mane
            except Exception:
                return None

        try:
            res = evaluate_pext_mane(v.chrom, int(self.variant.metadata.get("start", v.pos)), int(self.variant.metadata.get("end", v.pos)), v.ref, v.alt)
        except Exception:
            return None

        # 期望 res = {"is_mane_select": 0/1, "pext_score": float|None}
        return AnnotationResult(name="transcript_impact_ratio", value=res)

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


@lru_cache(maxsize=1)
def load_variant_rows(input_path_str: str) -> list[Variant]:
    input_path = Path(input_path_str)
    if not input_path.exists():
        raise FileNotFoundError(f"Variant list file not found: {input_path}")

    suffix = input_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(input_path, dtype=str)
    elif suffix == ".csv":
        df = pd.read_csv(input_path, dtype=str)
    elif suffix == ".tsv":
        df = pd.read_csv(input_path, sep="\t", dtype=str)
    else:
        raise ValueError(f"Unsupported input format: {input_path.suffix}")

    # Build a case-insensitive column map
    colmap = {str(c).strip().lower(): c for c in df.columns}

    def pick_col(*candidates: str) -> str | None:
        for name in candidates:
            key = name.strip().lower()
            if key in colmap:
                return colmap[key]
        return None

    col_variant_id = pick_col("variant_id", "id")
    col_chrom = pick_col("chrom", "chr", "chromosome", "chr.") or pick_col("chr")
    col_pos = pick_col("pos", "position")
    col_start = pick_col("start", "begin")
    col_end = pick_col("end", "stop")
    col_ref = pick_col("ref", "reference", "ref_allele")
    col_alt = pick_col("alt", "alternate", "alt_allele")
    col_gene = pick_col("gene_symbol", "gene.refgene", "gene")
    col_tx = pick_col("transcript_id", "transcript")
    col_protein = pick_col("protein_change", "aachange.refgene", "aachange")

    def to_int(val) -> int | None:
        if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
            return None
        s = str(val).strip()
        if not s:
            return None
        try:
            return int(s)
        except Exception:
            v = pd.to_numeric(s, errors="coerce")
            return int(v) if pd.notna(v) else None

    def to_str(val) -> str | None:
        if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
            return None
        s = str(val).strip()
        return s if s else None

    variants: list[Variant] = []
    for _, row in df.iterrows():
        variant_id = to_str(row[col_variant_id]) if col_variant_id else None
        chrom = to_str(row[col_chrom]) if col_chrom else None

        start = to_int(row[col_start]) if col_start else None
        end = to_int(row[col_end]) if col_end else None

        # Choose pos from explicit pos/position, otherwise from start when start==end
        if col_pos:
            pos_val = to_int(row[col_pos])
        else:
            if start is not None and (end is None or end == start):
                pos_val = start
            else:
                pos_val = None

        ref = to_str(row[col_ref]) if col_ref else None
        alt = to_str(row[col_alt]) if col_alt else None
        gene_symbol = to_str(row[col_gene]) if col_gene else None
        transcript_id = to_str(row[col_tx]) if col_tx else None
        protein_change = to_str(row[col_protein]) if col_protein else None

        meta: dict[str, Any] = {}
        if start is not None:
            meta["start"] = start
        if end is not None:
            meta["end"] = end
        # Keep raw helpful fields if present
        func_col = pick_col("func.refgene")
        if func_col:
            raw = to_str(row[func_col])
            if raw:
                meta["func_refgene"] = raw
        exonic_col = pick_col("exonicfunc.refgene")
        if exonic_col:
            raw = to_str(row[exonic_col])
            if raw:
                meta["exonicfunc_refgene"] = raw
        aa_col = pick_col("aachange.refgene", "aachange")
        if aa_col:
            raw = to_str(row[aa_col])
            if raw:
                meta["aachange_refgene"] = raw

        variants.append(
            Variant(
                variant_id=variant_id,
                chrom=chrom,
                pos=pos_val,
                ref=ref,
                alt=alt,
                gene_symbol=gene_symbol,
                transcript_id=transcript_id,
                protein_change=protein_change,
                metadata=meta,
            )
        )

    return variants


@lru_cache(maxsize=128)
def parse_variant_string(variant_string: str) -> Variant:
    parts = variant_string.strip().split("-")
    if len(parts) != 5:
        raise ValueError(
            "Variant string must be in the format chr-pos-pos-ref-alt, for example chr20-63413494-63413494-G-A"
        )

    chrom, start, end, ref, alt = parts
    if start != end:
        raise ValueError("This test parser expects start and end to be identical for SNV input")

    return Variant(
        variant_id=variant_string,
        chrom=chrom,
        pos=int(start),
        ref=ref,
        alt=alt,
        metadata={},
    )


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


def annotate_variants(variants: list[Variant], **context: Any) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for variant in variants:
        annotator = VariantAnnotation(variant, **context)
        annotation_map = annotator.annotate_all()

        row: dict[str, Any] = {
            "variant_id": variant.variant_id,
            "chrom": variant.chrom,
            "pos": variant.pos,
            "ref": variant.ref,
            "alt": variant.alt,
            "gene_symbol": variant.gene_symbol,
            "transcript_id": variant.transcript_id,
            "protein_change": variant.protein_change,
        }
        for column_name, _ in ANNOTATION_COLUMNS:
            result = serialize_result(annotation_map.get(column_name))
            extra_columns = EXTRA_RESULT_COLUMNS.get(column_name)
            if extra_columns and isinstance(result, dict):
                for extra_column in extra_columns:
                    row[extra_column] = result.get(extra_column)
            else:
                row[column_name] = result
        rows.append(row)

    columns = [
        "variant_id",
        "chrom",
        "pos",
        "ref",
        "alt",
        "gene_symbol",
        "transcript_id",
        "protein_change",
    ]
    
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
    # 1) Read original input table (preserve all columns and order)
    suffix = input_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df_input = pd.read_excel(input_path, dtype=str)
    elif suffix == ".csv":
        df_input = pd.read_csv(input_path, dtype=str)
    elif suffix == ".tsv":
        df_input = pd.read_csv(input_path, sep="\t", dtype=str)
    else:
        raise ValueError(f"Unsupported input format: {input_path.suffix}")

    # 2) Compute annotations for each row (keeps row order)
    variants = load_variant_rows(str(input_path))
    annot_df = annotate_variants(variants)

    # 3) Select only annotation output columns to append (do not remove any input columns)
    appended_cols: list[str] = []
    for col_name, _ in ANNOTATION_COLUMNS:
        extra_cols = EXTRA_RESULT_COLUMNS.get(col_name)
        if extra_cols:
            appended_cols.extend(extra_cols)
        else:
            appended_cols.append(col_name)

    # Some columns may not exist if an annotation returns None; ensure presence
    for c in appended_cols:
        if c not in annot_df.columns:
            annot_df[c] = None

    # 4) Concatenate input columns + annotation columns
    result_df = pd.concat([df_input.reset_index(drop=True), annot_df[appended_cols].reset_index(drop=True)], axis=1)

    # 5) Save
    save_annotations(result_df, output_path)
    return output_path


def run_single_variant(variant_string: str) -> pd.DataFrame:
    variant = parse_variant_string(variant_string)
    result_df = annotate_variants([variant])
    return result_df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run variant annotation on a variant list.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to the variant list file (xlsx/csv/tsv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the annotation output file.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Annotate a single variant string like chr20-63413494-63413494-G-A.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.variant:
        result_df = run_single_variant(args.variant)
        print(result_df.to_string(index=False))
        return 0

    if not args.input.exists():
        raise SystemExit(
            f"Input file not found: {args.input}. Use --variant chr20-63413494-63413494-G-A to test a single variant, or pass --input to a valid file."
        )

    output_path = run_pipeline(args.input, args.output)
    print(f"Annotation file written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

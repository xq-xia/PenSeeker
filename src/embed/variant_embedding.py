from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# Paths
REPO_ROOT = Path(__file__).resolve().parents[2]
VAR_TMP_DIR = REPO_ROOT / "tmp_code" / "embedding_tmp_variant"
DEFAULT_INPUT_TSV = VAR_TMP_DIR / "SPARK_merged.hg38_exonic_selected_cols.tsv"
DEFAULT_OUTPUT_CSV = VAR_TMP_DIR / "variant_embeddings.csv"
DEFAULT_OUTPUT_NPZ = VAR_TMP_DIR / "variant_embeddings.npz"
DEFAULT_PROBE_REPORT = VAR_TMP_DIR / "variant_embeddings_probe.csv"
DEFAULT_TEXTS_CSV = VAR_TMP_DIR / "variant_embeddings_texts.csv"
DEFAULT_ANNOTATION_DESC_PATH = VAR_TMP_DIR / "annotation.txt"

# Hash fallback dim
DEFAULT_DIM = 256

# ---------------- Text helpers ----------------
REC_SUFFIX = re.compile(r"_recorded$")

FEATURE_LABELS: Dict[str, str] = {}
GLOBAL_EMPTY_FEATURES: Set[str] = set()


def parse_annotation_labels(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\s*\*\s*`([^`]+)`:\s*(.+)", line)
                if m:
                    col = m.group(1).strip()
                    desc = m.group(2).strip()
                    mapping[col] = desc
    except Exception:
        pass
    return mapping


def _to_float(val: object, default: float = 0.0) -> float:
    try:
        v = float(pd.to_numeric(val, errors="coerce"))
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def _fmt_num(val: float, decimals: int = 3) -> str:
    if val == 0.0:
        return f"{0.0:.{decimals}f}"
    if abs(val) < 10 ** (-decimals) or abs(val) >= 1e4:
        return f"{val:.{decimals}e}"
    return f"{val:.{decimals}f}"


def _has_record(row: pd.Series, key: str) -> bool:
    k = f"{key}_recorded"
    if k in row.index:
        try:
            return int(_to_float(row[k], 0.0)) == 1
        except Exception:
            return False
    return _to_float(row.get(key, 0.0), 0.0) != 0.0


def label_of(col: str) -> str:
    if col in FEATURE_LABELS and FEATURE_LABELS[col]:
        desc = str(FEATURE_LABELS[col]).strip()
        desc = re.sub(r"[\.。:：;；]\s*$", "", desc)
        return desc
    return col.replace("_", " ")


def _is_string_like_column(df: pd.DataFrame, col: str) -> bool:
    s = df[col]
    # Heuristic: if most entries cannot be parsed as numbers, treat as string-like
    numeric = pd.to_numeric(s, errors="coerce")
    frac_numeric = float((~numeric.isna()).mean()) if len(s) else 0.0
    return frac_numeric < 0.7


def compute_global_empty_features(df: pd.DataFrame) -> Set[str]:
    empties: Set[str] = set()
    # 1) recorded flags imply base emptiness when always 0
    for col in df.columns:
        if col.endswith("_recorded"):
            base = col[:-9]
            s = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            if int(s.max()) == 0:
                empties.add(base)
    # 2) numeric and string-like columns
    for col in df.columns:
        if col.endswith("_recorded"):
            continue
        if col in ("ID", "gene_symbol"):
            # identifiers are never considered empty globally
            continue
        # String-like columns: empty if all blank / '.' / NaN
        if _is_string_like_column(df, col):
            vals = (df[col].astype(str).str.strip().fillna("")) if col in df.columns else pd.Series([])
            if not len(vals):
                empties.add(col)
                continue
            if (vals == "").all() or (vals == ".").all() or (vals.str.lower().isin(["na", "nan"]).all()):
                empties.add(col)
            continue
        # Numeric columns: empty if all zeros (or NaN -> 0)
        v = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float).to_numpy()
        if not np.any(v != 0.0):
            empties.add(col)
    return empties


def init_feature_globals(df: pd.DataFrame, annotation_path: Optional[Path] = None) -> None:
    global FEATURE_LABELS, GLOBAL_EMPTY_FEATURES
    if annotation_path is None:
        annotation_path = DEFAULT_ANNOTATION_DESC_PATH
    FEATURE_LABELS = parse_annotation_labels(annotation_path)
    GLOBAL_EMPTY_FEATURES = compute_global_empty_features(df)


# ---------------- Text builder ----------------
BASIC_FIELDS = {
    "ID",
    "Chr",
    "Start",
    "End",
    "Ref",
    "Alt",
    "Func.refGene",
    "Gene.refGene",
    "GeneDetail.refGene",
    "ExonicFunc.refGene",
    "AAChange.refGene",
}


def _strip_chr_prefix(ch: str) -> str:
    s = str(ch).strip()
    return s[3:] if s.lower().startswith("chr") else s


def _truthy(x: object) -> bool:
    s = str(x).strip().lower()
    if s in {"", ".", "0", "false", "no", "none", "nan"}:
        return False
    return s in {"1", "true", "yes", "y", "t"} or s.isnumeric() and float(s) > 0


def variant_location_sentence(row: pd.Series) -> Optional[str]:
    vid = str(row.get("ID", "")).strip()
    chr_ = str(row.get("Chr", "")).strip()
    start = str(row.get("Start", "")).strip()
    ref = str(row.get("Ref", "")).strip()
    alt = str(row.get("Alt", "")).strip()
    if not (chr_ and start and ref and alt):
        # Fallback to short header if insufficient fields
        parts: List[str] = []
        if vid:
            parts.append(f"Variant {vid}")
        loc = []
        if chr_:
            loc.append(chr_)
        if start:
            loc.append(start)
        if loc:
            parts.append(f"at {'-'.join(loc)}")
        change = []
        if ref:
            change.append(ref)
        if alt:
            change.append(alt)
        if change:
            parts.append(f"{'>' .join(change)}")
        header = (" ".join(parts) + ".") if parts else "Variant."
        return header
    ch_num = _strip_chr_prefix(chr_)
    base = f"{ch_num}-{start}-{ref}-{alt}"
    id_part = f" ({vid})" if vid else ""
    return (
        f"{base}{id_part} is located on Chromosome {ch_num} at position {start}, "
        f"with a reference allele of {ref} and an alternate allele of {alt}."
    )


def _safe_str(row: pd.Series, col: str) -> Optional[str]:
    if col not in row.index:
        return None
    v = str(row.get(col, "")).strip()
    if not v or v == ".":
        return None
    return v


def _truncate_text(s: str, max_len: Optional[int]) -> str:
    if max_len is None or max_len <= 0:
        return s
    if len(s) <= max_len:
        return s
    return (s[: max(0, max_len - 1)].rstrip()) + "…"


def row_to_text(row: pd.Series) -> str:
    sentences: List[str] = []
    # Header with standardized location sentence
    loc = variant_location_sentence(row)
    if loc:
        sentences.append(loc)

    # Functional descriptors (string-like)
    def _emit_str(col: str, label_first: bool = True) -> None:
        if col in GLOBAL_EMPTY_FEATURES:
            return
        v = str(row.get(col, "")).strip()
        if not v or v == ".":
            sentences.append(f"No value was found for {col} ({label_of(col)}) for this variant.")
            return
        lab = label_of(col)
        if label_first:
            sentences.append(f"{lab}: {v}.")
        else:
            sentences.append(f"{v} ({lab}).")

    _emit_str("Func.refGene")
    _emit_str("ExonicFunc.refGene")

    # If we have gene context, add an English sentence like "It is intronic in/near SH3TC2 gene(s)."
    gene_ctx = _safe_str(row, "Gene.refGene")
    if gene_ctx:
        sentences.append(f"It is {gene_ctx}.")
    else:
        sentences.append("No value was found for Gene.refGene (Associated gene) for this variant.")

    detail_ctx = _safe_str(row, "GeneDetail.refGene")
    if detail_ctx:
        sentences.append(f"Details: {detail_ctx}.")
    else:
        sentences.append("No value was found for GeneDetail.refGene (Gene detail) for this variant.")

    aa_ctx = _safe_str(row, "AAChange.refGene")
    if aa_ctx:
        sentences.append(f"AA change: {aa_ctx}.")
    else:
        sentences.append("No value was found for AAChange.refGene (AA change) for this variant.")

    # Numeric metrics and recorded-aware features
    def _rec_of(col: str) -> Optional[int]:
        rc = f"{col}_recorded"
        if rc in row.index:
            try:
                return int(_to_float(row.get(rc, 0.0), 0.0))
            except Exception:
                return 0
        return None

    canonical_numeric = [
        "gnomad40_exome_AF",
        "SIFT_score", "SIFT4G_score",
        "Polyphen2_HDIV_score", "Polyphen2_HVAR_score",
        "CADD_raw", "DANN_score",
        "REVEL_score", "PrimateAI_score",
        "MPC_score", "MVP_score", "VEST4_score",
        "dbscSNV_ADA_SCORE", "dbscSNV_RF_SCORE",
        "splice_raw",
        "GERP++_RS", "phyloP100way_vertebrate", "phastCons100way_vertebrate",
    ]

    # Example narrative enrichment for specific fields when present
    def _emit_cadd_phred_like() -> None:
        # Some datasets carry CADD raw; if Phred or derived score present under another name, extend here.
        cadd = row.get("CADD_raw", ".")
        if isinstance(cadd, str) and cadd.strip() == ".":
            sentences.append("No value was found for CADD_raw (CADD score) for this variant.")
            return
        v = _to_float(cadd, 0.0)
        sentences.append(f"It has a CADD raw score of {_fmt_num(v)}.")

    _emit_cadd_phred_like()

    def _emit_num(col: str) -> None:
        if col in GLOBAL_EMPTY_FEATURES:
            return
        lab = label_of(col)
        v_raw = row.get(col, ".")
        if isinstance(v_raw, str) and v_raw.strip() == ".":
            sentences.append(f"No value was found for {col} ({lab}) for this variant.")
            return
        rec = _rec_of(col)
        if rec is not None:
            if rec == 1:
                v = _to_float(v_raw, 0.0)
                sentences.append(f"{lab} is {_fmt_num(v)}.")
            else:
                sentences.append(f"No value was found for {col} ({lab}) for this variant.")
        else:
            v = _to_float(v_raw, 0.0)
            sentences.append(f"{lab} is {_fmt_num(v)}.")

    for k in canonical_numeric:
        if k in row.index:
            _emit_num(k)

    # Other features: iterate remaining columns for future extensibility
    excluded = set(BASIC_FIELDS) | set(canonical_numeric)
    extras_str: List[str] = []
    extras_num: List[str] = []
    for col in row.index:
        if col in excluded or REC_SUFFIX.search(col) or col in GLOBAL_EMPTY_FEATURES:
            continue
        v_raw = row.get(col, ".")
        if isinstance(v_raw, str) and v_raw.strip() == ".":
            # treat '.' as no value
            sentences.append(f"No value was found for {col} ({label_of(col)}) for this variant.")
            continue
        if _is_string_like_column(pd.DataFrame([row]), col):
            v = str(v_raw).strip()
            if v and v != ".":
                extras_str.append(f"{label_of(col)}: {v}")
        else:
            v = _to_float(v_raw, 0.0)
            if v != 0.0:
                extras_num.append(f"{label_of(col)} is {_fmt_num(v)}")

    if extras_str:
        sentences.append("Other recorded annotations: " + "; ".join(extras_str) + ".")
    if extras_num:
        sentences.append("Other recorded numeric features: " + "; ".join(extras_num) + ".")

    paragraph = " ".join(s for s in sentences if s)
    return paragraph if paragraph else "Variant."


# ---------------- Encoders ----------------
@dataclass
class EmbeddingResult:
    X: np.ndarray
    dim: int


class BaseEncoder:
    def encode(self, texts: List[str]) -> EmbeddingResult:
        raise NotImplementedError

    def name(self) -> str:
        return self.__class__.__name__


class HashEncoder(BaseEncoder):
    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        self.dim = dim
        self._word_re = re.compile(r"[A-Za-z0-9_\.\-\+:]+")

    def name(self) -> str:
        return f"hash:{self.dim}"

    def _tokenize(self, text: str) -> List[str]:
        return self._word_re.findall(text.lower())

    def _hash_index(self, token: str) -> int:
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(h, 16) % self.dim

    def _hash_sign(self, token: str) -> int:
        h = hashlib.sha1((token + "_sign").encode("utf-8")).hexdigest()
        return -1 if (int(h, 16) & 1) else 1

    def _weight(self, token: str) -> float:
        if "=" in token:
            _, v = token.split("=", 1)
            try:
                return float(v)
            except Exception:
                return 1.0
        try:
            return float(token)
        except Exception:
            return 1.0

    def encode(self, texts: List[str]) -> EmbeddingResult:
        X = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in self._tokenize(t):
                j = self._hash_index(tok)
                s = self._hash_sign(tok)
                w = self._weight(tok)
                X[i, j] += s * float(w)
        return EmbeddingResult(X=X, dim=self.dim)


class SentenceTransformersEncoder(BaseEncoder):
    def __init__(
        self,
        model_name_or_path: str,
        normalize: bool = True,
        batch_size: int = 32,
        device: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise RuntimeError("需要安装 sentence-transformers 才能使用该编码器。pip install sentence-transformers") from e
        self.model_name_or_path = model_name_or_path
        self.normalize = normalize
        self.batch_size = batch_size
        self.device = device
        self.trust_remote_code = trust_remote_code
        try:
            self.model = SentenceTransformer(model_name_or_path, device=device, trust_remote_code=trust_remote_code)
            # If the model exposes tokenizer / max_seq_length, we keep default; we'll handle text truncation upstream
            # but also align model max_seq_length if present later via a setter.
            self.max_seq_length: Optional[int] = None
        except OSError as oe:
            msg = (
                f"无法加载模型 {model_name_or_path}。如果在离线环境，请先将模型下载到本地，"
                f"并使用 --encoder st:/absolute/path/to/local_model 指定本地目录。"
            )
            raise RuntimeError(msg) from oe

    def name(self) -> str:
        dev = f" [{self.device}]" if self.device else ""
        return f"st:{self.model_name_or_path}{dev}"

    def encode(self, texts: List[str]) -> EmbeddingResult:
        # If an upstream max_seq_length hint was set on the encoder, try to set it on the model/tokenizer
        if getattr(self, "max_seq_length", None):
            try:
                if hasattr(self.model, "max_seq_length"):
                    self.model.max_seq_length = int(self.max_seq_length)  # type: ignore[attr-defined]
                elif hasattr(self.model, "tokenizer") and hasattr(self.model.tokenizer, "model_max_length"):
                    self.model.tokenizer.model_max_length = int(self.max_seq_length)  # type: ignore[attr-defined]
            except Exception:
                pass
        vecs = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )
        X = np.asarray(vecs, dtype=np.float32)
        return EmbeddingResult(X=X, dim=X.shape[1])


class OpenAIEncoder(BaseEncoder):
    def __init__(self, model: str = "text-embedding-3-large", batch_size: int = 64) -> None:
        try:
            import openai  # type: ignore
        except Exception as e:
            raise RuntimeError("需要安装 openai 并设置 OPENAI_API_KEY。") from e
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("未检测到 OPENAI_API_KEY 环境变量")
        self.model = model
        self.batch_size = batch_size
        self._client = openai

    def name(self) -> str:
        return f"openai:{self.model}"

    def encode(self, texts: List[str]) -> EmbeddingResult:
        all_vecs: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            resp = self._client.Embeddings.create(model=self.model, input=chunk)  # type: ignore
            for item in resp.data:
                all_vecs.append(item.embedding)
        X = np.asarray(all_vecs, dtype=np.float32)
        return EmbeddingResult(X=X, dim=X.shape[1])


# ---------------- Encoder builder ----------------


def _is_probable_path(s: str) -> bool:
    return ("/" in s) or ("\\" in s) or s.startswith(".") or s.startswith("/") or re.match(r"^[A-Za-z]:\\", s) is not None


def build_encoder(
    kind: str,
    dim: int,
    batch_size: int,
    device: Optional[str] = None,
    trust_remote_code: bool = False,
) -> BaseEncoder:
    if kind == "hash":
        return HashEncoder(dim=dim)

    def make_st(name: str) -> BaseEncoder:
        n = name.strip()
        if n.lower() in ("qwen", "qwen3", "qwen3-embedding-0.6b", "qwen/qwen3-embedding-0.6b"):
            n = "Qwen/Qwen3-Embedding-0.6B"
        needs_trust = trust_remote_code or ("qwen" in n.lower())
        return SentenceTransformersEncoder(
            model_name_or_path=n,
            normalize=True,
            batch_size=batch_size,
            device=device,
            trust_remote_code=needs_trust,
        )

    if kind.startswith("st:"):
        name = kind.split(":", 1)[1]
        return make_st(name or "sentence-transformers/all-MiniLM-L6-v2")
    if kind.startswith("openai:"):
        name = kind.split(":", 1)[1] or "text-embedding-3-large"
        return OpenAIEncoder(model=name, batch_size=batch_size)
    if _is_probable_path(kind):
        return make_st(kind)
    return make_st(kind or "sentence-transformers/all-MiniLM-L6-v2")


# ---------------- Probe (validation) ----------------


def ridge_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> Tuple[np.ndarray, float]:
    Xb = np.hstack([X, np.ones((X.shape[0], 1), dtype=X.dtype)])
    I = np.eye(Xb.shape[1], dtype=X.dtype)
    I[-1, -1] = 0.0
    w = np.linalg.pinv(Xb.T @ Xb + l2 * I) @ (Xb.T @ y)
    return w[:-1], w[-1]


def ridge_predict(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return X @ w + b


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if y_true.size else float("nan")


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def kfold_indices(n: int, k: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        te_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != i]) if k > 1 else idx
        splits.append((tr_idx, te_idx))
    return splits


# Build variant probe targets (simple):
# - For numeric columns, create regression targets
# - For recorded flags and for numeric > 0, create simple binary targets


def build_probe_targets(df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    clf_targets: Dict[str, np.ndarray] = {}
    reg_targets: Dict[str, np.ndarray] = {}

    def get_bin_from_record(col: str) -> Optional[np.ndarray]:
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(int)
        return s.to_numpy()

    def get_num(col: str) -> Optional[np.ndarray]:
        if col not in df.columns:
            return None
        if _is_string_like_column(df, col):
            return None
        s = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        return s.to_numpy()

    # Binary from recorded flags
    for col in [c for c in df.columns if c.endswith("_recorded")]:
        arr = get_bin_from_record(col)
        if arr is not None and arr.max() > 0:
            clf_targets[col] = arr

    # Simple >0 binary tasks for key numeric columns
    key_num = [
        "gnomad40_exome_AF", "CADD_raw", "DANN_score", "REVEL_score",
        "dbscSNV_ADA_SCORE", "dbscSNV_RF_SCORE", "splice_raw",
    ]
    for col in key_num:
        if col in df.columns:
            arr = (pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float) > 0).astype(int).to_numpy()
            if arr.max() > 0:
                clf_targets[f"{col}_gt0"] = arr

    # Regression targets for numeric columns that are not all zeros
    for col in df.columns:
        if col.endswith("_recorded"):
            continue
        arr = get_num(col)
        if arr is not None and np.any(arr != 0.0):
            reg_targets[col] = arr

    return clf_targets, reg_targets


# ---------------- Embedding pipeline ----------------


def run_embed(
    df: pd.DataFrame,
    encoder: BaseEncoder,
    output_csv: Path,
    output_npz: Path,
    texts_csv: Optional[Path] = None,
    target_dim: Optional[int] = 512,
    projection_seed: int = 42,
) -> Tuple[List[str], np.ndarray]:
    texts: List[str] = []
    ids: List[str] = []
    for _, row in df.iterrows():
        vid = str(row.get("ID", "")).strip()
        if not vid:
            # fallback identifier from position + alleles if ID missing
            chr_ = str(row.get("Chr", "")).strip()
            start = str(row.get("Start", "")).strip()
            ref = str(row.get("Ref", "")).strip()
            alt = str(row.get("Alt", "")).strip()
            vid = f"{chr_}:{start} {ref}>{alt}" if chr_ and start else "unknown"
        ids.append(vid)
        texts.append(row_to_text(row))

    if texts_csv is not None:
        texts_df = pd.DataFrame({"ID": ids, "text": texts})
        texts_csv.parent.mkdir(parents=True, exist_ok=True)
        texts_df.to_csv(texts_csv, index=False, encoding="utf-8-sig")

    print(f"Encoding with model: {encoder.name()}")

    # Encode with per-variant progress
    n = len(texts)
    X: np.ndarray
    if isinstance(encoder, SentenceTransformersEncoder):
        bs = max(1, int(getattr(encoder, "batch_size", 32)))
        chunks: List[np.ndarray] = []
        for start in range(0, n, bs):
            end = min(start + bs, n)
            vecs = encoder.model.encode(  # type: ignore[attr-defined]
                texts[start:end],
                batch_size=bs,
                normalize_embeddings=getattr(encoder, "normalize", True),
                convert_to_numpy=True,
            )
            arr = np.asarray(vecs, dtype=np.float32)
            chunks.append(arr)
            for off, _id in enumerate(ids[start:end]):
                i = start + off
                print(f"[{i+1}/{n}] {_id} encoded", flush=True)
        X = np.vstack(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)
    elif isinstance(encoder, HashEncoder):
        dim = getattr(encoder, "dim", DEFAULT_DIM)
        X = np.zeros((n, int(dim)), dtype=np.float32)
        for i, t in enumerate(texts):
            X[i] = encoder.encode([t]).X[0].astype(np.float32)
            print(f"[{i+1}/{n}] {ids[i]} encoded", flush=True)
    else:
        X = encoder.encode(texts).X.astype(np.float32)
        for i, _id in enumerate(ids):
            print(f"[{i+1}/{n}] {_id} encoded", flush=True)

    # Project to requested final dimension (e.g., 512)
    td = int(target_dim) if target_dim is not None and int(target_dim) > 0 else None
    if td is not None and X.size and X.shape[1] != td:
        rs = np.random.RandomState(projection_seed)
        W = rs.normal(loc=0.0, scale=1.0, size=(X.shape[1], td)).astype(np.float32)
        W /= max(1.0, float(np.sqrt(X.shape[1])))
        X = (X @ W).astype(np.float32)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        X = (X / norms).astype(np.float32)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({"ID": ids, "embedding_dim": [X.shape[1]] * len(ids)})
    for j in range(X.shape[1]):
        out_df[f"dim_{j}"] = X[:, j]
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, ids=np.array(ids, dtype=object), X=X, dim=np.array([X.shape[1]]))
    return ids, X


def run_embed_streaming(
    input_tsv: Path,
    encoder: BaseEncoder,
    output_csv: Path,
    output_npz: Path,
    texts_csv: Optional[Path] = None,
    max_variants: int = 50_000,
    batch_size: int = 8,
    target_dim: Optional[int] = 512,
    projection_seed: int = 42,
    chunksize: int = 1024,
    max_seq_len: Optional[int] = None,
) -> Tuple[List[str], np.ndarray]:
    """Stream rows without pre-counting; encode in small batches; stop exactly at max_variants.
    Writes CSV incrementally and NPZ at the end. Prints per-variant progress without total count.
    """
    # Initialize labels; do not attempt global emptiness in streaming mode
    global FEATURE_LABELS, GLOBAL_EMPTY_FEATURES
    FEATURE_LABELS = parse_annotation_labels(DEFAULT_ANNOTATION_DESC_PATH)
    GLOBAL_EMPTY_FEATURES = set()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if texts_csv is not None:
        texts_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"Encoding with model: {encoder.name()}")

    ids_all: List[str] = []
    X_parts: List[np.ndarray] = []

    header_written = output_csv.exists()
    texts_header_written = (texts_csv.exists() if texts_csv is not None else False)

    # Projection state (lazy-init once we see first vectors)
    proj_W: Optional[np.ndarray] = None
    final_dim: Optional[int] = None

    buf_ids: List[str] = []
    buf_texts: List[str] = []

    total = 0

    def flush_batch() -> None:
        nonlocal proj_W, final_dim, header_written, texts_header_written, total
        if not buf_texts:
            return
        # Limit to remaining budget to avoid overshoot
        remain = max(0, max_variants - total)
        if remain <= 0:
            return
        take = min(remain, len(buf_texts))
        to_ids = buf_ids[:take]
        to_texts = buf_texts[:take]
        # Encode current sub-batch
        res = encoder.encode(to_texts)
        vecs = np.asarray(res.X, dtype=np.float32)
        raw_dim = int(vecs.shape[1]) if vecs.size else 0
        # Setup projection if needed
        td = int(target_dim) if target_dim is not None and int(target_dim) > 0 else None
        if td is not None and raw_dim and raw_dim != td:
            if proj_W is None:
                rs = np.random.RandomState(projection_seed)
                proj_W = rs.normal(loc=0.0, scale=1.0, size=(raw_dim, td)).astype(np.float32)
                proj_W /= max(1.0, float(np.sqrt(raw_dim)))
                final_dim = td
            vecs = (vecs @ proj_W).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            vecs = (vecs / norms).astype(np.float32)
        else:
            final_dim = raw_dim
        # Append to accumulators
        X_parts.append(vecs)
        ids_all.extend(to_ids)

        # Write embeddings to CSV incrementally
        out_df = pd.DataFrame({"ID": list(to_ids), "embedding_dim": [vecs.shape[1]] * len(to_ids)})
        for j in range(vecs.shape[1]):
            out_df[f"dim_{j}"] = vecs[:, j]
        out_df.to_csv(
            output_csv,
            mode="a",
            header=not header_written,
            index=False,
            encoding="utf-8-sig",
        )
        header_written = True

        # Optionally write the texts CSV
        if texts_csv is not None:
            tdf = pd.DataFrame({"ID": list(to_ids), "text": list(to_texts)})
            tdf.to_csv(
                texts_csv,
                mode="a",
                header=not texts_header_written,
                index=False,
                encoding="utf-8-sig",
            )
            texts_header_written = True

        # Print per-variant progress (no total)
        for _id in to_ids:
            total += 1
            print(f"[{total}] {_id} encoded", flush=True)

        # Drop the consumed items, keep leftovers (if any) for next round
        del buf_ids[:take]
        del buf_texts[:take]

        # Best-effort CUDA cache trim per batch (optional)
        try:
            if isinstance(encoder, SentenceTransformersEncoder) and encoder.device and str(encoder.device).startswith("cuda"):
                import torch  # type: ignore
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except Exception:
            pass

    # Start streaming
    for chunk in pd.read_csv(input_tsv, sep="\t", dtype=object, chunksize=chunksize):
        chunk.columns = [str(c).strip() for c in chunk.columns]
        for _, row in chunk.iterrows():
            if total >= max_variants:
                break
            vid = str(row.get("ID", "")).strip()
            if not vid:
                chr_ = str(row.get("Chr", "")).strip()
                start = str(row.get("Start", "")).strip()
                ref = str(row.get("Ref", "")).strip()
                alt = str(row.get("Alt", "")).strip()
                vid = f"{chr_}:{start} {ref}>{alt}" if chr_ and start else "unknown"
            text = row_to_text(row)
            if max_seq_len is not None and max_seq_len > 0:
                text = _truncate_text(text, max_seq_len)
            buf_ids.append(vid)
            buf_texts.append(text)
            if len(buf_texts) >= max(1, int(batch_size)):
                flush_batch()
        if total >= max_variants:
            break
    # Flush any remaining, respecting cap
    flush_batch()

    # Stack and save NPZ
    X = np.vstack(X_parts) if X_parts else np.zeros((0, 0), dtype=np.float32)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, ids=np.array(ids_all, dtype=object), X=X, dim=np.array([X.shape[1]]))
    return ids_all, X


def run_probe(df: pd.DataFrame, X: np.ndarray, report_csv: Path, seed: int = 42, k_folds: int = 5) -> None:
    clf_targets, reg_targets = build_probe_targets(df)
    rows: List[Dict[str, object]] = []

    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True) + 1e-6
    Xn = (X - mu) / sigma
    n = Xn.shape[0]

    # Classification tasks
    for name, y in clf_targets.items():
        y = y.astype(np.float32)
        splits = kfold_indices(n, k=k_folds, seed=seed)
        accs: List[float] = []
        for tr_idx, te_idx in splits:
            if te_idx.size == 0 or tr_idx.size == 0:
                continue
            w, b = ridge_fit(Xn[tr_idx], y[tr_idx], l2=1.0)
            y_hat = ridge_predict(Xn[te_idx], w, b)
            y_pred = (y_hat >= 0.5).astype(int)
            accs.append(accuracy(y[te_idx].astype(int), y_pred))
        score = float(np.mean(accs)) if accs else float("nan")
        rows.append({"task": name, "type": "clf", "metric": "acc_kfold_mean", "score": score, "k": k_folds})

    # Regression tasks
    for name, y in reg_targets.items():
        y = y.astype(np.float32)
        splits = kfold_indices(n, k=k_folds, seed=seed)
        r2s: List[float] = []
        for tr_idx, te_idx in splits:
            if te_idx.size == 0 or tr_idx.size == 0:
                continue
            w, b = ridge_fit(Xn[tr_idx], y[tr_idx], l2=1.0)
            y_hat = ridge_predict(Xn[te_idx], w, b)
            r2s.append(r2_score(y[te_idx], y_hat))
        r2_mean = float(np.nanmean(r2s)) if r2s else float("nan")
        rows.append({"task": name, "type": "reg", "metric": "r2_kfold_mean", "score": r2_mean, "k": k_folds})

    rep = pd.DataFrame(rows, columns=["task", "type", "metric", "score", "k"]).sort_values(["type", "task", "metric"])
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(report_csv, index=False, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser(description="变异注释→文本→LLM 嵌入，并线性探针验证保真度")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT_TSV)
    ap.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    ap.add_argument("--output-npz", type=Path, default=DEFAULT_OUTPUT_NPZ)
    ap.add_argument("--encoder", type=str, default="st:Qwen/Qwen3-Embedding-0.6B", help="编码器：st:<hf-name或本地路径> | openai:<model> | hash")
    ap.add_argument("--dim", type=int, default=DEFAULT_DIM, help="hash 嵌入维度（仅 hash 生效）")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", type=str, default=None, help="PyTorch 设备，如 cuda:0 / cpu；默认自动")
    ap.add_argument("--trust-remote-code", action="store_true", help="允许 Hub 模型的自定义代码（Qwen 等需要）")
    ap.add_argument("--probe", action="store_true", help="运行线性探针验证")
    ap.add_argument("--probe-report", type=Path, default=DEFAULT_PROBE_REPORT)
    ap.add_argument("--texts-csv", type=Path, default=DEFAULT_TEXTS_CSV, help="输出每个样本的文本化特征")
    ap.add_argument("--hf-endpoint", type=str, default="https://hf-mirror.com/", help="Hugging Face 镜像基础 URL；设为 'none' 跳过")
    ap.add_argument("--max-variants", type=int, default=50_000, help="最多处理的变异数量；超过则停止（不预扫描）")
    ap.add_argument("--max-seq-len", type=int, default=None, help="可选：限制文本最大长度以缓解显存/内存；None 表示不截断")
    ap.add_argument("--chunksize", type=int, default=1024, help="pd.read_csv 的 chunksize（流式模式）")
    ap.add_argument("--stream", dest="stream", action="store_true", default=True, help="启用流式处理（默认）")
    ap.add_argument("--no-stream", dest="stream", action="store_false", help="禁用流式，改为一次性加载")
    args = ap.parse_args()

    # HF mirror
    if args.hf_endpoint and args.hf_endpoint.lower() != "none":
        os.environ.setdefault("HF_ENDPOINT", args.hf_endpoint.rstrip("/"))
        os.environ.setdefault("HUGGINGFACE_HUB_ENDPOINT", args.hf_endpoint.rstrip("/"))

    enc = build_encoder(
        args.encoder,
        dim=args.dim,
        batch_size=args.batch_size,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    # Pass max_seq_len hint to ST encoder so it can align tokenizer/model if possible
    if hasattr(enc, "max_seq_length") and args.max_seq_len:
        try:
            setattr(enc, "max_seq_length", int(args.max_seq_len))
        except Exception:
            pass
    print(f"Using text-embedding model: {enc.name()}")

    if args.stream:
        # Streaming path: do not pre-load DataFrame or pre-count
        ids, X = run_embed_streaming(
            input_tsv=args.input,
            encoder=enc,
            output_csv=args.output_csv,
            output_npz=args.output_npz,
            texts_csv=args.texts_csv,
            max_variants=args.max_variants,
            batch_size=args.batch_size,
            target_dim=512,
            projection_seed=42,
            chunksize=args.chunksize,
            max_seq_len=args.max_seq_len,
        )
        if args.probe:
            print("Probe is not supported in streaming mode without holding the full DataFrame; rerun with --no-stream if needed.")
        print(f"Embeddings saved: {args.output_csv} | {args.output_npz}; shape=({len(ids)}, {X.shape[1]})")
        return 0

    # Non-streaming legacy path
    # Read TSV fully (may use significant memory)
    df = pd.read_csv(args.input, sep="\t", dtype=object)
    df.columns = [str(c).strip() for c in df.columns]
    if "ID" not in df.columns and "Chr" not in df.columns:
        raise ValueError("输入文件至少应包含 ID 或 (Chr, Start, End) 列")

    # Hard cap by slicing to the first N rows
    n_rows = len(df)
    if n_rows > args.max_variants:
        print(f"Input has {n_rows} variants; capping to first {args.max_variants}.")
        df = df.iloc[: args.max_variants].copy()

    # Init labels and global emptiness
    init_feature_globals(df, annotation_path=DEFAULT_ANNOTATION_DESC_PATH)

    ids, X = run_embed(
        df,
        enc,
        output_csv=args.output_csv,
        output_npz=args.output_npz,
        texts_csv=args.texts_csv,
    )

    if args.probe:
        run_probe(df, X, report_csv=args.probe_report, seed=42, k_folds=5)
        print(f"Probe report written to: {args.probe_report}")

    print(f"Embeddings saved: {args.output_csv} | {args.output_npz}; shape=({len(ids)}, {X.shape[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

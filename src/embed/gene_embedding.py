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
BASE_DIR_WIN = Path(r"E:\外显率预测课题\基因背景网络\KGPEN")
BASE_DIR = BASE_DIR_WIN if BASE_DIR_WIN.exists() else Path(__file__).resolve().parents[1] / "KGPEN"
TMP_DIR = Path(__file__).resolve().parent / "embedding_tmp"
DEFAULT_INPUT_XLSX = BASE_DIR / "annotation" / "gene_annotation_results.xlsx"
DEFAULT_OUTPUT_CSV = Path(__file__).resolve().parent / "embedding_tmp" / "gene_embeddings_512.csv"
DEFAULT_OUTPUT_NPZ = Path(__file__).resolve().parent / "embedding_tmp" / "gene_embeddings_512.npz"
DEFAULT_PROBE_REPORT = Path(__file__).resolve().parent / "embedding_tmp" / "gene_embeddings_probe_512.csv"
DEFAULT_TEXTS_CSV = Path(__file__).resolve().parent / "embedding_tmp" / "gene_embeddings_texts_512.csv"

# Hash fallback dim
DEFAULT_DIM = 256

# ---------------- Text builder ----------------
REC_SUFFIX = re.compile(r"_recorded$")

# Annotation metadata and dataset-wide emptiness
DEFAULT_ANNOTATION_DESC_PATH = Path(__file__).resolve().parent / "embedding_tmp" / "annotation.txt"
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


def compute_global_empty_features(df: pd.DataFrame) -> Set[str]:
    empties: Set[str] = set()
    for col in df.columns:
        if col.endswith("_recorded"):
            base = col[:-9]
            s = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            if int(s.max()) == 0:
                empties.add(base)
    for col in df.columns:
        if col == "gene_symbol" or col.endswith("_recorded"):
            continue
        if col in ("pli_score", "loeuf_score"):
            if "pLI_recorded" in df.columns:
                s = pd.to_numeric(df["pLI_recorded"], errors="coerce").fillna(0).astype(int)
                if int(s.max()) == 0:
                    empties.add(col)
                continue
            if "pli_loeuf_recorded" in df.columns:
                s = pd.to_numeric(df["pli_loeuf_recorded"], errors="coerce").fillna(0).astype(int)
                if int(s.max()) == 0:
                    empties.add(col)
                continue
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


def _to_float(val: object, default: float = 0.0) -> float:
    try:
        v = float(pd.to_numeric(val, errors="coerce"))
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def _fmt_num(val: float, decimals: int = 3) -> str:
    """保留极小值与极大值的科学计数法，避免被 .3f 抹成 0.000。"""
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


def row_to_text(row: pd.Series) -> str:
    gene = str(row.get("gene_symbol", "")).strip()
    sentences: List[str] = []

    if gene:
        sentences.append(f"Gene {gene} is annotated as follows.")

    def _rec_of(col: str) -> Optional[int]:
        rc = f"{col}_recorded"
        if rc in row.index:
            try:
                return int(_to_float(row.get(rc, 0.0), 0.0))
            except Exception:
                return 0
        return None

    # 1. Expression (recorded-aware when flags exist)
    expr_cols = ["GTEx_MEAN", "CENTRAL_NERVOUS_SYSTEM_MEAN", "BrainSpan_MEAN"]
    for col in expr_cols:
        if col in GLOBAL_EMPTY_FEATURES:
            continue
        lab = label_of(col)
        rec = _rec_of(col)
        if rec is not None:
            if rec == 1:
                v = _to_float(row.get(col, 0.0), 0.0)
                sentences.append(f"{lab} is {_fmt_num(v)}.")
            else:
                sentences.append(f"No value was found for {col} ({lab}) for this gene.")
        else:
            v = _to_float(row.get(col, 0.0), 0.0)
            sentences.append(f"{lab} is {_fmt_num(v)}.")

    # 2. Promoter methylation
    if "promoter_methylation" not in GLOBAL_EMPTY_FEATURES:
        pm = _to_float(row.get("promoter_methylation", 0.0), 0.0)
        sentences.append(f"{label_of('promoter_methylation')} is {_fmt_num(pm)}.")

    # 3. pLI / LOEUF constraint metrics
    skip_pli_loeuf = (
        "pLI" in GLOBAL_EMPTY_FEATURES
        and "pli_score" in GLOBAL_EMPTY_FEATURES
        and "loeuf_score" in GLOBAL_EMPTY_FEATURES
    )
    if not skip_pli_loeuf:
        pli_rec = _rec_of("pLI")
        pli = _to_float(row.get("pli_score", 0.0), 0.0)
        loeuf = _to_float(row.get("loeuf_score", 0.0), 0.0)
        pLI_val = _to_float(row.get("pLI", 0.0), 0.0)
        if pli_rec is not None:
            if pli_rec == 1:
                sentences.append(
                    f"pli_score ({label_of('pli_score')}) is {_fmt_num(pli)}, "
                    f"pLI ({label_of('pLI')}) is {_fmt_num(pLI_val)}, "
                    f"and loeuf_score ({label_of('loeuf_score')}) is {_fmt_num(loeuf)}."
                )
            else:
                sentences.append("No values were found for pLI/LOEUF for this gene.")
        elif _has_record(row, "pli_loeuf"):
            sentences.append(
                f"pli_score ({label_of('pli_score')}) is {_fmt_num(pli)} "
                f"and loeuf_score ({label_of('loeuf_score')}) is {_fmt_num(loeuf)}."
            )

    # 4. Intolerance / constraint metrics
    intolerance_keys = [
        "GDI", "GDI_Phred", "Domino", "s_het", "mis_z", "RVIS", "LoFtool",
        "Aggarwala_Gene_Score", "UNEECON_G", "oe_mis", "oe_syn", "oe_lof", "oe_lof_upper",
    ]
    for k in intolerance_keys:
        if k in GLOBAL_EMPTY_FEATURES:
            continue
        lab = label_of(k)
        rec = _rec_of(k)
        if rec is not None:
            if rec == 1:
                v = _to_float(row.get(k, 0.0), 0.0)
                sentences.append(f"{lab} is {_fmt_num(v)}.")
            else:
                sentences.append(f"No value was found for {k} for this gene.")
        else:
            v = _to_float(row.get(k, 0.0), 0.0)
            sentences.append(f"{lab} is {_fmt_num(v)}.")

    # 5. Dosage sensitivity / HI / TS
    dosage_keys = ["GHIS", "Haploinsufficiency_Predictions", "HI_Score", "TS_Score"]
    for k in dosage_keys:
        if k in GLOBAL_EMPTY_FEATURES:
            continue
        lab = label_of(k)
        rec = _rec_of(k)
        if rec is not None:
            if rec == 1:
                v = _to_float(row.get(k, 0.0), 0.0)
                sentences.append(f"{lab} is {_fmt_num(v)}.")
            else:
                sentences.append(f"No value was found for {k} for this gene.")
        else:
            v = _to_float(row.get(k, 0.0), 0.0)
            sentences.append(f"{lab} is {_fmt_num(v)}.")

    # 6. Non-coding RNA regulation (miRNA)
    if "mirna_target_count" not in GLOBAL_EMPTY_FEATURES or "mirna_max_strength" not in GLOBAL_EMPTY_FEATURES:
        mtc = int(_to_float(row.get("mirna_target_count", 0.0), 0.0))
        mms = _to_float(row.get("mirna_max_strength", 0.0), 0.0)
        sentences.append(
            f"In non-coding RNA regulation, there are approximately {mtc} predicted miRNA target sites "
            f"({label_of('mirna_target_count')}), with a maximum interaction strength of {_fmt_num(mms)}."
        )

    # 7. Resilience / aRMAE / paralog / complementation
    if "is_armae" not in GLOBAL_EMPTY_FEATURES:
        armae_v = int(_to_float(row.get("is_armae", 0.0), 0.0))
        sentences.append(f"{label_of('is_armae')} is {armae_v}.")
    if "paralog_compensation" not in GLOBAL_EMPTY_FEATURES:
        pc = _to_float(row.get("paralog_compensation", 0.0), 0.0)
        sentences.append(f"{label_of('paralog_compensation')} is {_fmt_num(pc)}.")
    if "intragenic_complementation" not in GLOBAL_EMPTY_FEATURES:
        ic = int(_to_float(row.get("intragenic_complementation", 0.0), 0.0))
        sentences.append(f"{label_of('intragenic_complementation')} is {ic}.")

    # 8. Remaining non-zero numeric features (excluding pLI already included above)
    excluded = {
        "gene_symbol", "pLI",
        "promoter_methylation", "pli_score", "loeuf_score",
        "GTEx_MEAN", "CENTRAL_NERVOUS_SYSTEM_MEAN", "BrainSpan_MEAN",
        "mirna_target_count", "mirna_max_strength",
        "paralog_compensation", "intragenic_complementation", "is_armae",
        *intolerance_keys,
        *dosage_keys,
    }
    extras: List[str] = []
    for col in row.index:
        if col in excluded or REC_SUFFIX.search(col) or col in GLOBAL_EMPTY_FEATURES:
            continue
        v = _to_float(row.get(col, 0.0), 0.0)
        if v != 0.0:
            extras.append(f"{label_of(col)} is {_fmt_num(v)}")
    if extras:
        sentences.append("Other recorded features: " + "; ".join(extras) + ".")

    paragraph = " ".join(s for s in sentences if s)
    return paragraph if paragraph else (f"Gene {gene}." if gene else "")


# ---------------- Encoders ----------------
def pearsonr_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)
    if y_true.size == 0 or y_pred.size == 0:
        return float("nan")
    yt = y_true - y_true.mean()
    yp = y_pred - y_pred.mean()
    num = float(np.sum(yt * yp))
    den = float(np.sqrt(np.sum(yt ** 2)) * np.sqrt(np.sum(yp ** 2)))
    if den == 0.0:
        return float("nan")
    return num / den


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
def train_test_split(n: int, test_ratio: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    t = int(n * (1 - test_ratio))
    return idx[:t], idx[t:]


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


def stratified_kfold_indices(y: np.ndarray, k: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    classes = np.unique(y)
    if classes.size < 2:
        return kfold_indices(len(y), k, seed)
    per_class_splits = {}
    for c in classes:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        per_class_splits[c] = np.array_split(idx_c, k)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        te_parts = [per_class_splits[c][i] for c in classes if len(per_class_splits[c]) > i]
        if not te_parts:
            continue
        te_idx = np.concatenate(te_parts)
        mask = np.ones(len(y), dtype=bool)
        mask[te_idx] = False
        tr_idx = np.where(mask)[0]
        splits.append((tr_idx, te_idx))
    if not splits:
        splits = kfold_indices(len(y), k, seed)
    return splits


def build_probe_targets(df: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    clf_targets: Dict[str, np.ndarray] = {}
    reg_targets: Dict[str, np.ndarray] = {}

    def get_bin(col: str) -> Optional[np.ndarray]:
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(int)
        return s.to_numpy()

    def get_num(col: str) -> Optional[np.ndarray]:
        if col not in df.columns:
            return None
        s = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        return s.to_numpy()

    for col in [
        "is_armae", "intragenic_complementation", "GTEx_MEAN_recorded", "CENTRAL_NERVOUS_SYSTEM_MEAN_recorded",
        "BrainSpan_MEAN_recorded", "GDI_recorded", "GDI_Phred_recorded", "Domino_recorded", "s_het_recorded",
        "pLI_recorded", "mis_z_recorded", "RVIS_recorded", "LoFtool_recorded", "Aggarwala_Gene_Score_recorded",
        "UNEECON_G_recorded", "oe_mis_recorded", "oe_syn_recorded", "oe_lof_recorded", "oe_lof_upper_recorded",
        "GHIS_recorded", "Haploinsufficiency_Predictions_recorded", "HI_Score_recorded", "TS_Score_recorded",
    ]:
        arr = get_bin(col)
        if arr is not None and arr.max() > 0:
            clf_targets[col] = arr

    if "paralog_compensation" in df.columns:
        arr = (pd.to_numeric(df["paralog_compensation"], errors="coerce").fillna(0.0).astype(float) > 0).astype(int).to_numpy()
        clf_targets["paralog_compensation_gt0"] = arr
    if "promoter_methylation" in df.columns:
        arr = (pd.to_numeric(df["promoter_methylation"], errors="coerce").fillna(0.0).astype(float) > 0).astype(int).to_numpy()
        clf_targets["promoter_methylation_gt0"] = arr

    for col in [
        "promoter_methylation", "pli_score", "loeuf_score", "GTEx_MEAN", "CENTRAL_NERVOUS_SYSTEM_MEAN", "BrainSpan_MEAN",
        "GDI", "UNEECON_G", "oe_mis", "oe_syn", "oe_lof", "oe_lof_upper",
    ]:
        arr = get_num(col)
        if arr is not None and np.any(arr != 0.0):
            reg_targets[col] = arr

    return clf_targets, reg_targets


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
    genes: List[str] = []
    for _, row in df.iterrows():
        genes.append(str(row["gene_symbol"]))
        texts.append(row_to_text(row))

    if texts_csv is not None:
        texts_df = pd.DataFrame({"gene_symbol": genes, "text": texts})
        texts_csv.parent.mkdir(parents=True, exist_ok=True)
        texts_df.to_csv(texts_csv, index=False, encoding="utf-8-sig")

    print(f"Encoding with model: {encoder.name()}")

    # Encode with per-gene progress. Keep outputs identical; stream progress by gene.
    n = len(texts)
    X: np.ndarray
    if isinstance(encoder, SentenceTransformersEncoder):
        # Batch with the underlying model for performance, print per-gene after each batch.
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
            for off, g in enumerate(genes[start:end]):
                i = start + off
                print(f"[{i+1}/{n}] {g} encoded", flush=True)
        X = np.vstack(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)
    elif isinstance(encoder, HashEncoder):
        # Encode one-by-one (cheap) and print progress per gene.
        dim = getattr(encoder, "dim", DEFAULT_DIM)
        X = np.zeros((n, int(dim)), dtype=np.float32)
        for i, t in enumerate(texts):
            X[i] = encoder.encode([t]).X[0].astype(np.float32)
            print(f"[{i+1}/{n}] {genes[i]} encoded", flush=True)
    else:
        # Fallback: encode in whatever way the encoder supports, then emit per-gene lines.
        X = encoder.encode(texts).X.astype(np.float32)
        for i, g in enumerate(genes):
            print(f"[{i+1}/{n}] {g} encoded", flush=True)

    # Project to the requested final dimension (e.g., 512) deterministically.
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
    out_df = pd.DataFrame({"gene_symbol": genes, "embedding_dim": [X.shape[1]] * len(genes)})
    for j in range(X.shape[1]):
        out_df[f"dim_{j}"] = X[:, j]
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, genes=np.array(genes, dtype=object), X=X, dim=np.array([X.shape[1]]))
    return genes, X


def run_probe(df: pd.DataFrame, X: np.ndarray, report_csv: Path, seed: int = 42, k_folds: int = 5) -> None:
    clf_targets, reg_targets = build_probe_targets(df)
    rows: List[Dict[str, object]] = []

    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True) + 1e-6
    Xn = (X - mu) / sigma
    n = Xn.shape[0]

    for name, y in clf_targets.items():
        y = y.astype(np.float32)
        splits = stratified_kfold_indices(y, k=k_folds, seed=seed)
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

    for name, y in reg_targets.items():
        y = y.astype(np.float32)
        splits = kfold_indices(n, k=k_folds, seed=seed)
        r2s: List[float] = []
        cors: List[float] = []
        for tr_idx, te_idx in splits:
            if te_idx.size == 0 or tr_idx.size == 0:
                continue
            w, b = ridge_fit(Xn[tr_idx], y[tr_idx], l2=1.0)
            y_hat = ridge_predict(Xn[te_idx], w, b)
            r2s.append(r2_score(y[te_idx], y_hat))
            cors.append(pearsonr_safe(y[te_idx], y_hat))
        r2_mean = float(np.nanmean(r2s)) if r2s else float("nan")
        r_mean = float(np.nanmean(cors)) if cors else float("nan")
        rows.append({"task": name, "type": "reg", "metric": "r2_kfold_mean", "score": r2_mean, "k": k_folds})
        rows.append({"task": name, "type": "reg", "metric": "pearson_r_kfold_mean", "score": r_mean, "k": k_folds})

    rep = pd.DataFrame(rows, columns=["task", "type", "metric", "score", "k"]).sort_values(["type", "task", "metric"])
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    rep.to_csv(report_csv, index=False, encoding="utf-8-sig")


def main() -> int:
    ap = argparse.ArgumentParser(description="基因注释→文本→LLM 嵌入，并线性探针验证保真度")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT_XLSX)
    ap.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    ap.add_argument("--output-npz", type=Path, default=DEFAULT_OUTPUT_NPZ)
    ap.add_argument("--encoder", type=str, default="st:Qwen/Qwen3-Embedding-0.6B", help="编码器：st:<hf-name或本地路径> | openai:<model> | hash")
    ap.add_argument("--dim", type=int, default=DEFAULT_DIM, help="hash 嵌入维度（仅 hash 生效）")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=str, default=None, help="PyTorch 设备，如 cuda:0 / cpu；默认自动")
    ap.add_argument("--trust-remote-code", action="store_true", help="允许 Hub 模型的自定义代码（Qwen 等需要）")
    ap.add_argument("--probe", action="store_true", help="运行线性探针验证")
    ap.add_argument("--probe-report", type=Path, default=DEFAULT_PROBE_REPORT)
    ap.add_argument("--probe-k", type=int, default=5, help="探针的K折数量（分类分层K折，回归普通K折）")
    ap.add_argument("--texts-csv", type=Path, default=DEFAULT_TEXTS_CSV, help="输出每个样本的文本化特征")
    ap.add_argument("--hf-endpoint", type=str, default="https://hf-mirror.com/", help="Hugging Face 镜像基础 URL；设为 'none' 跳过")
    args = ap.parse_args()

    df = pd.read_excel(args.input, dtype=object)
    df.columns = [str(c).strip() for c in df.columns]
    if "gene_symbol" not in df.columns:
        raise ValueError("输入文件缺少 gene_symbol 列")

    init_feature_globals(df, annotation_path=DEFAULT_ANNOTATION_DESC_PATH)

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
    print(f"Using text-embedding model: {enc.name()}")

    genes, X = run_embed(
        df,
        enc,
        output_csv=args.output_csv,
        output_npz=args.output_npz,
        texts_csv=args.texts_csv,
    )

    if args.probe:
        run_probe(df, X, report_csv=args.probe_report, seed=42, k_folds=args.probe_k)
        print(f"Probe report written to: {args.probe_report}")

    print(f"Embeddings saved: {args.output_csv} | {args.output_npz}; shape=({len(genes)}, {X.shape[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score, balanced_accuracy_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
VAR_TMP_DIR = REPO_ROOT / "tmp_code" / "embedding_tmp_variant"
DEFAULT_EMBED_CSV = VAR_TMP_DIR / "variant_embeddings.csv"
DEFAULT_TEXTS_CSV = VAR_TMP_DIR / "variant_embeddings_texts.csv"
DEFAULT_INPUT_TSV = VAR_TMP_DIR / "tmp_var.tsv"


def extract_ref(label: str) -> str | None:
    s = str(label).strip()
    if not s:
        return None
    # 0) 下划线样式：..._<REF>_<ALT>
    m0 = re.search(r"_([ACGTN]+)_([ACGTN]+)$", s, flags=re.IGNORECASE)
    if m0:
        return m0.group(1).upper()
    # 1) 通用分隔：A>T、A/T、A|T、A-T
    m = re.search(r"([ACGTN])\s*[-/|>]\s*([ACGTN])", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # 2) 坐标+碱基：chr1:12345 A T 或 1-12345-A-T
    m2 = re.search(r"(?:chr)?(?:[0-9]{1,2}|x|y|mt)[:\- ]\s*\d+[-: ]([ACGTN]+)[-: ]([ACGTN]+)", s, flags=re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return None


def normalize_ref_label(ref: str) -> str:
    b = str(ref).upper()
    return b if b in {"A", "C", "G", "T"} else "OTHER"


def parse_ref_from_text(text: str) -> str | None:
    if not isinstance(text, str):
        return None
    # Expect sentence like: "with a reference allele of A and an alternate allele of T."
    m = re.search(r"reference allele of\s+([ACGTN])", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def plot_confusion_matrices(cm: np.ndarray, labels: list[str]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("无法导入 matplotlib，跳过图形绘制。")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # 计数矩阵
    im0 = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title("混淆矩阵（计数）")
    axes[0].set_xlabel("预测")
    axes[0].set_ylabel("真实")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_xticklabels(labels)
    axes[0].set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    # 行归一化矩阵（百分比）
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    norm = (cm / row_sums) * 100.0
    im1 = axes[1].imshow(norm, cmap="Oranges", vmin=0, vmax=100)
    axes[1].set_title("混淆矩阵（行归一化，%）")
    axes[1].set_xlabel("预测")
    axes[1].set_ylabel("真实")
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_yticks(range(len(labels)))
    axes[1].set_xticklabels(labels)
    axes[1].set_yticklabels(labels)
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            axes[1].text(j, i, f"{norm[i, j]:.1f}%", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    try:
        plt.show()
    except Exception:
        print("无法显示图形（可能无显示环境），已跳过。")


def plot_auc_curves(y_true: np.ndarray, prob_aligned: np.ndarray, labels: list[str]) -> None:
    """按 One-vs-Rest 绘制每个类别的 ROC 曲线。
    参数：
      - y_true: 测试集真实标签（字符串数组），其取值集合应与 labels 对齐
      - prob_aligned: 预测概率矩阵，列顺序与 labels 一致
      - labels: 参与绘图的类别顺序
    """
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("无法导入 matplotlib，跳过 AUC 曲线绘制。")
        return

    # 二值化标签到与 labels 相同的顺序
    y_bin = label_binarize(y_true, classes=labels)
    if y_bin.shape[1] != prob_aligned.shape[1]:
        print("AUC 曲线绘制跳过：标签与概率维度不一致。")
        return

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    any_plotted = False
    for i, lab in enumerate(labels):
        yi = y_bin[:, i]
        # 若该列没有正样本或负样本，无法绘制 ROC
        if yi.max() == yi.min():
            print(f"类别 {lab} 无法绘制 ROC（样本单一）。")
            continue
        fpr, tpr, _ = roc_curve(yi, prob_aligned[:, i])
        auc_i = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.5, label=f"{lab} (AUC={auc_i:.3f})")
        any_plotted = True

    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", lw=1)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("每类 ROC 曲线（One-vs-Rest）")
    ax.legend(loc="lower right")
    fig.tight_layout()

    if not any_plotted:
        print("无可绘制的 ROC 曲线（可能各类别样本不足）。")
        return

    try:
        plt.show()
    except Exception:
        print("无法显示图形（可能无显示环境），已跳过。")


def load_embeddings(csv_path: Path, texts_csv: Path | None = None, input_tsv: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    if "ID" not in df.columns:
        raise ValueError("CSV 必须包含 'ID' 列")
    dim_cols = [c for c in df.columns if c.startswith("dim_")]
    if not dim_cols:
        raise ValueError("未找到 'dim_*' 列")
    X = df[dim_cols].to_numpy(dtype=np.float32)

    # 初次尝试：从 ID 提取 Ref
    y_raw = df["ID"].astype(str).tolist()
    y = [extract_ref(v) for v in y_raw]

    # 统一到 5 类（A/C/G/T/OTHER）
    y = [normalize_ref_label(v) if v is not None else None for v in y]

    # 第二步：如有 texts CSV，联接并从文本解析 Ref
    if texts_csv is not None and Path(texts_csv).exists():
        try:
            tdf = pd.read_csv(texts_csv)
            if "ID" in tdf.columns and "text" in tdf.columns:
                id_to_text = dict(zip(tdf["ID"].astype(str), tdf["text"].astype(str)))
                for i, vid in enumerate(df["ID"].astype(str)):
                    if y[i] is None and vid in id_to_text:
                        found = parse_ref_from_text(id_to_text[vid])
                        if found is not None:
                            y[i] = normalize_ref_label(found)
        except Exception:
            pass

    # 第三步：如仍缺失，尝试从原始 TSV 通过 ID 直接映射 Ref
    if input_tsv is not None and Path(input_tsv).exists():
        try:
            sdf = pd.read_csv(input_tsv, sep="\t", dtype=object)
            if "ID" in sdf.columns and "Ref" in sdf.columns:
                id_to_ref = dict(zip(sdf["ID"].astype(str), sdf["Ref"].astype(str)))
                for i, vid in enumerate(df["ID"].astype(str)):
                    if y[i] is None and vid in id_to_ref:
                        base = str(id_to_ref[vid]).strip().upper()
                        if base:
                            y[i] = normalize_ref_label(base)
        except Exception:
            pass

    mask = np.array([lab is not None for lab in y])
    X = X[mask]
    y = np.array([lab for lab in y if lab is not None], dtype=object)
    return X, y


def select_subset(X: np.ndarray, y: np.ndarray, subset_n: int, seed: int = 42):
    n = len(y)
    if subset_n is None or subset_n <= 0 or subset_n >= n:
        return X, y
    sss = StratifiedShuffleSplit(n_splits=1, train_size=subset_n, random_state=seed)
    for sub_idx, _ in sss.split(np.zeros(n), y):
        return X[sub_idx], y[sub_idx]
    return X, y


def split_train_test_ratio(X: np.ndarray, y: np.ndarray, test_ratio: float, seed: int = 42):
    test_ratio = float(test_ratio)
    if test_ratio <= 0.0:
        return X, y, X[:0], y[:0]
    if test_ratio >= 1.0:
        return X[:0], y[:0], X, y
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    for tr_idx, te_idx in sss.split(np.zeros(len(y)), y):
        return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]
    return X[:0], y[:0], X[:0], y[:0]


def select_balanced_equal(X: np.ndarray, y: np.ndarray, subset_n: int | None, seed: int = 42):
    rng = np.random.RandomState(seed)
    classes = ["A", "C", "G", "T"]
    idx_by_cls = {c: np.where(y == c)[0] for c in classes}
    for c in classes:
        if idx_by_cls[c].size == 0:
            raise SystemExit(f"无法平衡：类别 {c} 样本为 0。")
    min_count = min(idx_by_cls[c].size for c in classes)
    if subset_n is not None and subset_n > 0:
        per_cls = subset_n // len(classes)
        per_cls = min(per_cls, min_count)
        if per_cls <= 0:
            raise SystemExit("可用样本不足以进行平衡抽样。")
    else:
        per_cls = min_count
    sel_idx = []
    for c in classes:
        idx = idx_by_cls[c]
        sel = rng.choice(idx, size=per_cls, replace=False)
        sel_idx.append(sel)
    sel_idx = np.concatenate(sel_idx)
    rng.shuffle(sel_idx)
    return X[sel_idx], y[sel_idx], per_cls


def split_train_test_balanced_equal(X: np.ndarray, y: np.ndarray, test_ratio: float, seed: int = 42):
    rng = np.random.RandomState(seed)
    classes = ["A", "C", "G", "T"]
    tr_idx_all, te_idx_all = [], []
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = idx.size
        if n < 2 and test_ratio > 0:
            raise SystemExit("每类样本少于 2，无法进行训练/测试划分。")
        n_te = int(np.floor(n * test_ratio))
        n_te = max(1, min(n - 1, n_te)) if test_ratio > 0 else 0
        te_idx_all.append(idx[:n_te])
        tr_idx_all.append(idx[n_te:])
    tr_idx = np.concatenate(tr_idx_all)
    te_idx = np.concatenate(te_idx_all) if any(len(a) > 0 for a in te_idx_all) else np.array([], dtype=int)
    rng.shuffle(tr_idx)
    if te_idx.size:
        rng.shuffle(te_idx)
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]


def main() -> int:
    ap = argparse.ArgumentParser(description="随机森林验证：用变异嵌入预测参考碱基（Ref）")
    ap.add_argument("--csv", type=Path, default=DEFAULT_EMBED_CSV, help="variant_embeddings.csv 路径")
    ap.add_argument("--texts-csv", type=Path, default=DEFAULT_TEXTS_CSV, help="可选：variant_embeddings_texts.csv 路径")
    ap.add_argument("--input-tsv", type=Path, default=DEFAULT_INPUT_TSV, help="可选：原始变异 TSV（用于补充 Ref 标签）")
    ap.add_argument("--subset-n", type=int, default=40000, help="抽样得到的总样本数（四类均等）；<=0 表示不抽样")
    ap.add_argument("--test-ratio", type=float, default=0.3, help="测试集比例（四类均等划分），默认 0.3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--plot", dest="plot", action="store_true", default=True, help="绘制图形（默认开启）")
    ap.add_argument("--no-plot", dest="plot", action="store_false", help="关闭图形绘制")
    args = ap.parse_args()

    X, y = load_embeddings(args.csv, texts_csv=args.texts_csv, input_tsv=args.input_tsv)
    # 只保留 A/C/G/T
    keep = np.array([lab in {"A", "C", "G", "T"} for lab in y])
    X = X[keep]
    y = y[keep]

    # 四类均等抽样到 subset_n
    X, y, per_cls = select_balanced_equal(X, y, subset_n=args.subset_n, seed=args.seed)
    total_sel = per_cls * 4
    print(f"已加载向量：X={X.shape}，标签={len(y)}（A/C/G/T 四类各 {per_cls}，合计 {total_sel}）")

    # 7:3 四类均等划分
    X_tr, y_tr, X_te, y_te = split_train_test_balanced_equal(X, y, test_ratio=args.test_ratio, seed=args.seed)
    print(f"训练集大小：{len(y_tr)} | 测试集大小：{len(y_te)}（每类严格均等）")

    if len(y_tr) == 0 or len(y_te) == 0:
        raise SystemExit("可用样本不足，无法训练/测试。")

    clf = RandomForestClassifier(
        n_estimators=args.trees,
        random_state=args.seed,
        n_jobs=-1,
        max_depth=None,
        # 类别完全均衡后，不再需要 class_weight 加权；避免引入噪声
        class_weight=None,
        max_features="sqrt",
        min_samples_split=4,
        min_samples_leaf=2,
        bootstrap=True,
    )
    clf.fit(X_tr, y_tr)

    y_pred = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    print(f"测试集准确率：{acc:.4f}")

    # 额外整体指标
    try:
        prec_macro = precision_score(y_te, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_te, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_te, y_pred, average="macro", zero_division=0)
        prec_micro = precision_score(y_te, y_pred, average="micro", zero_division=0)
        rec_micro = recall_score(y_te, y_pred, average="micro", zero_division=0)
        f1_micro = f1_score(y_te, y_pred, average="micro", zero_division=0)
        bal_acc = balanced_accuracy_score(y_te, y_pred)
        print(f"宏平均 精确率：{prec_macro:.4f} | 召回率：{rec_macro:.4f} | F1：{f1_macro:.4f}")
        print(f"微平均 精确率：{prec_micro:.4f} | 召回率：{rec_micro:.4f} | F1：{f1_micro:.4f}")
        print(f"平衡准确率（balanced accuracy）：{bal_acc:.4f}")
    except Exception as e:
        print(f"整体指标计算失败：{e}")

    # 分类报告（逐类）
    print("\n分类报告：")
    print(classification_report(y_te, y_pred, digits=4))

    # 混淆矩阵
    labels_report = sorted(np.unique(np.concatenate([y_te, y_pred])))
    cm = confusion_matrix(y_te, y_pred, labels=labels_report)
    print("混淆矩阵（行=真实，列=预测）：")
    header = "\t".join([" "] + list(labels_report))
    print(header)
    for i, lab in enumerate(labels_report):
        row = "\t".join([lab] + [str(int(v)) for v in cm[i]])
        print(row)
    if args.plot:
        try:
            plot_confusion_matrices(cm, labels_report)
        except Exception as e:
            print(f"混淆矩阵绘图失败：{e}")

    # AUC（多分类：macro/micro）
    try:
        # 仅对测试集中实际出现且分类器支持的类别计算 AUC
        labels_present = sorted(np.unique(y_te))
        classes_supported = set(getattr(clf, "classes_", []))
        auc_labels = [c for c in labels_present if c in classes_supported]
        if hasattr(clf, "predict_proba") and len(auc_labels) >= 2:
            y_te_bin = label_binarize(y_te, classes=auc_labels)
            y_prob = clf.predict_proba(X_te)
            # 对齐到 auc_labels 顺序
            prob_aligned = np.zeros((y_prob.shape[0], len(auc_labels)), dtype=float)
            for i, cls in enumerate(clf.classes_):
                if cls in auc_labels:
                    j = auc_labels.index(cls)
                    prob_aligned[:, j] = y_prob[:, i]
            auc_macro = roc_auc_score(y_te_bin, prob_aligned, average="macro", multi_class="ovr")
            auc_micro = roc_auc_score(y_te_bin, prob_aligned, average="micro", multi_class="ovr")
            print(f"宏平均 AUC（macro）：{auc_macro:.4f}")
            print(f"微平均 AUC（micro）：{auc_micro:.4f}")
        else:
            if not hasattr(clf, "predict_proba"):
                print("分类器不支持 predict_proba，无法计算 AUC。")
            else:
                print("测试集中有效类别不足（<2），无法计算 AUC。")
    except Exception as e:
        print(f"AUC 计算失败：{e}")

    # AUC 曲线绘制（按 One-vs-Rest），仅在支持概率且类别≥2 时
    try:
        if 'prob_aligned' in locals() and args.plot:
            plot_auc_curves(y_te, prob_aligned, auc_labels)
    except Exception as e:
        print(f"AUC 曲线绘制失败：{e}")

    # 特征重要性 Top 10
    try:
        importances = clf.feature_importances_
        topk = min(10, importances.shape[0])
        idxs = np.argsort(importances)[::-1][:topk]
        print("\n特征重要性 Top 10（dim_j, importance）：")
        for j in idxs:
            print(f"dim_{j}\t{importances[j]:.6f}")
    except Exception:
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

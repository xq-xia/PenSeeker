"""Shared preprocessing and evaluation; never import a version's training entry point."""
import csv

import numpy as np
import torch
from sklearn import metrics
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


def choose_threshold(truth, probs):
    fpr, tpr, thresholds = metrics.roc_curve(truth, probs, drop_intermediate=False)
    gain = tpr - fpr
    if gain.max() <= 0:
        return 0.5
    candidates = thresholds[np.isclose(gain, gain.max())]
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def evaluate(truth, probs, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    return {
        'threshold': threshold,
        'ACC': metrics.accuracy_score(truth, pred),
        'balanced_ACC': metrics.balanced_accuracy_score(truth, pred),
        'AUC': metrics.roc_auc_score(truth, probs),
        'AP': metrics.average_precision_score(truth, probs),
        'F1': metrics.f1_score(truth, pred, zero_division=0),
        'precision': metrics.precision_score(truth, pred, zero_division=0),
        'recall': metrics.recall_score(truth, pred, zero_division=0),
        'specificity': tn / (tn + fp),
        'PCC': np.corrcoef(truth, probs)[0, 1] if np.ptp(probs) else np.nan,
        'positive_rate': pred.mean(), 'score_min': probs.min(), 'score_max': probs.max(),
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
    }


def write_rows(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_intervals(y, groups, p, ref, seed, repeats=1000):
    """按家系配对重采样；正值表示模型优于指定的对照模型。"""
    _, ids = np.unique(groups, return_inverse=True)
    n = ids.max() + 1
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        w = np.bincount(rng.integers(n, size=n), minlength=n)[ids]
        if np.unique(y[w > 0]).size < 2:
            continue
        draws.append((roc_auc_score(y, p, sample_weight=w) - roc_auc_score(y, ref, sample_weight=w),
                      log_loss(y, ref, sample_weight=w) - log_loss(y, p, sample_weight=w)))
    low, high = np.quantile(draws, [.025, .975], axis=0)
    gains = (roc_auc_score(y, p) - roc_auc_score(y, ref), log_loss(y, ref) - log_loss(y, p))
    return [dict(metric=k, gain=gains[j], low95=low[j], high95=high[j], draws=len(draws))
            for j, k in enumerate(('AUC_increase', 'loss_reduction'))]


def standardize(x, train, name, saved):
    scaler = StandardScaler().fit(x[train])
    saved[name] = (torch.from_numpy(scaler.mean_), torch.from_numpy(scaler.scale_))
    return scaler.transform(x).clip(-5, 5).astype(np.float32)


def batches(order, size=128):
    for i in range(0, len(order), size):
        yield order[i:i+size]


def thresholds(y, sex, p):
    result = {'all': choose_threshold(y, p)}
    for s, label in enumerate(('Female', 'Male')):
        mask = sex == s
        result[label] = choose_threshold(y[mask], p[mask])
    return result


def report(out, stage, y, sex, predictions, cuts):
    overall, by_sex, separate = [], [], []
    for name, p in predictions.items():
        for group, mask in [('all', np.ones(len(y), bool)), ('Female', sex == 0), ('Male', sex == 1)]:
            truth, prob = y[mask], p[mask]
            def metrics(cut):
                return dict(model=name, sex=group, n=len(truth), positives=int(truth.sum()),
                            loss=log_loss(truth, prob), **evaluate(truth, prob, cut))
            row = metrics(cuts[name]['all'])
            if group == 'all':
                overall.append(row)
                print(f"[{stage}] {name} AUC={row['AUC']:.6f} Loss={row['loss']:.6f} F1={row['F1']:.6f}", flush=True)
            else:
                by_sex.append(row)
                separate.append(metrics(cuts[name][group]))
    write_rows(out/f'{stage}.csv', overall)
    write_rows(out/f'{stage}_by_sex.csv', by_sex)
    write_rows(out/f'{stage}_separate_thresholds.csv', separate)


def segments(ptr, rows):
    lengths = ptr[rows + 1] - ptr[rows]
    owners = np.repeat(np.arange(len(rows)), lengths)
    indices = np.arange(len(owners)) + (ptr[rows] - (lengths.cumsum() - lengths))[owners]
    return owners, indices

"""Deterministic five-fold family-level split with sex × label balance."""
import numpy as np


def family_folds(groups, sex, y, pool, n_splits=5, seed=42):
    groups = np.asarray(groups)
    sex = np.asarray(sex, dtype=np.int8)
    y = np.asarray(y, dtype=np.int8)
    pool = np.asarray(pool, dtype=np.int64)
    if n_splits < 2 or len(pool) == 0:
        raise ValueError('need at least two folds and a non-empty CV pool')
    if len(np.unique(pool)) != len(pool) or not np.isin(pool, np.arange(len(y))).all():
        raise ValueError('pool indices are duplicated or outside cohort')
    strata = 2 * sex + y
    fam_to_rows = {}
    for row in pool:
        fam_to_rows.setdefault(groups[row], []).append(int(row))
    families = list(fam_to_rows.values())
    if len(families) < n_splits:
        raise ValueError('fewer families than requested folds')
    rng = np.random.default_rng(seed)
    tie = rng.random(len(families))
    sizes = np.asarray([len(f) for f in families])
    counts = np.stack([np.bincount(strata[f], minlength=4) for f in families])
    # Place large/informative families first; random tie-breaks are seed-stable.
    order = sorted(range(len(families)), key=lambda k: (-sizes[k], -counts[k].max(), tie[k]))
    fold_counts = np.zeros((n_splits, 4), dtype=np.int64)
    fold_sizes = np.zeros(n_splits, dtype=np.int64)
    fold_families = [[] for _ in range(n_splits)]
    target_counts = counts.sum(axis=0) / n_splits
    target_size = len(pool) / n_splits
    for k in order:
        costs = []
        for fold in range(n_splits):
            proposed_counts = fold_counts.copy()
            proposed_sizes = fold_sizes.copy()
            proposed_counts[fold] += counts[k]
            proposed_sizes[fold] += sizes[k]
            # Score the whole assignment, not just the candidate fold; otherwise
            # the greedy procedure can keep assigning families to one fold.
            stratum_cost = np.sum(((proposed_counts - target_counts) ** 2) /
                                  np.maximum(target_counts, 1))
            size_cost = np.sum(((proposed_sizes - target_size) /
                                max(target_size, 1)) ** 2)
            costs.append(stratum_cost + 4.0 * size_cost)
        costs = np.asarray(costs)
        best = np.flatnonzero(np.isclose(costs, costs.min(), rtol=1e-12, atol=1e-12))
        fold = int(best[np.argmin(fold_sizes[best])])
        fold_families[fold].append(k)
        fold_counts[fold] += counts[k]
        fold_sizes[fold] += sizes[k]
    folds = tuple(np.sort(np.asarray([r for k in fs for r in families[k]], dtype=np.int64))
                  for fs in fold_families)
    if not np.array_equal(np.sort(np.concatenate(folds)), np.sort(pool)):
        raise RuntimeError('folds do not partition the CV pool exactly once')
    all_groups = [set(np.unique(groups[f])) for f in folds]
    for a in range(n_splits):
        for b in range(a):
            if all_groups[a] & all_groups[b]:
                raise RuntimeError('family leakage between CV folds')
    print('CV folds: ' + ', '.join(
        f'{i+1}={len(f)} (sex×label {np.bincount(strata[f], minlength=4).tolist()})'
        for i, f in enumerate(folds)), flush=True)
    return folds

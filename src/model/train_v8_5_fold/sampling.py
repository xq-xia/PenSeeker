"""Draw reproducible whole-family subsets for paired CV comparisons."""
import numpy as np


def sample_training_arm(train, groups, sex, y, target, seed):
    train = np.asarray(train, dtype=np.int64)
    if not 0 < target <= len(train):
        raise ValueError('training-arm target must fit inside the fold training pool')
    if target == len(train):
        return train.copy()
    families, inverse = np.unique(groups[train], return_inverse=True)
    counts = np.zeros((len(families), 4), dtype=int)
    np.add.at(counts, (inverse, 2 * sex[train] + y[train]), 1)
    sizes = counts.sum(axis=1)
    expected = counts.sum(axis=0) * (target / len(train))
    rng = np.random.default_rng(seed)
    # Random prefixes avoid systematically picking the largest families first.
    best_error, chosen = np.inf, None
    for _ in range(256):
        order = rng.permutation(len(families))
        cumulative = sizes[order].cumsum()
        end = np.searchsorted(cumulative, target)
        if cumulative[end] != target:
            continue
        candidate = order[:end + 1]
        actual = counts[candidate].sum(axis=0)
        error = np.sum((actual - expected) ** 2 / np.maximum(expected, 1))
        if error < best_error:
            best_error, chosen = error, candidate
    if chosen is None:
        raise ValueError(f'no exact whole-family subset of {target} found; change target or use --arm all')
    return train[np.isin(inverse, chosen)]


def training_arm(train, groups, sex, y, arm, seed):
    if arm == 'all':
        return train
    # With a sufficiently large source, both runs first draw the same 10k subset.
    target = int(arm)
    if target > len(train):
        raise ValueError(f'--arm {target} requires {target} training subjects per fold; '
                         f'only {len(train)} available. Use --arm all for a cohort-size test.')
    if len(train) > 10000:
        train = sample_training_arm(train, groups, sex, y, 10000, seed)
    return sample_training_arm(train, groups, sex, y, target, seed + 1)

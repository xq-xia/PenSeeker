"""Five-fold family-disjoint CV for V8, followed by a locked validation evaluation.

Every fold rebuilds frequency-dependent features and all scalers from that fold's
training arm only. Fold validation predictions form OOF predictions for the CV pool.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

from .cohort_features import build_features, prepare_features
from .cohort_utils import batches, paired_intervals, report, standardize, thresholds, write_rows
from .family import REGISTRATION, registration_groups, split_families
from .graph_data import CHROMOSOMES, SAMPLES, read_samples
from .personal_gat import PersonalGAT, PersonalGraphs, scale_nodes
from .sampling import training_arm
from .splits import family_folds


def fit_one(graphs, genes, tab, offset, y, train, valid, seed, epochs, batch_size, lr,
            *, propagate, patience):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PersonalGAT(graphs.nodes.shape[1], tab.shape[1]).to(genes.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.04)
    target = torch.as_tensor(y, dtype=torch.float32, device=genes.device)

    def logits(rows):
        return offset[rows] + model(genes, graphs.batch(rows, propagate=propagate), tab[rows])

    @torch.no_grad()
    def predict(rows):
        model.eval()
        return torch.cat([logits(ix).sigmoid().cpu() for ix in batches(rows, batch_size)]).numpy()

    history = []
    best_loss, best_epoch, best_state = np.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ix in batches(rng.permutation(train), batch_size):
            optimizer.zero_grad(set_to_none=True)
            bce = F.binary_cross_entropy_with_logits(logits(ix), target[ix])
            loss = bce + .006 * model.tab.weight.square().sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += bce.item() * len(ix)
        prob = predict(valid)
        val_loss = log_loss(y[valid], prob)
        val_auc = roc_auc_score(y[valid], prob)
        history.append(dict(epoch=epoch, train_loss=total / len(train), loss=val_loss, AUC=val_auc))
        print(f"[{'gat' if propagate else 'self_only'} seed={seed} epoch={epoch}] "
              f"train={total/len(train):.6f} fold_loss={val_loss:.6f} fold_AUC={val_auc:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError('training ended without a best checkpoint')
    model.load_state_dict(best_state)
    model.eval()
    return predict, dict(epoch=best_epoch, state={k: v.cpu() for k, v in best_state.items()}), history


def main():
    parser = argparse.ArgumentParser(description='V8 family-disjoint 5-fold CV plus final validation')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--archive', type=Path)
    source.add_argument('--variant-dir', type=Path)
    parser.add_argument('--registration', type=Path, default=REGISTRATION)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=10000, help='cohort size; 0 means all available samples')
    parser.add_argument('--arm', choices=('all', '1000', '10000'), default='all',
                        help='all fold training subjects (default), or exact whole-family subset per fold')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model-seeds', type=int, nargs='+', default=[42],
                        help='use one seed for CV development; optionally pass multiple seeds')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=.0007)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--include-self-only', action='store_true',
                        help='legacy alias for --models gat+self-only')
    parser.add_argument('--models', choices=('gat', 'gat+self-only'), default='gat',
                        help='run GAT only (default) or GAT plus a self-only control')
    args = parser.parse_args()
    if args.include_self_only:
        args.models = 'gat+self-only'
    if (args.archive is None) == (args.variant_dir is None):
        parser.error('exactly one of --archive or --variant-dir must be specified')
    if args.limit < 0 or args.folds < 2 or args.epochs < 1 or args.patience < 1 \
            or args.batch_size < 1 or args.lr <= 0 or not args.model_seeds:
        parser.error('limit must be nonnegative; folds>=2; epochs/patience/batch-size/lr positive')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('choose an empty output directory')
    device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA was requested but is unavailable')
    print(f'V8 5-fold device={device}; arm={args.arm}; folds={args.folds}; seeds={args.model_seeds}', flush=True)

    samples, y, wanted, ids = read_samples(SAMPLES, args.limit, CHROMOSOMES, return_ids=True)
    groups, sex = registration_groups(args.registration, ids, y)
    pool, final_valid = split_families(groups, sex, y, args.seed)
    folds = family_folds(groups, sex, y, pool, args.folds, args.seed + 17)
    if np.intersect1d(groups[pool], groups[final_valid]).size:
        raise RuntimeError('final validation families overlap CV pool')
    arms = []
    for i, valid in enumerate(folds):
        train = np.setdiff1d(pool, valid)
        arm = training_arm(train, groups, sex, y, args.arm, args.seed + 2000 + i)
        if not np.array_equal(np.flatnonzero(np.isin(groups, groups[arm])), arm):
            raise RuntimeError('incomplete training families')
        if np.unique(y[valid]).size != 2 or np.unique(y[arm]).size != 2:
            raise ValueError(f'fold {i+1} lacks a positive or negative class')
        arms.append(arm)
    print(f'cohort={len(y)} cv_pool={len(pool)} final_validation={len(final_valid)} '
          f'train_n={[len(a) for a in arms]} family_overlap=0', flush=True)
    base = prepare_features(args.archive, args.variant_dir, samples, wanted, args.registration, args.check_only)
    del samples, wanted, ids
    if args.check_only:
        return
    fold_models = {'v8_gat': True}
    if args.models == 'gat+self-only':
        fold_models['v8_self_only'] = False
    oof = {name: np.full(len(y), np.nan, dtype=np.float32) for name in fold_models}
    final_predictions = {name: [] for name in oof}
    fold_rows, epoch_rows, checkpoints = [], [], []
    args.out.mkdir(parents=True, exist_ok=True)
    final_group_set = set(np.unique(groups[final_valid]))
    fold_lookup = {int(row): fold_id + 1 for fold_id, fold in enumerate(folds) for row in fold}
    split_rows = [dict(sample_index=int(ix), family=groups[ix], sex=int(sex[ix]), label=int(y[ix]),
                       partition=('final_validation' if groups[ix] in final_group_set else 'cv_pool'),
                       validation_fold=fold_lookup.get(ix, 0)) for ix in range(len(y))]
    write_rows(args.out / 'split_assignments.csv', split_rows)

    for fold_id, fold_valid in enumerate(folds):
        arm = arms[fold_id]
        burden, embedding, matrix, genes, edges, nodes = build_features(
            base, args.archive, args.variant_dir, groups, arm)
        # Fold-specific sex prior and all scalers are fit only on the actual training arm.
        prior = (np.bincount(sex[arm], weights=y[arm], minlength=2) + 1) / \
                (np.bincount(sex[arm], minlength=2) + 2)
        offset = torch.as_tensor(np.log(prior / (1 - prior))[sex], dtype=torch.float32, device=device)
        scalers = {}
        burden = standardize(burden, arm, 'burden', scalers)
        embedding = standardize(embedding, arm, 'embedding', scalers)
        tab = np.column_stack([sex * 2 - 1, burden[:, :47], .3 * burden[:, 47:], .04 * embedding])
        tab = torch.as_tensor(tab, dtype=torch.float32, device=device)
        scale_nodes(nodes, matrix, arm, scalers)
        graphs = PersonalGraphs(matrix, edges, nodes, device, host_nodes=len(y) > 10000)
        genes = genes.to(device)
        del nodes, burden, embedding
        for model_name, propagate in fold_models.items():
            valid_probs, held_probs = [], []
            for model_seed in args.model_seeds:
                seed_value = int(model_seed + fold_id * 1009)
                predictor, state, histories = fit_one(
                    graphs, genes, tab, offset, y, arm, fold_valid, seed_value,
                    args.epochs, args.batch_size, args.lr, propagate=propagate, patience=args.patience)
                valid_probs.append(predictor(fold_valid))
                held_probs.append(predictor(final_valid))
                del predictor
                epoch_rows.extend(dict(model=model_name, fold=fold_id + 1, seed=seed_value, **row)
                                  for row in histories)
                checkpoints.append(dict(model=model_name, fold=fold_id + 1, seed=seed_value,
                                        arm_indices=arm.copy(), best_epoch=state['epoch'],
                                        model_state=state['state'], prior=prior.copy(), scalers=scalers))
            fold_prob = np.mean(valid_probs, axis=0)
            oof[model_name][fold_valid] = fold_prob
            final_predictions[model_name].append(np.mean(held_probs, axis=0))
            fold_rows.append(dict(model=model_name, fold=fold_id + 1, n=len(fold_valid),
                                  positives=int(y[fold_valid].sum()),
                                  loss=log_loss(y[fold_valid], fold_prob),
                                  AUC=roc_auc_score(y[fold_valid], fold_prob),
                                  train_n=len(arm), train_families=len(np.unique(groups[arm])),
                                  final_validation_n=len(final_valid)))
            print(f"[fold {fold_id+1}/{args.folds}] {model_name}: "
                  f"n={len(fold_valid)} AUC={fold_rows[-1]['AUC']:.6f} "
                  f"Loss={fold_rows[-1]['loss']:.6f}", flush=True)
        del graphs, genes, matrix, edges, tab, offset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        write_rows(args.out / 'cv_fold_metrics.csv', fold_rows)
        write_rows(args.out / 'epochs.csv', epoch_rows)
        torch.save(checkpoints, args.out / 'fold_models.pt')

    cv_summary = []
    mask = np.isin(np.arange(len(y)), pool)
    for model_name, pred in oof.items():
        if not np.isfinite(pred[mask]).all():
            raise RuntimeError(f'incomplete OOF predictions for {model_name}')
        model_fold_rows = [row for row in fold_rows if row['model'] == model_name]
        cv_summary.append(dict(model=model_name, folds=len(model_fold_rows), n=int(mask.sum()),
                               positives=int(y[mask].sum()), oof_loss=log_loss(y[mask], pred[mask]),
                               oof_AUC=roc_auc_score(y[mask], pred[mask]),
                               mean_fold_AUC=float(np.mean([r['AUC'] for r in model_fold_rows])),
                               sd_fold_AUC=float(np.std([r['AUC'] for r in model_fold_rows], ddof=1))))
        np.save(args.out / (model_name + '_oof.npy'), pred[mask])
    write_rows(args.out / 'cv_summary.csv', cv_summary)

    # Mean fold ensemble on the same permanently-held family-disjoint validation set.
    validation_probs = {name: np.mean(probs, axis=0) for name, probs in final_predictions.items() if probs}
    cuts = {name: thresholds(y[pool], sex[pool], oof[name][pool])
            for name in validation_probs}
    report(args.out, 'final_validation', y[final_valid], sex[final_valid], validation_probs, cuts)
    write_rows(args.out / 'final_validation_predictions.csv', [
        dict(sample_index=int(ix), family=groups[ix], sex=int(sex[ix]), label=int(y[ix]),
             **{name: float(prob[j]) for name, prob in validation_probs.items()})
        for j, ix in enumerate(final_valid)])
    write_rows(args.out / 'oof_predictions.csv', [
        dict(sample_index=int(ix), family=groups[ix], sex=int(sex[ix]), label=int(y[ix]),
             **{name: float(pred[ix]) for name, pred in oof.items() if np.isfinite(pred[ix])})
        for ix in pool])
    intervals = []
    if 'v8_self_only' in validation_probs:
        intervals.extend(dict(reference='v8_self_only', **row) for row in
                         paired_intervals(y[final_valid], groups[final_valid],
                                          validation_probs['v8_gat'], validation_probs['v8_self_only'], args.seed))
    if intervals:
        write_rows(args.out / 'paired_gains.csv', intervals)
    torch.save(dict(arm=args.arm, folds=folds, cv_pool=pool, final_validation=final_valid,
                    thresholds=cuts, config=vars(args), fold_models=checkpoints), args.out / 'models.pt')


if __name__ == '__main__':
    main()

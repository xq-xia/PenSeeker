"""Family-disjoint cohort features from a local NPZ or chromosome CSV files."""
import csv
import hashlib
import re

import numpy as np
from scipy import sparse
from openpyxl import load_workbook
from .family import carrier_families
from .graph_data import ANNOTATION, CHROMOSOMES, DIM, GENES, L1, ROOT, SAMPLES, read_graph, vector_rows


def gene_annotation_path():
    cluster = ROOT / 'src/data/gene_annotation_results.xlsx'
    return cluster if cluster.is_file() else ROOT / 'KGPEN/annotation/gene_annotation_results.xlsx'


def score(text):
    try:
        value = float(text)
        return value if np.isfinite(value) else 0.0
    except ValueError:
        return 0.0


def constraint_genes():
    wb = load_workbook(gene_annotation_path(), read_only=True, data_only=True)
    constrained = set()
    try:
        rows = wb.active.values
        header = next(rows)
        for row in rows:
            record = dict(zip(header, row))
            if str(record['pli_loeuf_recorded']) not in ('1', '1.0', 'True'):
                continue
            pli, loeuf = record['pli_score'], record['loeuf_score']
            if score(str(pli)) >= .9 or 0 < score(str(loeuf)) <= .35:
                constrained.add(str(record['gene_symbol']).strip().upper())
    finally:
        wb.close()
    if not constrained:
        raise ValueError('没有可用约束注释，请核查 pLI 和 LOEUF 字段')
    print(f'高约束基因 {len(constrained):,}', flush=True)
    return constrained


def annotate(lookup, index):
    constrained = constraint_genes()
    with (L1 / 'l1_gene_nodes_2hop.tsv').open(encoding='utf-8-sig') as f:
        seeds = {row['gene_symbol'] for row in csv.DictReader(f, delimiter='\t') if row['is_asd_seed'] == '1'}
    features = np.zeros((len(lookup), 6), np.float32)
    rows, cols = [], []
    with ANNOTATION.open(encoding='utf-8-sig') as f:
        header = next(f).strip().split('\t')
        keys = ['Gene.refGene', 'ExonicFunc.refGene', 'REVEL_score', 'AlphaMissense', 'CADD_raw']
        fields = [header.index(k) for k in keys]
        for line in f:
            i = lookup.get(line.partition('\t')[0])
            if i is None:
                continue
            parts = line.rstrip('\r\n').split('\t')
            gene, kind, revel, alpha, cadd = (parts[j] for j in fields)
            names = {g.strip().upper() for g in re.split('[;,]', gene)}
            lof = kind.startswith(('stopgain', 'frameshift', 'startloss'))
            features[i] = np.maximum(features[i], [lof, score(revel), score(alpha), score(cadd),
                                                   bool(names & seeds), bool(names & constrained)])
            for name in names & index.keys():
                rows.append(i)
                cols.append(index[name])
    links = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(lookup), len(index)))
    links.data.fill(1)
    print(f'映射到背景网络的变异：{np.count_nonzero(links.indptr[1:] - links.indptr[:-1]):,}/{len(lookup):,}', flush=True)
    return features.T, links


def csv_blocks(directory, chrom, lookup, seen, size=4096):
    """Only buffer one block of matching vectors. Check repeated IDs across blocks."""
    path = directory / f'variant_embeddings_{chrom}.csv'
    values = np.empty((size, DIM), np.float32)
    indices = np.empty(size, np.int64)
    fingerprints = {}
    count = 0
    for vid, row in vector_rows(path, 'ID', lookup):
        if not vid.startswith(chrom + '_'):
            raise ValueError(f'{path.name} 中有染色体不匹配的目标变异')
        i = lookup[vid]
        digest = hashlib.blake2b(row, digest_size=16).digest()
        if seen[i]:
            if fingerprints.get(i) != digest:
                raise ValueError(f'{chrom} 同一变异对应不同向量')
            continue
        seen[i] = True
        fingerprints[i] = digest
        indices[count], values[count] = i, row
        count += 1
        if count == size:
            yield indices, values
            count = 0
    if count:
        yield indices[:count], values[:count]


def embedding_blocks(path, directory, lookup, seen, sample_count):
    if directory is not None:
        for chrom in CHROMOSOMES:
            count = 0
            print(f'[读取 CSV] {chrom}', flush=True)
            for ix, x in csv_blocks(directory, chrom, lookup, seen):
                yield chrom, ix, x
                count += len(ix)
            print(f'[向量汇总] {chrom} 匹配 {count:,}', flush=True)
        return
    with np.load(path, allow_pickle=False) as archive:
        if 'sample_count' in archive and int(archive['sample_count']) < sample_count:
            raise ValueError('NPZ 不覆盖本次样本数，请改用 --variant-dir')
        for chrom in CHROMOSOMES:
            ids = archive[chrom + '_ids'].astype(str)
            x = archive[chrom + '_X']
            if x.shape != (len(ids), DIM) or not np.isfinite(x).all():
                raise ValueError(f'{chrom} 向量格式异常')
            ix = np.fromiter((lookup.get(v, -1) for v in ids), dtype=np.int64, count=len(ids))
            if (ix < 0).any():
                keep = ix >= 0
                ix, x = ix[keep], x[keep]
            if seen[ix].any() or np.unique(ix).size != len(ix):
                raise ValueError(f'{chrom} 存在重复变异')
            seen[ix] = True
            yield chrom, ix, x
            print(f'[向量汇总] {chrom} {len(ix):,}', flush=True)


def pool_embeddings(path, lookup, incidence, weights, autosomal, projected=None, raw=None, *, directory=None):
    if projected is not None:
        rng = np.random.default_rng(42)
        projection = rng.standard_normal((DIM, projected.shape[1]), dtype=np.float32) / np.float32(np.sqrt(DIM))
    pooled = np.zeros((incidence.shape[0], DIM), dtype=np.float32)
    auto = np.zeros_like(pooled)
    seen = np.zeros(len(lookup), bool)
    by_col = incidence.tocsc()
    for chrom, ix, x in embedding_blocks(path, directory, lookup, seen, len(pooled)):
        if not len(ix):
            continue
        if raw is not None:
            raw[ix] = x
        if projected is not None:
            projected[ix] = x @ projection
        # Compress to carriers of this block, not a dense N x 512 temporary per CSV block.
        cols = by_col[:, ix]
        rows, compressed = np.unique(cols.indices, return_inverse=True)
        small = sparse.csc_matrix((cols.data, compressed, cols.indptr), shape=(len(rows), len(ix)))
        sums = small @ (x * weights[ix, None])
        pooled[rows] += sums
        if chrom not in ('chrX', 'chrY'):
            auto[rows] += sums
    if not seen.all():
        raise ValueError(f'缺失 {len(seen)-seen.sum():,}/{len(seen):,} 个目标向量，请核对染色体文件、ID 和筛选条件')
    pooled /= np.maximum((incidence @ weights)[:, None], 1e-6)
    auto /= np.maximum((incidence @ (weights * autosomal))[:, None], 1e-6)
    return pooled, auto


def prepare_features(path, variant_dir, samples, wanted, registration, check_only):
    n = len(samples)
    vectors = ([variant_dir / f'variant_embeddings_{c}.csv' for c in CHROMOSOMES]
               if variant_dir is not None else [path])
    required = [SAMPLES, registration, GENES, ANNOTATION, gene_annotation_path(),
                L1 / 'l1_gene_nodes_2hop.tsv', L1 / 'l1_gene_edges_2hop.tsv', *vectors]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('缺少输入文件：\n' + '\n'.join(missing))
    print(f'目标变异 {sum(map(len, wanted.values())):,} 个', flush=True)
    if check_only:
        if variant_dir is not None:
            for c, file in zip(CHROMOSOMES, vectors):
                if wanted[c] and next(vector_rows(file, 'ID', wanted[c]), None) is None:
                    raise ValueError(f'{c} 未匹配到目标变异')
        else:
            with np.load(path, allow_pickle=False) as archive:
                if int(archive['sample_count']) < n or not set(CHROMOSOMES).issubset(archive['chromosomes'].astype(str)):
                    raise ValueError('NPZ 未覆盖指定队列或染色体')
        print('预检通过：输入路径、登记匹配、家系划分及向量抽查；完整向量覆盖在训练前检查。', flush=True)
        return
    lookup = {v: i for i, v in enumerate(v for ids in wanted.values() for v in ids)}
    lengths = np.array([len(row) for row in samples])
    indices = np.fromiter((lookup[v] for row in samples for v in sorted(row)), np.int32)
    incidence = sparse.csr_matrix((np.ones(len(indices), np.float32), indices, np.r_[0, lengths.cumsum()]),
                                  shape=(n, len(lookup)))
    boundaries = np.r_[0, np.cumsum([len(wanted[c]) for c in CHROMOSOMES])]
    del samples, wanted, indices
    index, genes, edges = read_graph()
    (lof, revel, alpha, cadd, sfari, constrained), links = annotate(lookup, index)
    return lookup, incidence, boundaries, genes, edges, (lof, revel, alpha, cadd, sfari, constrained), links


def build_features(base, path, variant_dir, groups, arm):
    # Only annotations, raw genotypes, and the fixed gene network are shared.
    lookup, incidence, boundaries, genes, edges, annotation, links = base
    lof, revel, alpha, cadd, sfari, constrained = annotation
    n = len(groups)
    unseen = np.setdiff1d(np.arange(n), arm)
    freq = carrier_families(incidence, groups, arm)
    damaging = (alpha >= .564) | (revel >= .7)
    # Lookup columns are grouped by chromosome in CHROMOSOMES order.
    counts = np.empty((n, len(CHROMOSOMES)), dtype=np.float32)
    for j, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
        counts[:, j] = np.asarray(incidence[:, lo:hi].sum(axis=1)).ravel()
    auto = np.arange(len(freq)) < boundaries[-3]
    # Training carriers exclude their own family; dev/hold families are unseen.
    matrices = []
    gene_rows = []
    embedding_rows = []
    for subset, offset in ((arm, 1), (unseen, 0)):
        other = np.maximum(0, freq - offset)
        rarity = 1 / np.sqrt(1 + other)
        weights = rarity * (1 + 3 * lof + damaging + np.clip(revel, 0, 1))
        blocks = np.column_stack([np.ones_like(freq), other <= 5, lof, damaging, revel, alpha, cadd,
                                  sfari, sfari * lof, sfari * damaging, weights, weights * sfari,
                                  rarity * lof, rarity * damaging, rarity * sfari * (lof + damaging),
                                  constrained, constrained * lof, constrained * damaging,
                                  constrained * rarity * lof, constrained * rarity * damaging,
                                  constrained * sfari * (lof + damaging),
                                  (other == 0) * constrained * lof, (other == 0) * sfari * lof,
                                  (other == 0) * constrained * (revel > .85)]).astype(np.float32)
        sub = incidence[subset]
        def burden(mask):
            totals = sub @ (blocks * mask[:, None])
            means = totals[:, 1:] / np.maximum(totals[:, :1], 1)
            return np.column_stack([np.log1p(totals), means])
        matrices.append(np.column_stack([burden(auto), burden(~auto)]))
        gene_rows.append(sub @ links.multiply(weights[:, None]))
        embedding_rows.append(sub.multiply(weights).tocsr())
    restore = np.argsort(np.r_[arm, unseen])
    weighted = sparse.vstack(embedding_rows, format='csr')[restore]
    del embedding_rows, blocks, sub, incidence, weights, rarity, other
    projected = np.empty((len(freq), 16), np.float32)
    emb, _ = pool_embeddings(path, lookup, weighted, np.ones_like(freq), auto, projected, directory=variant_dir)
    del lookup
    pooled = np.vstack(matrices)[restore]
    summaries = np.column_stack([pooled, np.log1p(counts)])
    gene_matrix = sparse.vstack(gene_rows, format='csr')[restore]
    gene_matrix.data = np.log1p(gene_matrix.data)
    print(f'特征准备完成：样本 {n}，基因矩阵非零数 {gene_matrix.nnz:,}', flush=True)
    # Keep one row per (sample, affected gene), in the same order as the CSR nonzeros.
    gene_matrix.sort_indices()
    variant = np.column_stack([projected, lof, damaging, revel, alpha, sfari, constrained, np.log1p(cadd)])
    del projected, gene_rows
    node_data = gene_features(weighted, links, gene_matrix, variant)
    return summaries, emb, gene_matrix, genes, edges, node_data


def gene_features(weighted, links, matrix, variant, chunk_size=128, dtype=np.float32):
    """按基因汇总加权变异嵌入及注释；多基因变异对每个目标基因分别贡献一次。"""
    result = np.empty((matrix.nnz, variant.shape[1] + 1), dtype)
    for start in range(0, matrix.shape[0], chunk_size):
        end = min(start + chunk_size, matrix.shape[0])
        lo, hi = matrix.indptr[[start, end]]
        sub = weighted[start:end].tocoo()
        mapping = links[sub.col].tocoo()
        rows = sub.row[mapping.row].astype(np.int64)
        pairs = rows * matrix.shape[1] + mapping.col
        keys, inverse = np.unique(pairs, return_inverse=True)
        if (len(keys) != hi - lo or not np.array_equal(keys % matrix.shape[1], matrix.indices[lo:hi])
                or not np.array_equal(np.bincount(keys // matrix.shape[1], minlength=end-start),
                                      np.diff(matrix.indptr[start:end+1]))):
            raise ValueError('个体变异与基因负担矩阵未对齐')
        mix = sparse.csr_matrix((sub.data[mapping.row], (inverse, mapping.row)), shape=(len(keys), sub.nnz))
        sums = np.asarray(mix.sum(axis=1))
        result[lo:hi, :-1] = (mix @ variant[sub.col]) / sums.clip(min=1e-8)
        result[lo:hi, -1] = matrix.data[lo:hi]
    return result

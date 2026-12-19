from __future__ import annotations

import csv
import re
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if os.environ.get('V8_DATA_LAYOUT', 'local') == 'cluster':
    L1 = ROOT / 'graph_data'

    # 个体变异及ASD标签
    SAMPLES = ROOT / 'final_sample_variant/iwes_v3.2024_08.gatk.QCed.all_chr.filtered_variants_with_asd.tsv'

    # 变异功能注释
    ANNOTATION = ROOT / 'variant/SPARK_merged.hg38_nonsyn_af_0.001.tsv'

    # 基因嵌入向量
    GENES = ROOT / 'src/data/gene_embeddings_512.csv'

else:
    L1 = ROOT / 'KGPEN/data/layer1_gene_bg'
    SAMPLES = ROOT / 'data/iwes_v3.2024_08.gatk.QCed.all_chr.filtered_variants_with_asd.tsv'
    ANNOTATION = ROOT / 'tmp_code/embedding_tmp_variant/SPARK_merged.hg38_nonsyn_af_0.0001.tsv'
    GENES = ROOT / 'tmp_code/embedding_tmp/gene_embeddings_512.csv'
CHROMOSOMES = tuple(f'chr{i}' for i in range(1, 23)) + ('chrX', 'chrY')
DIM = 512


def read_excluded_samples():
    configured = os.environ.get('V8_EXCLUDED_SAMPLES_FILE')
    if not configured:
        raise ValueError('Set V8_EXCLUDED_SAMPLES_FILE to an authorized exclusion-list file.')
    with Path(configured).open(encoding='utf-8-sig') as stream:
        return frozenset(line.strip().upper() for line in stream if line.strip())


def read_samples(path, limit, chromosomes, *, return_ids=False):
    excluded_ids = read_excluded_samples()
    seen, samples, labels = {}, [], []
    excluded = skipped = 0
    wanted = {c: {} for c in chromosomes}
    with path.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 3:
                raise ValueError(f'样本表第 {number} 行应为三列')
            sid, variants, label = (v.strip() for v in fields)
            sid = sid.upper()
            if sid in excluded_ids:
                excluded += 1
                continue
            if label.lower() not in {'true', 'false'}:
                skipped += 1
                continue
            if not sid or sid in seen:
                raise ValueError(f'样本表第 {number} 行 ID 为空或重复')
            seen[sid] = None
            ids = set()
            for variant in variants.split(';'):
                vid = variant.strip()
                chrom = vid.partition('_')[0]
                if chrom in wanted:
                    # 同一变异在不同样本中共享一个字符串对象。
                    ids.add(wanted[chrom].setdefault(vid, vid))
            samples.append(tuple(ids))
            labels.append(int(label.lower() == 'true'))
            if limit and len(samples) == limit:
                break
    if not samples or len(samples) < limit:
        raise ValueError(f'有效样本不足，实际 {len(samples)} 个')
    print(f'有效样本 {len(samples):,}，已读范围内排除异常样本 {excluded} 条，跳过非布尔标签 {skipped} 条', flush=True)
    result = samples, np.asarray(labels, dtype=np.int64), wanted
    return (*result, tuple(seen)) if return_ids else result


def vector_rows(path, key, wanted=None):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader([next(stream)]))
        if header[0] != key or header[1:] != ['embedding_dim', *[f'dim_{j}' for j in range(DIM)]]:
            raise ValueError(f'{path.name} 需要首列 {key}、embedding_dim 和 dim_0 至 dim_511')
        for number, line in enumerate(stream, 2):
            name, _, rest = line.partition(',')
            name = name.strip().strip('"')
            if wanted is not None and name not in wanted:
                continue
            dim, _, values = rest.partition(',')
            row = np.fromstring(values, sep=',', dtype=np.float32)
            if not name or dim != str(DIM) or row.size != DIM or not np.isfinite(row).all():
                raise ValueError(f'{path.name} 第 {number} 行 ID、维度或数值无效')
            yield name, row


def read_graph():
    with (L1 / 'l1_gene_nodes_2hop.tsv').open(encoding='utf-8-sig') as f:
        names = [r['gene_symbol'].strip().upper() for r in csv.DictReader(f, delimiter='\t')]
    index = {name: i for i, name in enumerate(names)}
    if len(index) != len(names):
        raise ValueError('背景网络中存在重复基因')
    vectors = {}
    for name, row in vector_rows(GENES, 'gene_symbol'):
        if name.upper() in vectors:
            raise ValueError('基因向量表 ID 重复')
        vectors[name.upper()] = row
    missing = index.keys() - vectors.keys()
    if missing:
        raise ValueError(f'{len(missing)} 个背景基因缺少向量')
    genes = torch.from_numpy(np.stack([vectors[name] for name in names]))
    with (L1 / 'l1_gene_edges_2hop.tsv').open(encoding='utf-8-sig') as f:
        pairs = [(index[r['u']], index[r['v']]) for r in csv.DictReader(f, delimiter='\t')]
    edges = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    loops = torch.arange(len(names)).expand(2, -1)
    edges = torch.cat((edges, edges.flip(0), loops), dim=1)
    print(f'基础网络：{len(names):,} 个节点，{len(pairs):,} 条无向边，不含 qGI', flush=True)
    return index, genes, edges

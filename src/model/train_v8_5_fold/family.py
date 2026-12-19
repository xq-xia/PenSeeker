"""登记信息仅用于家系隔离、标签核对和性别协变量，不向模型提供亲属关系。"""
import csv
import re

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .graph_data import ROOT

REGISTRATION = ROOT / 'data/individuals_registration-2025-03-31.csv'


def registration_groups(path, ids, y):
    positions = {sid: i for i, sid in enumerate(ids)}
    if len(positions) != len(ids) or len(ids) != len(y):
        raise ValueError('样本 ID 重复或标签长度不匹配')
    sex = np.full(len(ids), -1, dtype=np.int8)
    family, person = {}, {}
    links = []
    fields = ('subject_sp_id', 'family_sf_id', 'sex', 'asd', 'biomother_sp_id',
              'biofather_sp_id', 'biochild_sp_id')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        columns = [header.index(k) for k in fields]
        for row in reader:
            if not row:
                continue
            sid = row[columns[0]].strip().upper()
            if sid not in positions:
                continue
            i = positions[sid]
            _, fid, value, label, *relatives = (row[j].strip().upper() for j in columns)
            if sex[i] != -1 or not re.fullmatch(r'SF[0-9]+', fid):
                raise ValueError('登记记录重复或家系编号无效')
            if value not in ('MALE', 'FEMALE'):
                raise ValueError('登记性别缺失或编码异常')
            if label != ('TRUE' if y[i] else 'FALSE'):
                raise ValueError('登记表与样本表 ASD 标签不一致')
            sex[i] = int(value == 'MALE')
            # 即使亲属本人不在队列，只要其编号相同就连接两个登记家系。
            links.append((i, family.setdefault(fid, i)))
            links.append((i, person.setdefault(sid, i)))
            for field in relatives:
                for relative in re.split(r'[,;|\s]+', field):
                    if not relative:
                        continue
                    if not re.fullmatch(r'SP[0-9]+', relative):
                        raise ValueError('亲属编号或分隔符无效')
                    links.append((i, person.setdefault(relative, i)))
    if (sex < 0).any():
        raise ValueError(f'登记表未匹配样本数：{(sex < 0).sum()}')
    src, dst = np.asarray(links).T
    graph = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(len(ids), len(ids)))
    n, groups = connected_components(graph, directed=False)
    print(f'登记家系 {len(family)}，合并亲属后 {n} 组，最大组 {np.bincount(groups).max()} 人', flush=True)
    return groups, sex


def split_families(groups, sex, y, seed):
    """Select a ~20% validation set; the rest forms one CV pool."""
    strata = 2 * sex + y
    counts = np.zeros((groups.max() + 1, 4), dtype=int)
    np.add.at(counts, (groups, strata), 1)
    sizes = counts.sum(axis=1)
    target = max(1, round(len(y) * .20))
    totals = counts.sum(axis=0)
    expected = totals * (target / len(y))
    rng = np.random.default_rng(seed)
    best_error, selected = np.inf, None
    for _ in range(256):
        order = rng.permutation(len(counts))
        end = np.searchsorted(sizes[order].cumsum(), target) + 1
        actual = counts[order[:end]].sum(axis=0)
        if not actual.all() or not (totals - actual).all():
            continue
        error = np.sum((actual - expected) ** 2 / np.maximum(expected, 1))
        if error < best_error:
            best_error, selected = error, order[:end]
    if selected is None:
        raise ValueError('无法按家系划分并保留两组的性别×标签四层')
    validation = np.isin(groups, selected)
    return np.flatnonzero(~validation), np.flatnonzero(validation)


def carrier_families(incidence, groups, tr):
    # 每个训练家系最多计一次；训练行再减 1 即排除该行整个家系。
    membership = sparse.csr_matrix((np.ones(len(tr), np.float32), (groups[tr], np.arange(len(tr)))))
    by_family = membership @ incidence[tr]
    return np.asarray(by_family.getnnz(axis=0), dtype=np.float32)

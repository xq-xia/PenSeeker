"""V8: one graph per person, computed only at genes needed by the readout."""
import numpy as np
import torch
from scipy import sparse
from torch import nn

from sklearn.preprocessing import StandardScaler
from .cohort_utils import batches, segments
from .gat import GraphAttention


def personal_edges(matrix, edges, chunk=128):
    """All incoming edges to affected genes, and the affected-gene induced subgraph.

    Source codes 0..G-1 refer to the unchanged gene bank. G+k refers to the
    k-th affected gene (CSR order). Destinations are always affected genes.
    """
    n = matrix.shape[1]
    src, dst = edges.cpu().numpy()
    adj = sparse.csr_matrix((np.ones(len(src), np.int8), (dst, src)), shape=(n, n))
    adj.sort_indices()
    if not matrix.has_canonical_format or not adj.diagonal().all():
        raise ValueError('需要有序无重复基因和背景图自环')
    degrees = np.diff(adj.indptr)[matrix.indices]
    ptr = np.r_[0, degrees.cumsum()]
    sources = np.empty(ptr[-1], dtype=np.int32)
    for start in range(0, matrix.shape[0], chunk):
        end = min(start + chunk, matrix.shape[0])
        lo, hi = matrix.indptr[[start, end]]
        genes = matrix.indices[lo:hi]
        neighbors = adj[genes].indices
        owner = np.repeat(np.arange(end-start), np.diff(matrix.indptr[start:end+1]))
        # Sample-specific lookup prevents cross-person messages when batching.
        lookup = np.broadcast_to(np.arange(n, dtype=np.int32), (end-start, n)).copy()
        lookup[owner, genes] = n + np.arange(lo, hi, dtype=np.int32)
        sources[ptr[lo]:ptr[hi]] = lookup[np.repeat(owner, degrees[lo:hi]), neighbors]
    return ptr, sources


class PersonalGraphs:
    def __init__(self, matrix, edges, node_data, device, *, host_nodes=False):
        self.matrix = matrix
        self.ptr, self.src = personal_edges(matrix, edges)
        self.device = device
        self.host_nodes = host_nodes
        self.nodes = torch.as_tensor(node_data, dtype=torch.float32, device='cpu' if host_nodes else device)
        if self.nodes.shape[0] != matrix.nnz or not all(torch.isfinite(b).all() for b in self.nodes.split(131072)):
            raise ValueError('个体节点特征无效')
        print(f'个体图：{matrix.nnz:,} 个变异基因节点，{len(self.src):,} 条入边', flush=True)

    def batch(self, rows, propagate=True):
        m = self.matrix
        n = m.shape[1]
        owner, ix = segments(m.indptr, rows)
        if propagate:
            dst, selected = segments(self.ptr, ix)
            src = self.src[selected].astype(np.int64)
            local = src >= n
            # Both endpoints of each affected→affected edge have the same CSR shift.
            src[local] += (np.arange(len(ix)) - ix)[dst[local]]
            first = np.stack((src, dst + n))
            second = first[:, local] - n
        else:
            second = np.tile(np.arange(len(ix)), (2, 1))
            first = second + n
        def tensor(a):
            return torch.as_tensor(a, device=self.device, dtype=torch.long)
        values = self.nodes[torch.from_numpy(ix)].to(self.device) if self.host_nodes else self.nodes[tensor(ix)]
        return (tensor(m.indices[ix]), values, tensor(owner),
                tensor(first), tensor(second), torch.as_tensor(m.data[ix], device=self.device))


def scale_nodes(nodes, matrix, tr, saved):
    # Fit only on training nodes. Bound peak RAM independently of cohort size.
    scaler = StandardScaler()
    for rows in batches(tr, 1024):
        _, indices = segments(matrix.indptr, rows)
        if indices.size:
            scaler.partial_fit(nodes[indices])
    if not hasattr(scaler, 'mean_'):
        raise ValueError('训练集中没有可用的变异基因节点')
    saved['node'] = (torch.from_numpy(scaler.mean_), torch.from_numpy(scaler.scale_))
    for block in batches(nodes, 131072):
        block[:] = scaler.transform(block).clip(-5, 5)


class PersonalGAT(nn.Module):
    def __init__(self, node_dim, tab_dim, hidden=16, dropout=.3):
        super().__init__()
        self.gene = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, hidden), nn.GELU())
        self.variant = nn.Sequential(nn.LayerNorm(node_dim), nn.Linear(node_dim, hidden), nn.GELU())
        self.norm = nn.LayerNorm(hidden)
        self.first = GraphAttention(hidden, 2)
        self.second = GraphAttention(hidden, 2)
        self.attention = nn.Linear(3 * hidden, 1)
        self.readout = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )
        self.tab = nn.Linear(tab_dim, 1)
        self.graph_gate = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.tab.weight)
        nn.init.zeros_(self.tab.bias)

    def forward(self, genes, batch, tab):
        gene_ids, variants, owner, first, second, burden = batch
        tab_logit = self.tab(tab)
        if not len(gene_ids):
            pooled = tab.new_zeros((len(tab), self.attention.in_features))
            return (tab_logit + self.readout(pooled)).flatten()
        bank = self.gene(genes)
        before = self.norm(bank[gene_ids] + self.variant(variants))
        # All messages are sample-specific and destinations are affected genes only.
        context = self.first(torch.cat((bank, before)), first)[len(bank):]
        after = self.second(context, second)
        h = torch.cat((before, context, after), dim=1)
        weight = burden[:, None] * self.attention(h).clamp(-5, 5).exp()
        sums = h.new_zeros((len(tab), h.shape[1])).index_add_(0, owner, weight * h)
        norms = h.new_zeros((len(tab), 1)).index_add_(0, owner, weight)
        pooled = sums / norms.clamp_min(1e-6)
        graph_logit = self.readout(pooled)
        return (tab_logit + self.graph_gate.sigmoid() * graph_logit).flatten()

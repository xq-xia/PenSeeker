import torch
from torch import nn
from torch.nn import functional as F


class GraphAttention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.heads = heads
        self.transform = nn.Linear(hidden, hidden, bias=False)
        self.source = nn.Parameter(torch.empty(heads, hidden // heads))
        self.target = nn.Parameter(torch.empty(heads, hidden // heads))
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.target)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x, edges):
        src, dst = edges
        h = self.transform(x).view(len(x), self.heads, -1)
        scores = F.leaky_relu((h * self.source).sum(-1)[src] +
                              (h * self.target).sum(-1)[dst], negative_slope=0.2)
        # 沿每个目标节点的入边分别做稳定 softmax，每个节点都有自环。
        maxima = scores.new_full((len(x), self.heads), -torch.inf)
        maxima.scatter_reduce_(0, dst[:, None].expand_as(scores), scores.detach(), 'amax')
        weights = (scores - maxima[dst]).exp()
        denom = torch.zeros_like(maxima).index_add_(0, dst, weights)
        attention = weights / denom[dst]
        messages = h[src] * attention.unsqueeze(-1)
        aggregated = torch.zeros_like(h).index_add_(0, dst, messages)
        return self.norm(x + F.elu(aggregated.flatten(1)))

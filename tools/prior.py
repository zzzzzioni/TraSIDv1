"""Personalized prior pi_u over items (and its per-digit SID marginals) for MaskGR/Beauty.

    pi_u(i) ∝ w_pop * pop(i) + w_sem * sem(i | H_u) + w_tr * trans(i | H_u) + w_rep * rep(i | H_u)
    pi_u^{(l)}(c) = sum_{i : SID(i)_l = c} pi_u(i)

Every component is a probability distribution over the 12,101 items, so the weights are
mixture weights. No learnable parameters.

  pop    item frequency over the TRAIN split (u[:-2] of every user).
  sem    SID-prefix similarity to the history: for each history item h (recency weight
         gamma^age), mass spread uniformly over the items that share h's length-l prefix,
         mixed over prefix lengths l=1..4 with weights ∝ 2^l. The SIDs are residual k-means
         of flan-t5-xl item-text embeddings, so a shared prefix = a semantic neighbourhood.
  trans  item->next-item transition counts from consecutive pairs in the TRAIN split,
         applied to the last `trans_k` history items (recency-weighted), add-one smoothed
         toward pop for unseen rows.
  rep    the user's own history items (recency-weighted).

Leakage contract
  Counts (pop, trans) come only from the train split u[:-2]. The history passed in is the
  prefix strictly before the target: val target u[-2] with history u[:-2]; test target u[-1]
  with history u[:-1]. For training-time corruption use `leave_one_out` (see fastrain arms):
  the corrupted item's own contribution is removed so pi_u never contains the item it is
  standing in for -- matching test time, where the target is never in the history.
"""
import numpy as np
import scipy.sparse as sp
import torch

NH = 5


class ItemPrior:
    def __init__(self, table, train_hist, n_items, gamma=0.8, trans_k=3, floor=1e-6):
        """table: [n_items, 5] SID codes (0-based items). train_hist: list of train-split item lists."""
        self.N = n_items
        self.table = torch.as_tensor(table).long()
        self.gamma, self.trans_k, self.floor = gamma, trans_k, floor
        pop = np.zeros(n_items)
        r, c = [], []
        for h in train_hist:
            np.add.at(pop, h, 1)
            r += h[:-1]; c += h[1:]
        self.pop = torch.tensor((pop + 1) / (pop + 1).sum(), dtype=torch.float32)  # add-one: no zeros
        T = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n_items, n_items))
        self.T = T
        self.T_rowsum = np.asarray(T.sum(1)).ravel()
        # prefix groups: for l=1..4, id of the length-l prefix of each item, and group sizes
        self.prefix_ids, self.prefix_sizes = [], []
        for l in range(1, 5):
            _, inv, cnt = np.unique(self.table[:, :l].numpy(), axis=0, return_inverse=True, return_counts=True)
            inv = inv.ravel()
            self.prefix_ids.append(torch.tensor(inv)); self.prefix_sizes.append(torch.tensor(cnt, dtype=torch.float32))
        self.lw = torch.tensor([2.0 ** l for l in range(1, 5)]); self.lw /= self.lw.sum()

    # ----------------------------------------------------------- components, [B, N]
    def _recency(self, hist):
        L = len(hist)
        return np.array([self.gamma ** (L - 1 - j) for j in range(L)])

    def components(self, hists):
        B, N = len(hists), self.N
        rep = torch.zeros(B, N); sem = torch.zeros(B, N); tr = torch.zeros(B, N)
        pop = self.pop.unsqueeze(0).expand(B, N)
        for b, h in enumerate(hists):
            if len(h) == 0:
                rep[b] = sem[b] = tr[b] = self.pop
                continue
            w = torch.tensor(self._recency(h), dtype=torch.float32); w /= w.sum()
            hi = torch.tensor(h)
            rep[b].index_add_(0, hi, w)
            for li in range(4):
                pid = self.prefix_ids[li]
                g = torch.zeros(len(self.prefix_sizes[li])).index_add_(0, pid[hi], w)  # mass per prefix group
                sem[b] += self.lw[li] * g[pid] / self.prefix_sizes[li][pid]
            last = h[-self.trans_k:]
            wl = torch.tensor(self._recency(last), dtype=torch.float32); wl /= wl.sum()
            for j, it in enumerate(last):
                row = torch.tensor(self.T[it].toarray().ravel(), dtype=torch.float32)
                rs = self.T_rowsum[it]
                # add-one-style smoothing toward pop (alpha=1 pseudo-count): unseen row -> pop
                tr[b] += wl[j] * (row + self.pop) / (rs + 1.0)
        return {"pop": pop, "sem": sem, "trans": tr, "rep": rep}

    def mix(self, comps, weights):
        tot = sum(weights.values())
        p = sum(weights[k] / tot * comps[k] for k in weights if weights[k] > 0)
        p = (1 - self.floor) * p + self.floor / self.N
        return p / p.sum(-1, keepdim=True)

    def marginals(self, p_item):
        """[B, N] item distribution -> [B, 5, 256] per-digit marginals (floored, renormalized)."""
        B = p_item.shape[0]
        out = torch.zeros(B, NH, 256, dtype=torch.float64)
        for l in range(NH):
            out[:, l].scatter_add_(1, self.table[:, l].unsqueeze(0).expand(B, -1), p_item.double())
        out = (1 - 1e-6) * out + 1e-6 / 256
        return (out / out.sum(-1, keepdim=True)).float()


def rank_metrics(scores, targets, ks=(5, 10)):
    """Pessimistic ties: rank = #items with score >= target's score, minus the target itself."""
    st = scores.gather(1, targets.view(-1, 1))
    rank = (scores >= st).sum(1) - 1  # 0 = top
    out = {}
    for k in ks:
        hit = (rank < k).float()
        out[f"recall@{k}"] = hit
        out[f"ndcg@{k}"] = hit / torch.log2(rank.float() + 2)
    return out

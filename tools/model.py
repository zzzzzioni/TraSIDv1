"""The model: MaskGR backbone + SID head + learned multi-trigger transition prior.

For a target slot k of a sequence with history h, every catalogue item j gets the score
    score(j) = S(j | h, k) + alpha * log pi(j | h)
  S   : SID head, the sum over the 5 SID digits of <encoder state of digit l, embedding of j's code at digit l>
  pi  : trigger prior. Every observed history item i_m before the slot (a "trigger") proposes next items with a
        Dirichlet-smoothed row of the training transition counts C,
            tau_m(j) = (C[i_m, j] + beta * rho_j) / (n_{i_m} + beta),      rho = softmax(b)  (learned popularity),
        and an attention over {null, triggers} (query = slot state, keys = history block states) mixes them:
            pi(j | h) = w_null * rho_j + sum_m w_m * tau_m(j).
        b, beta, the attention projections, the null vector and alpha are learned with the rest of the model.
  Leave-one-out counts: during training the (trigger -> target) pair of a trigger that directly precedes the target
  is removed from C, because a test pair is never contained in the training counts.
"""
import math

import numpy as np
import scipy.sparse as sp
import torch

from data import NH, PAD, build_backbone, data_paths, load_splits

K = 256  # codes per SID digit


# ----------------------------------------------------------------------------- SID <-> item
class SidIndex:
    """Map 5-digit SIDs to item ids (SIDs are unique thanks to the last, de-duplicating digit)."""

    def __init__(self, table):
        self.table = table.long()  # [N, 5]
        code = self.encode(self.table)
        assert code.unique().numel() == code.numel(), "SIDs must be unique"
        self.sorted_code, self.order = code.sort()

    @staticmethod
    def encode(sid):  # [..., 5] -> int64
        m = torch.tensor([K ** i for i in range(NH)], device=sid.device, dtype=torch.long)
        return (sid.long() * m).sum(-1)

    def to(self, device):
        self.table, self.sorted_code, self.order = self.table.to(device), self.sorted_code.to(device), self.order.to(device)
        return self

    def items(self, sid):
        """[..., 5] codes -> item ids; -1 where the tuple is not a catalogue SID."""
        c = self.encode(sid)
        pos = torch.searchsorted(self.sorted_code, c).clamp_max(len(self.sorted_code) - 1)
        hit = self.sorted_code[pos] == c
        return torch.where(hit, self.order[pos], torch.full_like(c, -1))


def block_items(index, x):
    """tokens [B, L] -> item id of every 5-token block [B, L/5]; -1 for padding blocks."""
    B, L = x.shape
    blocks = x.view(B, L // NH, NH)
    items = index.items(blocks.clamp_min(0))
    return torch.where((blocks == PAD).any(-1), torch.full_like(items, -1), items)


def put_block(row, tidx, vals):
    r = row.clone()
    r.scatter_(1, tidx, vals)
    return r


# ----------------------------------------------------------------------------- encoder
class LevelEmbedding(torch.nn.Module):
    """Per-token corruption level in [0, 1] -> d-dim vector added to the input embedding (zero-initialised output)."""

    def __init__(self, d, nfreq=16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000.0), nfreq)), persistent=False)
        self.lin = torch.nn.Linear(2 * nfreq, d)
        torch.nn.init.zeros_(self.lin.weight)
        torch.nn.init.zeros_(self.lin.bias)

    def forward(self, t):
        a = t.unsqueeze(-1) * self.freqs
        return self.lin(torch.cat([a.sin(), a.cos()], -1))


def encode(m, x_raw, level):
    """MaskGR encoder pass. x_raw [B, L]: codes 0..255 / MASK / PAD; level [B, L]: per-token corruption level."""
    xt, _ = m.transform_input_and_labels(x_raw, None, None)
    pad = xt == m.num_embeddings_per_hierarchy * m.num_hierarchies
    emb = m.item_sid_embedding_table_encoder(xt)
    emb = emb + m.level_emb(level) * (~pad).unsqueeze(-1)
    out = m.model(emb, src_key_padding_mask=pad)
    return out / math.sqrt(m.embedding_dim)


def item_logits(m, out_blocks, table):
    """SID head: encoder states of the 5 digits of each slot [M, 5, d] -> S [M, N] (sum of digit logits)."""
    W = m.item_sid_embedding_table_encoder.weight
    E = m.num_embeddings_per_hierarchy
    S = 0
    for l in range(NH):
        lg = out_blocks[:, l].float() @ W[l * E:l * E + K].float().t()           # [M, 256]
        S = S + lg[:, table[:, l]]
    return S


# ----------------------------------------------------------------------------- trigger prior
class TriggerPrior(torch.nn.Module):
    def __init__(self, d, counts):
        super().__init__()
        N = counts.shape[0]
        self.register_buffer("C", counts.float(), persistent=False)            # training transition counts [N, N]
        self.register_buffer("Cn", counts.float().sum(1), persistent=False)    # row sums n_i
        self.log_beta = torch.nn.Parameter(torch.tensor(0.0))                  # Dirichlet concentration beta
        self.bias = torch.nn.Parameter(torch.zeros(N))                         # rho = softmax(bias)
        self.qp = torch.nn.Linear(d, d)                                        # attention query projection
        self.kp = torch.nn.Linear(d, d)                                        # attention key projection
        self.null = torch.nn.Parameter(torch.zeros(d))                         # "no trigger" key
        self.alpha = torch.nn.Parameter(torch.tensor(1.0))                     # weight of log pi in the score

    def log_pi(self, q, tb, V, keys, items, loo=None):
        """q [M, d] slot states; tb [M] row of each slot; V [M, J] usable triggers; keys [B, J, d] history block
        states; items [B, J] item ids. loo = (targets [M], slot positions [M]) during training. -> log pi [M, N]."""
        q, keys = q.float(), keys.float()
        d = q.shape[-1]
        qq = self.qp(q)
        s = torch.einsum("md,mjd->mj", qq, self.kp(keys[tb])) / math.sqrt(d)
        s = s.masked_fill(~V, float("-inf"))
        s0 = (qq * self.null).sum(-1, keepdim=True) / math.sqrt(d)
        lw = torch.log_softmax(torch.cat([s0, s], 1), 1)                       # [M, 1+J]: null, triggers
        pm, pk = V.nonzero(as_tuple=True)                                      # (slot, trigger) pairs
        src = items[tb[pm], pk]
        base = torch.softmax(self.bias, 0)[None]
        cnt, n = self.C[src], self.Cn[src]
        if loo is not None:   # remove the target's own pair when the trigger directly precedes it
            y, tj = loo
            own = (pk == tj[pm] - 1).float()
            cnt = cnt.index_put((torch.arange(len(pm), device=cnt.device), y[pm]), -own, accumulate=True)
            n = n - own
        beta = self.log_beta.exp()
        ltau = ((cnt + beta * base) / (n + beta)[:, None]).clamp_min(1e-30).log()   # [P, N]
        pi = lw[:, :1].exp() * torch.softmax(self.bias, 0)[None]
        pi = pi.index_add(0, pm, (lw[pm, 1 + pk, None] + ltau).exp())
        return pi.clamp_min(1e-30).log()


def transition_counts(hist, N):
    """C[i, j] = number of times j directly follows i in the training part of the sequences (dense float32)."""
    r, c = [], []
    for h in hist:
        r += h[:-1]
        c += h[1:]
    return torch.from_numpy(sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(N, N)).toarray())


def slot_logits(m, out, items, obs, tb, tj, table, y=None):
    """Scores of all items for the slots (tb, tj): S + alpha * log pi. out [B, L, d] encoder states; obs [B, J]
    observed (unmasked, non-padding) blocks; usable triggers = observed blocks strictly before the slot.
    y (training targets) switches on the leave-one-out counts."""
    B, L, d = out.shape
    J = L // NH
    blk = out.view(B, J, NH, d)
    ob = blk[tb, tj]                                                            # [M, 5, d]
    lg = item_logits(m, ob, table)
    V = obs[tb] & (torch.arange(J, device=out.device)[None] < tj[:, None])
    loo = None if y is None else (y, tj)
    lp = m.trigger_prior.log_pi(ob.mean(1), tb, V, blk.mean(2), items.clamp_min(0), loo=loo)
    return lg.float() + m.trigger_prior.alpha * lp


def build_model(data_name, device):
    """-> (model, data splits, SidIndex, SID table [N, 5]) on `device`."""
    m = build_backbone(data_paths(data_name)[1])
    data = load_splits(data_name)
    m.trigger_prior = TriggerPrior(m.embedding_dim, transition_counts(data.hist, data.num_items))
    m.level_emb = LevelEmbedding(m.embedding_dim)
    return m.to(device), data, SidIndex(data.table).to(device), data.table.to(device)

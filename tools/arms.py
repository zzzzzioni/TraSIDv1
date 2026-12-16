"""Corruption arms (RQ1-RQ3) and the non-absorbing reverse decoder (RQ2) on top of MaskGR.

Arms (all share MaskGR's encoder, embedding table, loss, 1/f weighting and region sampler)
---------------------------------------------------------------------------------------
For every training row:  f ~ U(0,1), region R = {non-pad token : Bernoulli(f)}  (exactly
MaskGR's masked set).  The arms differ ONLY in what is written into R:

  mask   R -> [MASK]                                    (= MaskGR, unchanged code path)
  unif   non-absorbing keep-or-resample inside R at level t ~ U(0,1):
         x_t = x_0 w.p. 1-t, else ~ nu_l = uniform over the codes used at digit l
  pers   same kernel with nu_l = pi_u^{(-j)}_l, the user's per-digit prior built from the
         OTHER items of the row (leave-one-out: never contains the item it replaces)

  q(x_t | x_0, u) = (1-t) delta_{x_0} + t nu_u      (closed-form marginal of the per-step
  keep-or-resample kernel (1-beta) delta + beta nu_u, with 1-t = prod(1-beta)).

The non-absorbing arms add one input: a noise-level embedding (t on R, 0 elsewhere), zero-
initialised. The model therefore knows WHICH SLOT is noisy and HOW noisy, but not which
tokens were resampled -- the same information DiffGRM-PND's denoiser had (target block + t).
Without it the test-time target slot (a plausible-looking pi_u sample at the end of a clean
history) would be indistinguishable from history.  Loss: CE on every R token (the model
cannot tell kept from resampled, so all of R is a prediction target), weight 1/f, normalised
by sum(weights) -- identical to MaskGR's weighting.

Reverse process (non-absorbing arms)
  x_1 ~ nu_u (personalised init) or uniform (RQ2 ablation); levels 1 = t_S > ... > t_0 = 0;
  at each step p(x_0 | x_t) from the model (restricted to digit l's valid codes), then
  x_{t'} ~ q(x_{t'} | x_t, p(x_0)) with the analytic posterior of the keep-or-resample kernel
  (port of DiffGRM genrec/pnd/kernel.py, re-tested here against brute force).
  The final p(x_0) of each chain scores the whole catalogue: s(i) = log mean_c prod_l p_l^c(sid_l(i)).
"""
import math

import torch
import torch.nn.functional as F

NH, K = 5, 256
PAD, MASK = -1, 256


# ------------------------------------------------------------------ item lookup
class SidIndex:
    """Map 5-digit SIDs <-> item ids (SIDs are unique thanks to the dedup digit)."""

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


# ------------------------------------------------------------------ kernel prior
class KernelPrior:
    """Per-digit prior for slot j of a row:

      nu[j, l] = w_pop pop_l + w_sem mean_{h != j} S_h[l] + w_rep mean_{h != j} onehot(sid_h[l])
               + w_tr  sum_{k=1..3} g_k Tr_{item_{j-k}}[l]        (causal: only EARLIER items)

    S_h  = per-digit marginal of the SID-prefix 'sem' distribution of item h (tools/prior.py).
    Tr_h = per-digit marginal of h's train-split next-item distribution, smoothed toward pop
           exactly as tools/prior.py ('trans' component), g_k = gamma^(k-1) normalised over
           the earlier items that exist.
    Slot j never contributes to its own nu (sem/rep are leave-one-out, trans uses j-1..j-3),
    so at training time nu never contains the item it stands in for, matching test time where
    the target is the slot after the history. Missing parts (no other items / no earlier
    item) put their weight on pop.
    """

    def __init__(self, item_prior, w_pop, w_sem, w_rep, device, w_tr=0.0, trans_k=3, gamma=0.8):
        tot = w_pop + w_sem + w_rep + w_tr
        self.w_pop, self.w_sem, self.w_rep, self.w_tr = w_pop / tot, w_sem / tot, w_rep / tot, w_tr / tot
        self.trans_k, self.gamma = trans_k, gamma
        table = item_prior.table
        N = table.shape[0]
        self.pop = item_prior.marginals(item_prior.pop.unsqueeze(0))[0].to(device)  # [5,256]
        A = torch.zeros(N, NH, K)
        if self.w_sem > 0:
            for s in range(0, N, 512):
                hs = [[h] for h in range(s, min(N, s + 512))]
                A[s:s + 512] += self.w_sem * item_prior.marginals(item_prior.components(hs)["sem"])
        A += self.w_rep * F.one_hot(table, K).float()
        self.A = A.to(device)                            # [N,5,256] per-item LOO contribution
        self.Tr = None
        if self.w_tr > 0:
            Tr = torch.zeros(N, NH, K)
            T, rs = item_prior.T, item_prior.T_rowsum
            for s in range(0, N, 512):
                e = min(N, s + 512)
                rows = torch.tensor(T[s:e].toarray(), dtype=torch.float32)
                rows = (rows + item_prior.pop) / torch.tensor(rs[s:e] + 1.0, dtype=torch.float32)[:, None]
                Tr[s:e] = item_prior.marginals(rows)
            self.Tr = Tr.to(device)                      # [N,5,256]
        valid = torch.zeros(NH, K, dtype=torch.bool)
        for l in range(NH):
            valid[l, table[:, l].unique()] = True
        self.valid = valid.to(device)                    # codes that exist at each digit
        self.unif = (valid.float() / valid.float().sum(-1, keepdim=True)).to(device)

    def _trans(self, items):
        """items [B,J] left-aligned (-1 = empty) -> [B,J,5,256] causal trans part, has [B,J]."""
        B, J = items.shape
        out = torch.zeros(B, J, NH, K, device=items.device)
        wsum = torch.zeros(B, J, device=items.device)
        for k in range(1, self.trans_k + 1):
            prev = torch.full_like(items, -1)
            prev[:, k:] = items[:, :-k]
            ok = (prev >= 0).float()
            g = self.gamma ** (k - 1)
            out += g * ok[..., None, None] * self.Tr[prev.clamp_min(0)]
            wsum += g * ok
        return out / wsum.clamp_min(1e-12)[..., None, None], wsum > 0

    def _mix(self, hist_sum, n, tr=None, has_tr=None):
        """hist_sum [...,5,256] = sum of A over n other items -> normalized nu."""
        has = (n > 0).float()[..., None, None]
        h = hist_sum / n.clamp_min(1).float()[..., None, None]
        w_pop = self.w_pop + (1 - has) * (self.w_sem + self.w_rep)
        nu = has * h
        if self.w_tr > 0:
            ht = has_tr.float()[..., None, None]
            nu = nu + ht * self.w_tr * tr
            w_pop = w_pop + (1 - ht) * self.w_tr
        nu = nu + w_pop * self.pop
        nu = nu * self.valid
        return nu / nu.sum(-1, keepdim=True)

    def loo(self, items):
        """items [B, J] (-1 = empty slot) -> nu [B, J, 5, 256] for every slot."""
        ok = items >= 0
        A = self.A[items.clamp_min(0)] * ok[..., None, None]
        tot = A.sum(1, keepdim=True)
        n = ok.sum(1, keepdim=True) - ok.long()
        tr, has_tr = self._trans(items) if self.w_tr > 0 else (None, None)
        return self._mix(tot - A, n.expand_as(items), tr, has_tr)

    def full(self, items):
        """history items [B, J] (left-aligned, -1 after the history) -> nu [B,5,256] for the
        slot right after the history (the prediction target)."""
        B, J = items.shape
        ok = items >= 0
        n = ok.sum(1)
        A = (self.A[items.clamp_min(0)] * ok[..., None, None]).sum(1)
        tr = has_tr = None
        if self.w_tr > 0:
            ext = torch.cat([items, torch.full((B, 1), -1, device=items.device, dtype=items.dtype)], 1)
            # place the target slot at index n (first empty slot) and read its causal trans part
            trj, hj = self._trans(torch.where(torch.arange(J + 1, device=items.device)[None] < n[:, None], ext, -1))
            tr = trj[torch.arange(B), n]; has_tr = hj[torch.arange(B), n]
        return self._mix(A, n, tr, has_tr)


# ------------------------------------------------------------------ model add-on
class LevelEmbedding(torch.nn.Module):
    """Noise level t in [0,1] -> d-dim vector; zero-initialised output layer."""

    def __init__(self, d, nfreq=16):
        super().__init__()
        self.register_buffer("freqs", torch.exp(torch.linspace(0, math.log(1000.0), nfreq)), persistent=False)
        self.lin = torch.nn.Linear(2 * nfreq, d)
        torch.nn.init.zeros_(self.lin.weight); torch.nn.init.zeros_(self.lin.bias)

    def forward(self, t):
        a = t.unsqueeze(-1) * self.freqs
        return self.lin(torch.cat([a.sin(), a.cos()], -1))


def encode(module, x_raw, level=None):
    """MaskGR.forward with an optional level embedding. x_raw: codes 0..255 / MASK / PAD(-1)."""
    xt, _ = module.transform_input_and_labels(x_raw, None, None)
    pad = xt == module.num_embeddings_per_hierarchy * module.num_hierarchies
    emb = module.item_sid_embedding_table_encoder(xt)
    if level is not None:
        emb = emb + module.level_emb(level) * (~pad).unsqueeze(-1)
    out = module.model(emb, src_key_padding_mask=pad)
    return out / math.sqrt(module.embedding_dim)


# ------------------------------------------------------------------ training corruption
def corrupt_na(x, nu_tok, t_fixed=None, gen=None):
    """Non-absorbing corruption of a raw token batch.

    x [B,L] codes with PAD=-1; nu_tok [B,L,256] per-token noise distribution (rows of pad
    tokens are ignored).  Returns xin, level [B,L], region mask, f [B].
    """
    B, L = x.shape
    dev = x.device
    valid = x != PAD
    f = torch.rand(B, device=dev, generator=gen)
    region = (torch.rand(B, L, device=dev, generator=gen) < f[:, None]) & valid
    t = torch.full((B,), float(t_fixed), device=dev) if t_fixed is not None else torch.rand(B, device=dev, generator=gen)
    resample = region & (torch.rand(B, L, device=dev, generator=gen) < t[:, None])
    probs = nu_tok[resample]
    noise = torch.multinomial(probs, 1, generator=gen).squeeze(-1) if probs.numel() else probs.new_zeros(0, dtype=torch.long)
    xin = x.clone()
    xin[resample] = noise
    level = torch.where(region, t[:, None].expand(B, L), torch.zeros(B, L, device=dev))
    return xin, level, region, f


def na_loss(module, x, xin, level, region, f):
    """Weighted CE (MaskGR's FullBatchCrossEntropyLoss) on all region tokens, normalised."""
    out = encode(module, xin, level)
    loc = torch.nonzero(region)                                   # [M,2]
    labels = x[region] + (loc[:, 1] % NH) * module.num_embeddings_per_hierarchy
    w = 1.0 / f[loc[:, 0]]
    loss = module.loss_function(query_embeddings=out, key_embeddings=module.item_sid_embedding_table_encoder.weight,
                                label_locations=loc, labels=labels, weights=w)
    return loss / w.sum(), float(w.sum())


def token_nu(kp, x, kind):
    """Per-token noise distribution for a raw batch x [B,L] (L multiple of 5)."""
    B, L = x.shape
    J = L // NH
    dig = torch.arange(L, device=x.device) % NH
    if kind == "unif":
        return kp.unif[dig].unsqueeze(0).expand(B, L, K)
    items = kp_items(kp, x)                                       # [B,J]
    nu = kp.loo(items)                                            # [B,J,5,256]
    return nu.reshape(B, J * NH, K)  # slot j, digit l -> position 5j+l


def kp_items(kp, x):
    B, L = x.shape
    blocks = x.view(B, L // NH, NH)
    items = kp.index.items(blocks.clamp_min(0))
    return torch.where((blocks == PAD).any(-1), torch.full_like(items, -1), items)


# ------------------------------------------------------------------ analytic posterior
def posterior(x_t, p_x0, t, t_prev, nu, eps=1e-12):
    """p(x_{t'} | x_t) = sum_m p(x0=m) q(x_{t'} | x_t, x0=m) for the keep-or-resample kernel
    with forward marginal q(x_t|x0) = (1-t) delta + t nu and t' < t.
    x_t [...]; p_x0, nu [..., K]; t, t_prev broadcastable to [...,1].  Port of DiffGRM kernel."""
    bar_t, bar_prev = 1.0 - t, 1.0 - t_prev
    beta = 1.0 - bar_t / bar_prev.clamp_min(eps)          # one-step resample prob t' -> t
    nu, p = nu.double(), p_x0.double().clamp_min(0)
    p = p / p.sum(-1, keepdim=True).clamp_min(eps)
    idx = x_t.long().unsqueeze(-1)
    oh = torch.zeros_like(nu).scatter_(-1, idx, 1.0)
    nu_j = nu.gather(-1, idx)
    Z = (bar_t * oh + (1 - bar_t) * nu_j).clamp_min(eps)   # q(x_t=j | x0=m)
    w = p / Z
    W = w.sum(-1, keepdim=True)
    A = bar_prev * w + (1 - bar_prev) * nu * W            # sum_m w(m) q(x_{t'}=k | x0=m)
    Bk = (1 - beta) * oh + beta * nu_j                    # q(x_t=j | x_{t'}=k)
    post = (A * Bk).clamp_min(0)
    return (post / post.sum(-1, keepdim=True).clamp_min(eps)).float()


# ------------------------------------------------------------------ decoding / scoring
@torch.no_grad()
def digit_probs(module, out_tgt, kp):
    """Encoder outputs at the 5 target positions [B,5,d] -> p(x_0) [B,5,256] over valid codes."""
    W = module.item_sid_embedding_table_encoder.weight
    E = module.num_embeddings_per_hierarchy
    logits = torch.stack([out_tgt[:, l] @ W[l * E:l * E + K].t() for l in range(NH)], 1)
    logits = logits.float().masked_fill(~kp.valid, float("-inf"))
    return logits.softmax(-1)


@torch.no_grad()
def score_catalog(p_x0_chains, table):
    """p [B,C,5,256] -> item log-scores [B,N]: log mean_c prod_l p_l^c(sid_l(i))."""
    B, C = p_x0_chains.shape[:2]
    lp = p_x0_chains.clamp_min(1e-30).log()
    s = sum(lp[:, :, l, :][:, :, table[:, l]] for l in range(NH))  # [B,C,N]
    return torch.logsumexp(s, 1) - math.log(C)


def _put(row, tidx, vals):
    r = row.clone(); r.scatter_(1, tidx, vals); return r


@torch.no_grad()
def decode_na(module, row, tstart, nu, kp, steps, chains, init, gen=None, pi=None, guide=None):
    """Reverse process on the target block of right-padded eval rows.

    row [B,L] raw codes (target block content ignored), tstart [B] index of the block's first
    token, nu [B,5,256] the prior of the trained kernel (used by the posterior), init in
    {'nu' (= that kernel prior), 'unif', 'pi' (= the personalised prior `pi`, [B,5,256])}.
    Returns p(x_0) of each chain, [B,C,5,256].
    """
    B = row.shape[0]
    dev = row.device
    r = row.repeat_interleave(chains, 0)
    tidx = (tstart.repeat_interleave(chains, 0)[:, None] + torch.arange(NH, device=dev))
    nu_c = nu.repeat_interleave(chains, 0)
    if init == "nu":
        start = nu_c
    elif init == "unif":
        start = kp.unif.unsqueeze(0).expand_as(nu_c)
    elif init == "pi":
        start = pi.repeat_interleave(chains, 0)
    else:
        raise ValueError(init)
    x = torch.multinomial(start.reshape(-1, K), 1, generator=gen).view(-1, NH)
    levels = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    lev0 = torch.zeros(r.shape, device=dev)
    for s in range(steps):
        t, tp = levels[s], levels[s + 1]
        lev = lev0.scatter(1, tidx, t.expand(tidx.shape).contiguous())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = encode(module, _put(r, tidx, x), lev)
        p = digit_probs(module, out.gather(1, tidx[..., None].expand(-1, -1, out.shape[-1])).float(), kp)
        if guide is not None:  # guide(p [B*C,5,K], is_last) -> p'; None = unguided (original path)
            p = guide(p, s == steps - 1)
        if s == steps - 1:
            return p.view(B, chains, NH, K)
        post = posterior(x, p, t.view(1, 1, 1), tp.view(1, 1, 1), nu_c)
        x = torch.multinomial(post.reshape(-1, K), 1, generator=gen).view(-1, NH)


@torch.no_grad()
def oneshot_mask(module, row, tstart, kp):
    """MaskGR one-shot: all-[MASK] target block, factorised p(x_0) [B,1,5,256]."""
    tidx = tstart[:, None] + torch.arange(NH, device=row.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = encode(module, _put(row, tidx, torch.full_like(tidx, MASK)), None)
    return digit_probs(module, out.gather(1, tidx[..., None].expand(-1, -1, out.shape[-1])).float(), kp).unsqueeze(1)

"""Hierarchical personalised kernel over ITEMS (state = a whole catalogue item, i.e. a valid 5-digit SID).

Subtree-resample kernels. For a user prior pi over items and prefix depth k in {0..4}:
    R_k(x -> z) = pi(z) / pi(S_k(x)) * 1[z in S_k(x)]        S_k(x) = items sharing x's length-k prefix
    R_5 = identity  (depth 5 = the item itself; level 5 is the dedup digit)
Resampling inside the depth-k subtree then inside the depth-j subtree is a depth-min(j,k) resample:
    R_j R_k = R_min(j,k)
so mixtures M_a = sum_k a_k R_k compose by multiplying their TAILS  S_a(l) = sum_{k>=l} a_k  (l=1..5):
    S_{a o b}(l) = S_a(l) * S_b(l).
Forward process: tails S_t(l) = (1-t)^{b_l} (prob. the first l digits are untouched at level t), b
non-decreasing in l (fine digits corrupt first). The t'->t transition has tails S_t/S_t' (valid: <= 1 and
non-increasing in l because b is non-decreasing). t=1: S=0 -> x_1 ~ pi. b = (1,1,1,1,1) is the flat
item-level keep-or-resample  (1-t) delta + t pi.

Prior pi_u (per slot): mixture of pop and the item->next-item transitions of the previous <= trans_k items
(recency gamma), add-one smoothed toward pop -- the same formula as prior.ItemPrior with weights
{pop, trans}. Training corruption removes the slot's own (prev -> x0) transition from the counts
(leave-one-out): train counts come from the same rows, test targets are never counted.

Posterior (reverse step t -> t', current item y, model belief p(x0) over items):
    p(z | y) ∝ q(y | z; t'->t) * sum_x [p(x) / q(y | x; t)] * q(z | x; t')
Every q(.|.) depends on its two items only through their prefix-match depth, so with
w(x) = p(x)/q(y|x) the sum is  sum_k a'_k pi(z)/pi(S_k(z)) * W_k(z),  W_k(z) = sum_{x in S_k(z)} w(x),
i.e. O(N * 5) group sums per row instead of O(N^2).
"""
import torch

import arms as A

NH, K = A.NH, A.K
LEVELS = 5


class HierKernel:
    def __init__(self, item_prior, table, b, prior_w, device, trans_k=3, gamma=None, floor=None):
        self.dev = device
        self.N = table.shape[0]
        self.table = table.long().to(device)                                    # [N,5]
        self.b = torch.tensor(b, dtype=torch.float32, device=device)
        assert len(b) == LEVELS and all(b[i] <= b[i + 1] for i in range(LEVELS - 1)), "b must be non-decreasing"
        self.trans_k = trans_k
        self.gamma = item_prior.gamma if gamma is None else gamma
        self.floor = item_prior.floor if floor is None else floor
        tot = sum(prior_w.values())
        assert set(prior_w) <= {"pop", "trans"}, "item-level kernel prior supports pop/trans only"
        self.w_pop, self.w_tr = prior_w.get("pop", 0) / tot, prior_w.get("trans", 0) / tot
        self.pop = item_prior.pop.to(device)                                     # [N], add-one
        self.T = torch.tensor(item_prior.T.toarray(), dtype=torch.float32, device=device)  # [N,N] counts
        self.rs = self.T.sum(1)
        # group id of every item at depth k=1..4 (prefix of length k) and k=5 (the item itself)
        gids = [item_prior.prefix_ids[k].long().to(device) for k in range(4)] + [torch.arange(self.N, device=device)]
        self.gids = gids
        self.G = [int(g.max()) + 1 for g in gids]

    # ------------------------------------------------------------------ schedule
    def tails(self, t):
        """t [...] -> S [..., 5]: P(first l digits untouched), l = 1..5."""
        return (1 - t.unsqueeze(-1)).clamp_min(0) ** self.b

    @staticmethod
    def depth_probs(S):
        """tails [...,5] -> P(depth = k), k = 0..5 [...,6]."""
        one = torch.ones_like(S[..., :1]); zero = torch.zeros_like(S[..., :1])
        hi = torch.cat([one, S], -1); lo = torch.cat([S, zero], -1)
        return (hi - lo).clamp_min(0)

    def digit_levels(self, t):
        """t [...] -> per-digit corruption prob 1 - S_l(t) [...,5] (what the level embedding sees)."""
        return 1 - self.tails(t)

    # ------------------------------------------------------------------ prior
    def prior(self, prev, loo_target=None):
        """prev [M, trans_k] previous items, most recent first (-1 = none) -> pi [M, N].
        loo_target [M] (or None): remove one (prev[:,0] -> target) count (training-time leave-one-out)."""
        M = prev.shape[0]
        tr = torch.zeros(M, self.N, device=self.dev)
        wsum = torch.zeros(M, device=self.dev)
        for k in range(self.trans_k):
            p = prev[:, k]
            ok = p >= 0
            g = self.gamma ** k
            rows = self.T[p.clamp_min(0)]
            rs = self.rs[p.clamp_min(0)]
            if k == 0 and loo_target is not None:
                has = ok & (rows.gather(1, loo_target[:, None]).squeeze(1) >= 1)
                rows = rows.scatter_add(1, loo_target[:, None], -has.float()[:, None])
                rs = rs - has.float()
            tr += (g * ok.float())[:, None] * (rows + self.pop) / (rs + 1.0)[:, None]
            wsum += g * ok.float()
        tr = torch.where(wsum[:, None] > 0, tr / wsum.clamp_min(1e-12)[:, None], self.pop.expand(M, -1))
        p = self.w_pop * self.pop + self.w_tr * tr
        p = (1 - self.floor) * p + self.floor / self.N
        return p / p.sum(-1, keepdim=True)

    def group_mass(self, pi):
        """pi [M,N] -> list over k=0..5 of pi(S_k(z)) [M,N] (k=0: 1, k=5: pi itself)."""
        out = [torch.ones_like(pi)]
        for k in range(4):
            g = torch.zeros(pi.shape[0], self.G[k], device=self.dev).index_add_(1, self.gids[k], pi)
            out.append(g[:, self.gids[k]])
        out.append(pi)
        return out

    # ------------------------------------------------------------------ forward sampling
    def sample_forward(self, x0, t, pi, gen=None):
        """x0 [M] items, t [M], pi [M,N] -> x_t [M] items (exact draw from sum_k a_k(t) R_k(x0, .))."""
        dp = self.depth_probs(self.tails(t))                                   # [M,6]
        depth = torch.multinomial(dp, 1, generator=gen).squeeze(1)              # 0..5
        out = x0.clone()
        for k in range(5):
            sel = depth == k
            if not sel.any():
                continue
            w = pi[sel]
            if k > 0:
                w = w * (self.gids[k - 1][None, :] == self.gids[k - 1][x0[sel]][:, None])
            out[sel] = torch.multinomial(w, 1, generator=gen).squeeze(1)
        return out

    # ------------------------------------------------------------------ prefix match depth
    def match_depth(self, y):
        """y [M] -> m [M,N]: number of leading levels (0..5) on which every item z agrees with y."""
        alive = torch.ones(y.shape[0], self.N, dtype=torch.bool, device=self.dev)
        m = torch.zeros(y.shape[0], self.N, dtype=torch.long, device=self.dev)
        for g in self.gids:
            alive &= g[None, :] == g[y][:, None]
            m += alive
        return m

    def _cond_given(self, a, m, pi_y, gm_y):
        """sum_k a_k R_k(z -> y) for all z, given y: a [M,6], m [M,N] = depth(z,y), pi_y [M], gm_y [M,6]
        (pi(S_k(y)), k=0..5). R_k(z->y) = pi(y)/pi(S_k(y)) if m >= k (k<5); R_5 = 1[m == 5]."""
        v = a[:, :5] * pi_y[:, None] / gm_y[:, :5]                              # [M,5], k = 0..4
        cv = v.cumsum(1)                                                        # sum_{j<=k} v_j
        out = cv.gather(1, m.clamp_max(4))                                      # [M,N]
        return out + a[:, 5:6] * (m == 5).float()

    def posterior(self, y, p_items, t, tp, pi):
        """y [M] current items at level t; p_items [M,N] model p(x0); pi [M,N]; t > tp scalars -> p(x_tp | y) [M,N]."""
        M = y.shape[0]
        t = torch.as_tensor(t, device=self.dev, dtype=torch.float32)
        tp = torch.as_tensor(tp, device=self.dev, dtype=torch.float32)
        St, Stp = self.tails(t), self.tails(tp)
        a_t = self.depth_probs(St).expand(M, -1)                                # q(.|x0; t)
        a_tp = self.depth_probs(Stp).expand(M, -1)                              # q(.|x0; t')
        c = self.depth_probs(St / Stp.clamp_min(1e-30)).expand(M, -1)           # q(.|.; t'->t)
        pi64, p64 = pi.double(), p_items.double()
        gm = [g.double() for g in self.group_mass(pi)]                          # k = 0..5, [M,N]
        m = self.match_depth(y)                                                 # [M,N] depth(x, y)
        ar = torch.arange(M, device=self.dev)
        pi_y = pi64[ar, y]
        gm_y = torch.stack([g[ar, y] for g in gm], 1)                           # [M,6]
        q_y_given_x = self._cond_given(a_t.double(), m, pi_y, gm_y)             # [M,N]
        w = p64 / q_y_given_x.clamp_min(1e-300)
        acc = a_tp[:, 5:6].double() * w                                          # k = 5 (identity)
        acc = acc + a_tp[:, 0:1].double() * pi64 * w.sum(1, keepdim=True)        # k = 0
        for k in range(1, 5):
            Wk = torch.zeros(M, self.G[k - 1], device=self.dev, dtype=torch.float64).index_add_(1, self.gids[k - 1], w)
            acc = acc + a_tp[:, k:k + 1].double() * pi64 / gm[k] * Wk[:, self.gids[k - 1]]
        lik = self._cond_given(c.double(), m, pi_y, gm_y)                        # q(y | z; t'->t)
        post = (acc * lik).clamp_min(0)
        return (post / post.sum(1, keepdim=True)).float()


# ---------------------------------------------------------------------- training corruption
def prev_items(items, trans_k=3):
    """items [B,J] (-1 = pad) -> prev [B,J,trans_k] (most recent first, -1 = none)."""
    B, J = items.shape
    out = torch.full((B, J, trans_k), -1, dtype=items.dtype, device=items.device)
    for k in range(1, trans_k + 1):
        out[:, k:, k - 1] = items[:, :-k]
    return out


def corrupt_hier(x, hk, kp, gen=None, chunk=2048, return_aux=False, t_fixed=None, t1_prob=0.0):
    """Item-level region: each real item block is in R w.p. f ~ U(0,1) (per row); a block in R is replaced
    by an exact draw from q(x_t | x0, u) at the row's level t ~ U(0,1). Returns xin, per-token level,
    token-level region mask (all 5 digits of a region block), f."""
    B, L = x.shape
    J = L // NH
    dev = x.device
    items = A.kp_items(kp, x)                                                   # [B,J]
    valid = items >= 0
    f = torch.rand(B, device=dev, generator=gen)
    t = torch.rand(B, device=dev, generator=gen)
    if t_fixed is not None:                                                     # ablation: always the t=1 (pure prior) state
        t = torch.full_like(t, t_fixed)
    if t1_prob > 0:                                                             # t-schedule: t=1 w.p. t1_prob, else U(0,1)
        t = torch.where(torch.rand(B, device=dev, generator=gen) < t1_prob, torch.ones_like(t), t)
    region = (torch.rand(B, J, device=dev, generator=gen) < f[:, None]) & valid
    prev = prev_items(items, hk.trans_k)                                        # [B,J,3]
    bi, ji = region.nonzero(as_tuple=True)
    new = items.clone()
    pis = []
    for s in range(0, len(bi), chunk):
        b_, j_ = bi[s:s + chunk], ji[s:s + chunk]
        x0 = items[b_, j_]
        pi = hk.prior(prev[b_, j_], loo_target=x0)
        new[b_, j_] = hk.sample_forward(x0, t[b_], pi, gen=gen)
        if return_aux:
            pis.append(pi)
    xin = torch.where(region.repeat_interleave(NH, 1), hk.table[new.clamp_min(0)].reshape(B, L), x)
    lev_items = hk.digit_levels(t)[:, None, :].expand(B, J, NH)                 # [B,J,5]
    level = torch.where(region[..., None], lev_items, torch.zeros_like(lev_items)).reshape(B, L)
    if return_aux:
        aux = dict(bi=bi, ji=ji, x0=items[bi, ji], xt=new[bi, ji], t=t[bi], pi=torch.cat(pis) if pis else None)
        return xin, level, region.repeat_interleave(NH, 1), f, aux
    return xin, level, region.repeat_interleave(NH, 1), f


def log_q_xt_given_x0(hk, xt, t, pi):
    """log q(x_t | x0 = i; t) for every item i. xt [M], t [M], pi [M,N] -> [M,N] (no grad needed)."""
    M = xt.shape[0]
    a = hk.depth_probs(hk.tails(t)).double()                                   # [M,6]
    ar = torch.arange(M, device=hk.dev)
    gm_y = [torch.ones(M, device=hk.dev, dtype=torch.float64)]
    for k in range(4):
        g = torch.zeros(M, hk.G[k], device=hk.dev).index_add_(1, hk.gids[k], pi)
        gm_y.append(g[ar, hk.gids[k][xt]].double())
    pi_y = pi[ar, xt].double()
    gm_y = torch.stack(gm_y + [pi_y], 1)
    q = hk._cond_given(a, hk.match_depth(xt), pi_y, gm_y)
    return q.clamp_min(1e-300).log().float()


def item_logits(module, out_blocks, hk):
    """encoder outputs at the 5 positions of each block [M,5,d] -> sum_l logit_l(sid_l(i)) [M,N] (with grad)."""
    W = module.item_sid_embedding_table_encoder.weight
    E = module.num_embeddings_per_hierarchy
    S = 0
    for l in range(NH):
        lg = out_blocks[:, l].float() @ W[l * E:l * E + K].float().t()           # [M,256]
        S = S + lg[:, hk.table[:, l]]
    return S


def hier_item_loss(module, xin, level, aux, f, hk, residual):
    """Catalogue-softmax CE on every region block (weight 1/f, normalised).
    residual: logits = alpha * log pi_u(i) + log q(x_t | i) + S_theta(i)  -- the exact Bayes posterior under
    the prior pi_u is the base, the network learns the residual. Otherwise logits = S_theta(i)."""
    out = A.encode(module, xin, level)
    pos = aux["ji"][:, None] * NH + torch.arange(NH, device=xin.device)
    ob = out[aux["bi"][:, None], pos]                                             # [M,5,d]
    logits = item_logits(module, ob, hk)
    if residual:
        with torch.no_grad():
            base_q = log_q_xt_given_x0(hk, aux["xt"], aux["t"], aux["pi"])
            logpi = aux["pi"].log()
        logits = logits + prior_alpha(module) * logpi + base_q
    ce = torch.logsumexp(logits, 1) - logits.gather(1, aux["x0"][:, None]).squeeze(1)
    w = 1.0 / f[aux["bi"]]
    return (ce * w).sum() / w.sum(), float(w.sum())


def prior_alpha(module):
    a = getattr(module, "prior_alpha", None)
    return 1.0 if a is None else a


# ---------------------------------------------------------------------- reverse decoding
@torch.no_grad()
def decode_hier(module, row, tstart, hk, kp, prev, steps, chains, gen=None):
    """row [B,L] eval rows, tstart [B], prev [B,trans_k] items before the target (most recent first).
    Ancestral sampling with the exact item-level posterior; returns item log-probs per chain [B,C,N].
    If module.hier_residual: p(x0|x_t) = softmax(alpha log pi + log q(x_t|.) + S_theta), else softmax(S_theta)."""
    B = row.shape[0]
    dev = row.device
    pi = hk.prior(prev).repeat_interleave(chains, 0)                            # [BC,N]
    r = row.repeat_interleave(chains, 0)
    tidx = tstart.repeat_interleave(chains, 0)[:, None] + torch.arange(NH, device=dev)
    x = torch.multinomial(pi, 1, generator=gen).squeeze(1)                      # x_1 ~ pi (S_1 = 0)
    levels = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    lev0 = torch.zeros(r.shape, device=dev)
    for s in range(steps):
        t, tp = levels[s], levels[s + 1]
        lev = lev0.scatter(1, tidx, hk.digit_levels(t).expand(tidx.shape).contiguous())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = A.encode(module, A._put(r, tidx, hk.table[x]), lev)
        ob = out.gather(1, tidx[..., None].expand(-1, -1, out.shape[-1]))
        logits = item_logits(module, ob, hk)
        if getattr(module, "hier_residual", False):
            logits = logits + float(prior_alpha(module)) * pi.log() + log_q_xt_given_x0(hk, x, t.expand(len(x)), pi)
        logp = torch.log_softmax(logits, -1)                                    # [BC,N]
        if s == steps - 1:
            return logp.view(B, chains, -1)
        p_items = logp.exp()
        post = hk.posterior(x, p_items, t, tp, pi)
        x = torch.multinomial(post, 1, generator=gen).squeeze(1)

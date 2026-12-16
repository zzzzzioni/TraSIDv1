"""Learned multi-trigger personalised prior (2026-11-19, phase E1). Separate module; existing code untouched.

Replaces every hand-set piece of the count prior  pi_u = pop + 0.3 * sum_{k<3} 0.8^k T[i_k] (+ LOO, + fusion lam)
by ONE learned, end-to-end distribution with the same structure:
    pi_theta(j | h) = w_0(h) softmax(b)_j + sum_{k in observed history before the slot} w_k(h) tau(j | i_k, h)
      w(h)      : attention of the slot's encoder state over the observed history items + a null slot   (learned
                  "trigger selection": replaces the fixed 0.8^k recency weights, trans_k = 3 and the pop weight)
      tau(j|i,h): softmax_j( (src_i + U q_h) . dst_j + b_j )   item-ID transition, optionally personalised by the
                  slot state q_h (U zero-initialised)          (replaces the count matrix T and its add-one smoothing)
      b         : learned item bias                              (replaces pop)
Heads (catalogue softmax CE, trained on A's recipe: every item block in R w.p. f ~ U(0,1), weight 1/f):
    sid  : S_sid(j)                       (= A's head; control)
    trig : log pi_theta(j|h)
    both : S_sid(j) + alpha * log pi_theta(j|h)   alpha learned (replaces the fusion lam grid)
The posterior over triggers p(k | j, h) = w_k tau(j|i_k) / pi_theta(j) says which history item "explains" the target.
Input: region blocks = MASK (default; no count statistics anywhere) or A's prior draw (--input prior).
usage: python tools/trig.py --head both --ptrans 1 --out logs/trig/X [--eval_only X/best.pt]"""
import argparse, json, math, os, random, sys, time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastrain as FR, arms as A, hier as H
from prior import ItemPrior, rank_metrics
from src.data.loading.components.label_function import Identity

torch.set_float32_matmul_precision("medium")
torch.set_num_threads(4)
NH, PAD, MASK = 5, -1, 256
P_PRIOR = {"pop": 1, "trans": 0.3}
SID = os.path.join(FR.ROOT, "data/beauty/sids/flan-t5-xl_rkmeans_4_256.pt")


def data_paths(data="beauty"):
    """-> (sequential.txt, SID tensor) of a dataset under <repo>/data/<data>/ (beauty / toys / sports / yelp)."""
    return (os.path.join(FR.ROOT, f"data/{data}/sequential.txt"),
            os.path.join(FR.ROOT, f"data/{data}/sids/flan-t5-xl_rkmeans_4_256.pt"))


class TrigHead(torch.nn.Module):
    def __init__(self, d, N, ptrans, emb="id", table=None, tau="learned", counts=None, sim=0):
        super().__init__()
        self.emb, self.tau = emb, tau
        self.sim = sim
        if sim:
            # 2026-11-26 SID-similarity triggers: history item i proposes the items of its own SID subtree,
            # tau_sim(j | i) = sum_{l=1..4} a_l base(j) / base(S_l(i)) 1[j in S_l(i)] + a_5 1[j = i]
            # (S_l(i) = items sharing i's first l digits, base = softmax(b), a = softmax over the 5 depths, learned).
            # sim 1: similarity triggers replace the count transitions; sim 2: both kinds, one attention over all.
            assert sim in (1, 2) and (sim == 1 or tau == "count"), "sim 2 adds similarity triggers to --tau count"
            tl = table.long()
            for l in range(1, 5):
                _, g = torch.unique(tl[:, :l], dim=0, return_inverse=True)
                self.register_buffer(f"sgid{l}", g, persistent=False)
            self.sim_logit = torch.nn.Parameter(torch.zeros(5))
            self.kp_sim = torch.nn.Linear(d, d)
        if tau == "lag":
            # lag-specific train counts C[d, i, j] = #(i at position a, j at position a+d+1), last bucket = lag >= D.
            # A trigger at lag d uses C[min(d,D)-1]; every (trigger, target) pair in a training row is in its bucket
            # -> LOO subtracts 1 for every pair. One learned concentration beta per bucket.
            self.register_buffer("C", counts.float(), persistent=False)
            self.register_buffer("Cn", counts.float().sum(2), persistent=False)
            self.log_beta = torch.nn.Parameter(torch.zeros(counts.shape[0]))
        if tau in ("count", "dir"):
            # train-split transition counts C[i, j] (observed data, not a hand-set weight).
            # tau_k = (C[i_k] + beta * base_k) / (n_{i_k} + beta): Dirichlet posterior mean with LEARNED base measure
            # (dir: tau_theta(.|i_k,h); count: softmax(b)) and LEARNED concentration beta (replaces add-one smoothing).
            self.register_buffer("C", counts.float(), persistent=False)
            self.register_buffer("Cn", counts.float().sum(1), persistent=False)
            self.log_beta = torch.nn.Parameter(torch.tensor(0.0))
        if emb in ("id", "sidid"):                                   # free item-ID embeddings
            self.src = torch.nn.Embedding(N, d); self.dst = torch.nn.Embedding(N, d)
            torch.nn.init.normal_(self.src.weight, std=0.02); torch.nn.init.normal_(self.dst.weight, std=0.02)
        if emb in ("sid", "sidid"):                                  # item embedding = sum of its 5 SID-digit embeddings
            self.dig_s = torch.nn.Embedding(NH * 256, d); self.dig_d = torch.nn.Embedding(NH * 256, d)
            torch.nn.init.normal_(self.dig_s.weight, std=0.02); torch.nn.init.normal_(self.dig_d.weight, std=0.02)
            self.register_buffer("tab", table.long() + torch.arange(NH)[None] * 256, persistent=False)
        self.bias = torch.nn.Parameter(torch.zeros(N))
        self.qp = torch.nn.Linear(d, d); self.kp = torch.nn.Linear(d, d)
        self.null = torch.nn.Parameter(torch.zeros(d))
        self.alpha = torch.nn.Parameter(torch.tensor(1.0))
        self.ptrans = ptrans
        if ptrans:
            self.up = torch.nn.Linear(d, d); torch.nn.init.zeros_(self.up.weight); torch.nn.init.zeros_(self.up.bias)

    def src_vec(self, idx):
        e = 0
        if self.emb in ("id", "sidid"):
            e = e + self.src(idx).float()
        if self.emb in ("sid", "sidid"):
            e = e + self.dig_s(self.tab[idx]).float().sum(-2)
        return e

    def dst_mat(self):
        e = 0
        if self.emb in ("id", "sidid"):
            e = e + self.dst.weight.float()
        if self.emb in ("sid", "sidid"):
            e = e + self.dig_d(self.tab).float().sum(-2)
        return e

    def log_pi(self, q, tb, V, keys, items, return_post=False, loo=None, tj=None):
        """q [M,d] slot states; tb [M] row of each slot; V [M,J] usable triggers; keys [B,J,d]; items [B,J].
        -> log pi_theta [M,N] (fp32), and optionally (log w [M,1+J], pairs) for trigger posteriors."""
        if self.sim:
            return self.log_pi_sim(q, tb, V, keys, items, return_post, loo)
        q, keys = q.float(), keys.float()
        d = q.shape[-1]
        qq = self.qp(q)
        s = torch.einsum("md,mjd->mj", qq, self.kp(keys[tb])) / math.sqrt(d)
        s = s.masked_fill(~V, float("-inf"))
        s0 = (qq * self.null).sum(-1, keepdim=True) / math.sqrt(d)
        lw = torch.log_softmax(torch.cat([s0, s], 1), 1)                               # [M,1+J]
        pm, pk = V.nonzero(as_tuple=True)
        src = items[tb[pm], pk]
        if self.tau in ("count", "lag"):
            base = torch.softmax(self.bias, 0)[None]
        else:
            e = self.src_vec(src)
            if self.ptrans:
                e = e + self.up(q[pm])
            ltau = torch.log_softmax(e @ self.dst_mat().t() + self.bias, -1)  # [P,N]
            base = ltau.exp()
        if self.tau in ("count", "dir"):
            cnt, n = self.C[src], self.Cn[src]
            if loo is not None:                     # training: remove the target's own pair (trigger directly precedes it)
                y, tj = loo
                own = (pk == tj[pm] - 1).float()
                cnt = cnt.index_put((torch.arange(len(pm), device=cnt.device), y[pm]), -own, accumulate=True)
                n = n - own
            beta = self.log_beta.exp()
            ltau = ((cnt + beta * base) / (n + beta)[:, None]).clamp_min(1e-30).log()
        if self.tau == "lag":
            D = self.C.shape[0]
            assert tj is not None, "lag counts need the slot positions tj"
            dl = (tj[pm] - pk).clamp(1, D) - 1
            cnt, n = self.C[dl, src], self.Cn[dl, src]
            if loo is not None:
                y = loo[0]
                cnt = cnt.index_put((torch.arange(len(pm), device=cnt.device), y[pm]), torch.full_like(n, -1.0), accumulate=True)
                n = n - 1
            beta = self.log_beta.exp()[dl]
            ltau = ((cnt + beta[:, None] * base) / (n + beta)[:, None]).clamp_min(1e-30).log()
        pi = lw[:, :1].exp() * torch.softmax(self.bias, 0)[None]
        pi = pi.index_add(0, pm, (lw[pm, 1 + pk, None] + ltau).exp())
        lp = pi.clamp_min(1e-30).log()
        if return_post:
            return lp, lw, (pm, pk, ltau)
        return lp


    def log_pi_sim(self, q, tb, V, keys, items, return_post=False, loo=None):
        """log pi with SID-similarity triggers (sim 1) or similarity + count-transition triggers (sim 2).
        One softmax over {null, [transition_k], similarity_k}. -> log pi [M,N]; with return_post also log w [M,1+(2)J]."""
        q, keys = q.float(), keys.float()
        d = q.shape[-1]
        M, J = V.shape
        qq = self.qp(q)
        s0 = (qq * self.null).sum(-1, keepdim=True) / math.sqrt(d)
        parts = [s0]
        if self.sim == 2:
            parts.append(torch.einsum("md,mjd->mj", qq, self.kp(keys[tb])).masked_fill(~V, float("-inf")) / math.sqrt(d))
        parts.append(torch.einsum("md,mjd->mj", qq, self.kp_sim(keys[tb])).masked_fill(~V, float("-inf")) / math.sqrt(d))
        lw = torch.log_softmax(torch.cat(parts, 1), 1)
        base = torch.softmax(self.bias.float(), 0)
        pi = lw[:, :1].exp() * base[None]
        pm, pk = V.nonzero(as_tuple=True)
        src = items[tb[pm], pk]
        off = 1
        if self.sim == 2:                           # count transitions, exactly as in log_pi (tau = count)
            cnt, n = self.C[src], self.Cn[src]
            if loo is not None:
                y, tj = loo
                own = (pk == tj[pm] - 1).float()
                cnt = cnt.index_put((torch.arange(len(pm), device=cnt.device), y[pm]), -own, accumulate=True)
                n = n - own
            beta = self.log_beta.exp()
            ltau = ((cnt + beta * base[None]) / (n + beta)[:, None]).clamp_min(1e-30).log()
            pi = pi.index_add(0, pm, (lw[pm, 1 + pk, None] + ltau).exp())
            off = 1 + J
        ws = lw[pm, off + pk].exp()                  # [P] weight of each similarity trigger
        a = torch.softmax(self.sim_logit.float(), 0)
        for l in range(1, 5):
            g = getattr(self, f"sgid{l}")
            G = int(g.max()) + 1
            gm = torch.zeros(G, device=base.device).index_add(0, g, base)          # base(S_l) per group
            W = torch.zeros(M, G, device=base.device).index_put((pm, g[src]), ws / gm[g[src]], accumulate=True)
            pi = pi + a[l - 1] * base[None] * W[:, g]
        pi = pi + a[4] * torch.zeros(M, pi.shape[1], device=base.device).index_put((pm, src), ws, accumulate=True)
        lp = pi.clamp_min(1e-30).log()
        if return_post:
            return lp, lw, None
        return lp


LAGS = 4


def lag_counts(hists, N, D):
    """C[d, i, j] = # pairs (i at a, j at a+d+1) in the train split, d = D-1 collects every lag >= D."""
    C = torch.zeros(D, N, N)
    for h in hists:
        h = torch.tensor(h)
        L = len(h)
        if L < 2:
            continue
        a, b = torch.triu_indices(L, L, 1)
        d = (b - a).clamp(max=D) - 1
        C.index_put_((d, h[a], h[b]), torch.ones(len(a)), accumulate=True)
    return C


def build(head, ptrans, dev="cuda", emb="id", tau="learned", sim=0, data="beauty", overrides=()):
    seq_path, sid_path = data_paths(data)
    m, _ = FR.build_module(sid_path, overrides)
    data = FR.load_splits(seq_path, sid_path)
    ip = ItemPrior(data.table, data.hist, data.num_items)
    if head != "sid":
        cnt = torch.tensor(ip.T.toarray(), dtype=torch.float32) if tau in ("count", "dir") else None
        if tau == "lag":
            cnt = lag_counts(data.hist, data.num_items, LAGS)
        m.trig = TrigHead(m.embedding_dim, data.num_items, ptrans, emb, data.table, tau, cnt, sim)
        if head == "mos":     # trigger-conditioned SID experts: slot state + U e_k (U zero-init -> starts as shared S_sid)
            m.trig.cond = torch.nn.Linear(m.embedding_dim, m.embedding_dim)
            torch.nn.init.zeros_(m.trig.cond.weight); torch.nn.init.zeros_(m.trig.cond.bias)
            m.trig.cnull = torch.nn.Parameter(torch.zeros(m.embedding_dim))
    kp = SimpleNamespace(index=A.SidIndex(data.table).to(dev))
    hk = SimpleNamespace(table=data.table.to(dev))
    return m.to(dev), data, ip, kp, hk


def logits_for(m, head, out, items, obs, tb, tj, hk, tdrop=0.0, y=None):
    """out [B,L,d] encoder states; slots (tb, tj); usable triggers = observed blocks strictly before the slot."""
    B, L, d = out.shape
    J = L // NH
    blk = out.view(B, J, NH, d)
    ob = blk[tb, tj]                                                                # [M,5,d]
    lg = H.item_logits(m, ob, hk) if head in ("sid", "both") else None
    if head == "sid":
        return lg
    V = obs[tb] & (torch.arange(J, device=out.device)[None] < tj[:, None])
    if tdrop > 0:                                                                   # trigger dropout (training only)
        V = V & (torch.rand(V.shape, device=V.device) >= tdrop)
    keys = blk.mean(2)
    loo = None if y is None else (y, tj)
    if head == "mos":
        return mos_logp(m, ob, tb, V, keys, items, hk, loo, tj)
    lp = m.trig.log_pi(ob.mean(1), tb, V, keys, items.clamp_min(0), loo=loo, tj=tj)
    return lp if head == "trig" else lg.float() + m.trig.alpha * lp


def mos_logp(m, ob, tb, V, keys, items, hk, loo, tj):
    """Trigger-conditioned mixture of softmaxes (normalised log-probs [M,N]):
        p(j|h) = w_0(h) softmax_j(S_sid(q + c_0) + a log softmax(b))  +  sum_k w_k(h) softmax_j(S_sid(q + U e_k) + a log tau_k)
    w, tau exactly as in TrigHead.log_pi; each trigger gets its own SID expert conditioned on that trigger's encoder state e_k.
    A mixture of softmaxes is not rank-limited like the single dot-product SID head."""
    h = m.trig
    _, lw, (pm, pk, ltau) = h.log_pi(ob.mean(1), tb, V, keys, items.clamp_min(0), return_post=True, loo=loo, tj=tj)
    a = h.alpha
    S0 = H.item_logits(m, ob + h.cnull.to(ob.dtype)[None, None], hk).float()
    c0 = lw[:, :1] + torch.log_softmax(S0 + a * torch.log_softmax(h.bias, 0)[None], -1)          # [M,N]
    ek = keys[tb[pm], pk].float()
    Sk = H.item_logits(m, ob[pm] + h.cond(ek).to(ob.dtype)[:, None], hk).float()
    ck = lw[pm, 1 + pk, None] + torch.log_softmax(Sk + a * ltau, -1)                              # [P,N]
    mx = c0.detach().clone().index_reduce_(0, pm, ck.detach(), "amax", include_self=True)
    tot = (c0 - mx).exp().index_add(0, pm, (ck - mx[pm]).exp())
    return tot.log() + mx


def suffix_cut(x, kp, p):
    """With prob p per row: pick a random item position c, drop everything after it (-> PAD) and force c into the
    region, so the target sees no future -- the test-time situation (target = last item). Returns x, forced [B,J]."""
    B, L = x.shape
    J = L // NH
    items = A.kp_items(kp, x)
    n = (items >= 0).sum(1)
    cut = (torch.rand(B, device=x.device) < p) & (n >= 2)
    c = (torch.rand(B, device=x.device) * n).long().clamp(max=(n - 1).clamp_min(0))
    jj = torch.arange(J, device=x.device)[None]
    drop = cut[:, None] & (jj > c[:, None])
    x = torch.where(drop.repeat_interleave(NH, 1), torch.full_like(x, PAD), x)
    return x, cut[:, None] & (jj == c[:, None])


def train_loss(m, head, x, kp, hk, inp, hkp=None, tdrop=0.0, suffix_p=0.0):
    B, L = x.shape
    J = L // NH
    forced = None
    if suffix_p > 0:
        assert inp == "mask"
        x, forced = suffix_cut(x, kp, suffix_p)
    items = A.kp_items(kp, x)
    valid = items >= 0
    if inp == "prior":
        xin, lev, region_t, f, aux = H.corrupt_hier(x, hkp, kp, return_aux=True, t_fixed=1.0)
        region = region_t.view(B, J, NH)[..., 0]
    else:
        f = torch.rand(B, device=x.device)
        region = (torch.rand(B, J, device=x.device) < f[:, None]) & valid
        if forced is not None:
            region = region | forced
        xin = torch.where(region.repeat_interleave(NH, 1), torch.full_like(x, MASK), x)
        lev = None
    obs = valid & ~region
    tb, tj = region.nonzero(as_tuple=True)
    y = items[tb, tj]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = A.encode(m, xin, lev)
    lg = logits_for(m, head, out, items, obs, tb, tj, hk, tdrop, y=y).float()
    ce = torch.logsumexp(lg, 1) - lg.gather(1, y[:, None]).squeeze(1)
    w = 1.0 / f[tb]
    return (ce * w).sum() / w.sum(), float(w.sum())


@torch.no_grad()
def score_rows(m, head, row, kp, hk, inp, hkp=None, gen=None):
    """eval rows (target = last block) -> log-scores [B,N], items, tslot."""
    B, L = row.shape
    ts = (row != PAD).sum(1) - NH
    tslot = ts // NH
    items = A.kp_items(kp, row)
    ar = torch.arange(B, device=row.device)
    tidx = ts[:, None] + torch.arange(NH, device=row.device)
    if inp == "prior":
        prev = torch.stack([torch.where(tslot - 1 - k >= 0, items[ar, (tslot - 1 - k).clamp_min(0)], torch.full_like(tslot, -1)) for k in range(3)], 1)
        xd = torch.multinomial(hkp.prior(prev), 1, generator=gen).squeeze(1)
        xin = A._put(row, tidx, hkp.table[xd])
        lev = torch.zeros(row.shape, device=row.device).scatter(1, tidx, torch.ones(tidx.shape, device=row.device))
    else:
        xin = A._put(row, tidx, torch.full_like(tidx, MASK)); lev = None
    obs = (items >= 0)
    obs[ar, tslot] = False
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = A.encode(m, xin, lev)
    return torch.log_softmax(logits_for(m, head, out, items, obs, ar, tslot, hk).float(), -1), items, tslot


def evaluate(m, head, data, ip, kp, hk, split, lams, inp, hkp=None, n_users=0, bs=128, seed=7):
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    seqs_all = data.val if split == "val" else data.test
    us = data.users[:n_users] if n_users else data.users
    acc = {l: None for l in lams}
    for s0 in range(0, len(us), bs):
        ub = us[s0:s0 + bs]
        mi, _ = FR.make_batch(seqs_all[s0:s0 + len(ub)], Identity(), dev)
        row = mi.transformed_sequences["sequence_data"]
        sc, items, tslot = score_rows(m, head, row, kp, hk, inp, hkp, gen)
        seqs = [u[:-1] if split == "val" else u for u in ub]
        y = torch.tensor([q[-1] for q in seqs], device=dev)
        assert torch.equal(items[torch.arange(len(ub), device=dev), tslot], y)
        logP = ip.mix(ip.components([q[:-1] for q in seqs]), P_PRIOR).log().to(dev).float() if any(l != 0 for l in lams) else 0
        for l in lams:
            mt = {k: float(v.sum()) for k, v in rank_metrics(sc + l * logP, y).items()}
            acc[l] = mt if acc[l] is None else {k: acc[l][k] + mt[k] for k in mt}
    return {l: {k: v / len(us) for k, v in acc[l].items()} for l in lams}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, choices=["sid", "trig", "both", "mos"]); ap.add_argument("--ptrans", type=int, default=0)
    ap.add_argument("--input", default="mask", choices=["mask", "prior"]); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val_every", type=int, default=2000); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--lams", default="0,0.3,1,3")
    ap.add_argument("--emb", default="id", choices=["id", "sid", "sidid"]); ap.add_argument("--emb_wd", type=float, default=-1)
    ap.add_argument("--tdrop", type=float, default=0.0); ap.add_argument("--min_ratio", type=float, default=0.0)
    ap.add_argument("--eval_only", default=""); ap.add_argument("--tau", default="learned", choices=["learned", "count", "dir", "lag"])
    ap.add_argument("--suffix_p", type=float, default=0.0); ap.add_argument("--eval_last", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--sim", type=int, default=0, choices=[0, 1, 2])   # SID-similarity triggers (TrigHead.log_pi_sim)
    ap.add_argument("--data", default="beauty", choices=["beauty", "toys", "sports", "yelp"])   # yelp: 12-14 (P5 Yelp)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(d):
        d["time"] = time.time(); logf.write(json.dumps(d) + "\n"); logf.flush(); print(json.dumps(d), flush=True)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    assert a.sim == 0 or a.head == "both", "--sim needs --head both"
    m, data, ip, kp, hk = build(a.head, a.ptrans, emb=a.emb, tau=a.tau, sim=a.sim, data=a.data)
    hkp = None
    if a.input == "prior":
        m.level_emb = A.LevelEmbedding(m.embedding_dim).cuda()
        hkp = H.HierKernel(ip, kp.index.table, [1, 1.5, 2, 3, 4], P_PRIOR, "cuda")
    lams = [float(v) for v in a.lams.split(",")]
    def report(step_, fname):
        m.eval()
        res = {sp: evaluate(m, a.head, data, ip, kp, hk, sp, lams, a.input, hkp) for sp in ("val", "test")}
        rows = [{"lam": l, **{f"{sp}_{k}": v for sp in res for k, v in res[sp][l].items()}} for l in lams]
        extra = {"alpha": float(m.trig.alpha)} if a.head in ("both", "mos") else {}
        if a.head != "sid" and a.tau != "learned":
            extra["beta"] = m.trig.log_beta.exp().tolist()
        if a.sim:
            extra["sim_depth_w"] = torch.softmax(m.trig.sim_logit.detach().float(), 0).tolist()
        json.dump({"args": vars(a), "step": step_, "rows": rows, **extra}, open(os.path.join(a.out, fname), "w"), indent=1)
        r0 = rows[0]; b = max(rows, key=lambda r: r["val_recall@10"])
        print(f"{os.path.basename(a.out)} [{fname} step {step_}]: no-fusion val R10 {r0['val_recall@10']:.4f} test R10 {r0['test_recall@10']:.4f} N10 {r0['test_ndcg@10']:.4f}"
              f" | +count fusion lam*={b['lam']} test R10 {b['test_recall@10']:.4f} N10 {b['test_ndcg@10']:.4f} {extra}", flush=True)

    if a.eval_only:
        ck = torch.load(a.eval_only, map_location="cpu", weights_only=False); m.load_state_dict(ck["state_dict"]); m.eval()
        report(ck.get("step"), "eval.json")
        return

    ewd = a.wd if a.emb_wd < 0 else a.emb_wd
    emb_p = [p for n, p in m.named_parameters() if n.startswith(("trig.src", "trig.dst", "trig.dig_", "trig.bias"))]
    ids = {id(p) for p in emb_p}
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in ids], "weight_decay": a.wd},
                             {"params": emb_p, "weight_decay": ewd}], lr=a.lr, betas=(0.9, 0.999))
    lengths = np.array([len(s) for s in data.train])
    rng = np.random.default_rng(a.seed)
    ema = [p.detach().clone() for p in m.parameters()] if a.ema > 0 else None   # EMA of weights (eval/save use it)

    def ema_swap():
        if ema is not None:
            with torch.no_grad():
                for p, e in zip(m.parameters(), ema):
                    tmp = p.detach().clone(); p.copy_(e); e.copy_(tmp)
    best, step, t0, order = -1.0, 0, time.time(), []
    m.train()
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = a.lr * FR.lr_factor(step, a.steps, a.warmup, "cosine", a.min_ratio)
        opt.zero_grad(set_to_none=True)
        loss_acc, wtot = 0.0, 0.0
        for _ in range(a.accum):
            if not order:
                order = FR.batch_order(lengths, a.bs, 2, a.accum, rng)
            b = order.pop()
            mi, _ = FR.make_batch([data.train[i] for i in b], Identity(), "cuda")
            loss, w = train_loss(m, a.head, mi.transformed_sequences["sequence_data"], kp, hk, a.input, hkp, a.tdrop, a.suffix_p)
            (loss * w).backward()
            loss_acc += float(loss) * w; wtot += w
        for p in m.parameters():
            if p.grad is not None:
                p.grad.div_(wtot)
        torch.nn.utils.clip_grad_norm_(m.parameters(), a.clip)
        opt.step(); step += 1
        if ema is not None:
            dcy = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for p, e in zip(m.parameters(), ema):
                    e.lerp_(p.detach(), 1 - dcy)
        if step % 100 == 0:
            d = {"step": step, "train_loss": round(loss_acc / wtot, 4), "lr": opt.param_groups[0]["lr"], "elapsed_h": round((time.time() - t0) / 3600, 3)}
            if a.head in ("both", "mos"):
                d["alpha"] = round(float(m.trig.alpha), 3)
            if a.head != "sid" and a.tau != "learned":
                d["beta"] = [round(v, 3) for v in m.trig.log_beta.exp().reshape(-1).tolist()]
            emit(d)
        if step % a.val_every == 0 or step == a.steps:
            ema_swap(); m.eval()
            mt = evaluate(m, a.head, data, ip, kp, hk, "val", [0.0], a.input, hkp)[0.0]
            m.train()
            emit({"step": step, "split": "val", **mt})
            if mt["recall@10"] > best:
                best = mt["recall@10"]
                torch.save({"state_dict": m.state_dict(), "step": step, "val": mt}, os.path.join(a.out, "best.pt"))
            ema_swap()
    if a.eval_last:   # fixed-budget report of the final model (no val selection); written before "done" so the queue sees it
        ema_swap()
        try:
            report(step, "eval_last.json")
        except Exception as e:   # never block "done" (the queue then evaluates best.pt as before)
            emit({"eval_last_error": repr(e)})
        m.train(); ema_swap()
    emit({"done": True, "best_val_recall@10": best})


if __name__ == "__main__":
    main()

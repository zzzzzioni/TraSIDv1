"""E2: tree diffusion whose personalised kernel is LEARNED (2026-11-20). Builds on tools/trig.py (unchanged).

Kernel prior pi for a slot = the model's own MASK-input prediction (stop-grad), p_theta(.|h) = softmax(S_sid + alpha log pi_theta)
('self') or the trigger mixture pi_theta alone ('trig'). No count statistics, no hand-set prior weights.
Training rows (A's recipe: region f ~ U(0,1), weight 1/f) are split 50/50:
  MASK rows : region blocks = MASK            -> CE on x0 (this is what defines the kernel; = trig.py)
  diff rows : region blocks = x_t ~ q_t(.|x0; pi) (tree kernel of tools/hier.py, b = 1,1.5,2,3,4; t ~ U(0,1), or t = 1
              for the --t1 control) with the level embedding -> CE on x0
Decoding: pi from one MASK pass; x_1 ~ pi; S reverse steps with the exact tree posterior (hier.posterior) under pi;
C chains, log mean_c p_c. 'mask' = the MASK pass alone (no diffusion).
usage: python tools/trig_diff.py --out logs/trig/X [--t1 1] [--kernel self|trig] [--eval_only X/best.pt]"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastrain as FR, arms as A, hier as H, trig as TG
from prior import rank_metrics
from src.data.loading.components.label_function import Identity

torch.set_float32_matmul_precision("medium")
torch.set_num_threads(4)
NH, PAD, MASK = 5, -1, 256


HEAD = "both"   # set from --head in main(); 'both' = SID + alpha log pi, 'mos' = trigger-conditioned mixture of softmaxes
# 2026-12-03 controlled ablations (defaults = unchanged behaviour; see train_loss / decode):
PRIOR_Q = "noisy"   # --prior_q: 'noisy' = the prior's cue attention (query AND keys) comes from the same pass as the SID
                    # head (diffusion rows: the encoding of x_t with its level embedding); 'mask' = noise-agnostic: the
                    # prior always comes from the row's MASK-input encoding (target region = MASK, level 0), so it never
                    # sees x_t or t. Inference (MASK pass) is identical for both.
FZ = None           # --frozen_prior: a pretrained tools/trig.py --head trig model (eval mode, no grad). The trained model
                    # is a SID head (--head sid) plus a learned scalar fz_alpha; score = S_sid + fz_alpha log pi_frozen,
                    # pi_frozen from the frozen model's own encoding of the MASK input (history only).


def fz_logpi(xm, items, obs, tb, tj, hk, y=None):
    """log pi_frozen [M,N] for slots (tb, tj) of the rows of xm (MASK input). y (training) -> leave-one-out counts."""
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            op = A.encode(FZ, xm, None)
        return TG.logits_for(FZ, "trig", op, items, obs, tb, tj, hk, y=y).float()


def prior_alpha(m):
    return m.fz_alpha if FZ is not None else m.trig.alpha


def load_frozen(run_dir, data):
    """-> (frozen tools/trig.py --head trig model from run_dir/best.pt, its ckpt step)."""
    pa = json.load(open(os.path.join(run_dir, "args.json")))
    assert pa["head"] == "trig" and pa["tau"] == "count" and pa["data"] == data and pa["input"] == "mask" \
        and pa["emb"] == "id" and pa.get("sim", 0) == 0, pa
    mp, _, _, _, _ = TG.build("trig", pa["ptrans"], emb=pa["emb"], tau=pa["tau"], data=data)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    mp.load_state_dict(ck["state_dict"]); mp.eval()
    for p in mp.parameters():
        p.requires_grad_(False)
    return mp, ck.get("step")


def mask_corrupt(tok, lvl):
    """tok [M,5] SID codes, lvl [M,5] per-digit rate -> each digit independently replaced by the MASK token w.p. lvl
    (2026-12-03, --corrupt mask: absorbing per-digit masking at the tree schedule's per-digit rates 1 - S_l(t))."""
    flip = torch.rand(tok.shape, device=tok.device) < lvl
    return torch.where(flip, torch.full_like(tok, MASK), tok)


def kernel_pi(m, kernel, out, items, obs, tb, tj, hk, y=None):
    with torch.no_grad():
        if kernel == "unif":      # control: same tree noising, but toward a uniform item distribution (no history, no model)
            N = hk.table.shape[0]
            return torch.full((len(tb), N), 1.0 / N, device=out.device)
        if kernel == "trig":
            B, L, d = out.shape
            J = L // NH
            blk = out.view(B, J, NH, d)
            V = obs[tb] & (torch.arange(J, device=out.device)[None] < tj[:, None])
            lp = m.trig.log_pi(blk[tb, tj].mean(1), tb, V, blk.mean(2), items.clamp_min(0), loo=None if y is None else (y, tj), tj=tj)
        else:
            lp = TG.logits_for(m, HEAD, out, items, obs, tb, tj, hk, y=y).float()
        pi = torch.softmax(lp, -1).clamp_min(1e-12)
        if kernel == "hardneg" and y is not None:   # training only: self kernel without the target itself -> x_t is a
            pi = pi.scatter(1, y[:, None], 1e-12)     # wrong item the model finds plausible (same prefix); kept if alone
        return pi


def token_corrupt(tok, lvl):
    """tok [M,5] SID codes, lvl [M,5] per-digit replacement prob -> each digit independently replaced by a uniform code
    (0..255) w.p. lvl (2026-12-01, --corrupt token)."""
    flip = torch.rand(tok.shape, device=tok.device) < lvl
    return torch.where(flip, torch.randint_like(tok, 256), tok)


def prefix_codes(table):
    """[N,5] SID table -> [N,5] int64: column l-1 = code of the first l digits (prefix of length l)."""
    t = table.long()
    mult = torch.tensor([256 ** i for i in range(NH)], device=t.device, dtype=torch.long)
    return torch.cumsum(t * mult, 1)


def prefix_mask(pc, y, lt):
    """bool [M,N]: item shares the first lt[m] digits with y[m] (all True where lt = 0)."""
    cons = torch.ones(len(y), pc.shape[0], dtype=torch.bool, device=y.device)
    for l in lt.unique().tolist():
        if l == 0:
            continue
        r = (lt == l).nonzero().squeeze(1)
        cons[r] = pc[None, :, l - 1] == pc[y[r], l - 1][:, None]
    return cons


def encode_sc(m, x_raw, level, add=None):
    """A.encode (identical computation) plus an optional additive input embedding add [B,L,d] (self-conditioning)."""
    xt, _ = m.transform_input_and_labels(x_raw, None, None)
    pad = xt == m.num_embeddings_per_hierarchy * m.num_hierarchies
    emb = m.item_sid_embedding_table_encoder(xt)
    if level is not None:
        emb = emb + m.level_emb(level) * (~pad).unsqueeze(-1)
    if add is not None:
        emb = emb + add.to(emb.dtype)
    out = m.model(emb, src_key_padding_mask=pad)
    return out / math.sqrt(m.embedding_dim)


def soft_emb(m, p, hk):
    """p [M,N] item probabilities -> [M,5,d] expected input-token embedding of each SID digit under p."""
    W = m.item_sid_embedding_table_encoder.weight
    E = m.num_embeddings_per_hierarchy
    out = []
    for l in range(NH):
        P = torch.zeros(p.shape[0], 256, device=p.device, dtype=torch.float32).index_add_(1, hk.table[:, l].long(), p.float())
        out.append(P @ W[l * E:l * E + 256].float())
    return torch.stack(out, 1)


def sc_add(m, p, hk, B, J, sb, sj):
    """Self-conditioning input for slots (sb, sj) given the model's own estimate p [M,N] -> add [B, J*NH, d]."""
    v = m.sc_proj(soft_emb(m, p, hk))                                                   # [M,5,d]; sc_proj zero-init
    add = torch.zeros(B, J, NH, v.shape[-1], device=v.device, dtype=v.dtype).index_put((sb, sj), v)
    return add.view(B, J * NH, -1)


def train_loss(m, x, kp, hk, hkt, kernel, t1, tdrop, p_diff=0.5, reveal_levels=(), selfcond=False, ctx_noise=False,
               corrupt="tree"):
    """reveal_levels (2026-11-27, default off = unchanged): on MASK rows that are not diffusion rows, each region block
    reveals its true first l digits, l ~ U({0} + reveal_levels); a revealed block is trained with the item CE restricted to
    the items sharing that prefix, i.e. the conditional p(item | prefix, h) used by tools/fact_ens.py.
    selfcond (2026-11-27, default off): on half of the MASK rows (not diffusion rows) a first no-grad pass gives the
    model's own estimate p(x0|h) of every region slot; its expected digit embeddings (through sc_proj, zero-init) are added
    to those slots' MASK inputs for the trained pass. Inference always self-conditions (decode / guidance_eval).
    ctx_noise (2026-11-27, default off): in diffusion rows the observed history blocks are also corrupted by the same tree
    kernel at the row's level t (uniform target), i.e. the whole sequence is noised at level t; loss unchanged.
    corrupt (2026-12-01, default 'tree' = unchanged): 'token' is the unstructured control of the structured-vs-random
    experiment. Each SID digit of a diffusion-row target block is replaced, independently, by a uniform random code with
    the tree schedule's per-digit rate 1 - S_l(t) (so the level embedding input is identical); no prefix structure, and
    x_t need not be a catalogue item. No kernel pi is used. (Flat item-level noise needs no code: --sched_b 1,1,1,1,1.)"""
    assert corrupt in ("tree", "token", "mask")
    # sep (2026-12-03): the prior term comes from a MASK-input encoding (--prior_q mask: the model's own MASK pass of the
    # row; --frozen_prior: the frozen model's encoding of the same MASK input), the SID head from the pass itself.
    sep = PRIOR_Q == "mask" or FZ is not None
    if sep:
        assert HEAD == ("sid" if FZ is not None else "both") and not reveal_levels and not selfcond and not ctx_noise and tdrop == 0
    B, L = x.shape
    J = L // NH
    dev = x.device
    items = A.kp_items(kp, x)
    valid = items >= 0
    f = torch.rand(B, device=dev)
    region = (torch.rand(B, J, device=dev) < f[:, None]) & valid
    obs = valid & ~region
    reg5 = region.repeat_interleave(NH, 1)
    xm = torch.where(reg5, torch.full_like(x, MASK), x)
    tb, tj = region.nonzero(as_tuple=True)
    y = items[tb, tj]
    diff_row = torch.rand(B, device=dev) < p_diff
    lv = None
    if reveal_levels:   # extra RNG only when on, so the default path consumes exactly the same random numbers as before
        choices = torch.tensor([0, *reveal_levels], device=dev)
        lv = choices[torch.randint(len(choices), (B, J), device=dev)] * (region & ~diff_row[:, None])   # revealed length
        keep = (torch.arange(NH, device=dev)[None, None] < lv[:, :, None]).reshape(B, L)
        xm = torch.where(keep, x, xm)
    add = None
    if selfcond:
        sc = ((torch.rand(B, device=dev) < 0.5) & ~diff_row)[tb]
        if bool(sc.any()):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o1 = A.encode(m, xm, torch.zeros(x.shape, device=dev))
                p1 = torch.softmax(TG.logits_for(m, HEAD, o1, items, obs, tb[sc], tj[sc], hk, 0.0, y=y[sc]).float(), -1)
            add = sc_add(m, p1, hk, B, J, tb[sc], tj[sc])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_m = A.encode(m, xm, torch.zeros(x.shape, device=dev)) if add is None else encode_sc(m, xm, torch.zeros(x.shape, device=dev), add)
    if not sep:
        lg_m = TG.logits_for(m, HEAD, out_m, items, obs, tb, tj, hk, tdrop, y=y).float()
    else:   # same arithmetic as TG.logits_for 'both' (S.float() + alpha * lpi), prior kept for the diffusion rows
        lp_all = fz_logpi(xm, items, obs, tb, tj, hk, y=y) if FZ is not None else \
            TG.logits_for(m, "trig", out_m, items, obs, tb, tj, hk, y=y).float()
        lg_m = TG.logits_for(m, "sid", out_m, items, obs, tb, tj, hk, y=y).float() + prior_alpha(m) * lp_all
    if lv is not None:
        lt = lv[tb, tj]
        if bool((lt > 0).any()):
            lg_m = lg_m.masked_fill(~prefix_mask(hk.pc, y, lt), float("-inf"))
    ce_m = torch.logsumexp(lg_m, 1) - lg_m.gather(1, y[:, None]).squeeze(1)
    # diffusion rows
    sel = diff_row[tb]
    ce = ce_m.clone()
    if sel.any():
        db, dj, dy = tb[sel], tj[sel], y[sel]
        if corrupt == "tree":
            if FZ is not None:   # self kernel of the frozen-prior model = softmax of its MASK-pass score (LOO, no grad)
                assert kernel == "self"
                pi = torch.softmax(lg_m[sel].detach(), -1).clamp_min(1e-12)
            else:
                pi = kernel_pi(m, kernel, out_m.detach(), items, obs, db, dj, hk, y=dy)   # LOO counts, as at test time
        t = torch.ones(B, device=dev) if t1 else torch.rand(B, device=dev)
        if corrupt == "tree":
            xt_tok = hk.table[hkt.sample_forward(dy, t[db], pi)]
        elif corrupt == "token":   # independent uniform digit replacement at the tree's per-digit rates (see docstring)
            xt_tok = token_corrupt(hk.table[dy], hkt.digit_levels(t[db]))
        else:   # 'mask': independent per-digit MASK at the same per-digit rates (absorbing, no prefix structure)
            xt_tok = mask_corrupt(hk.table[dy], hkt.digit_levels(t[db]))
        rows = diff_row.nonzero().squeeze(1)                                       # encode only the diffusion rows
        newid = torch.full((B,), -1, dtype=torch.long, device=dev); newid[rows] = torch.arange(len(rows), device=dev)
        Bd = len(rows)
        xin = x[rows].clone().view(Bd, J, NH)
        xin[newid[db], dj] = xt_tok
        lev = torch.zeros(Bd, J, NH, device=dev)
        lev[newid[db], dj] = hkt.digit_levels(t[db])
        if ctx_noise:   # noise the observed history of diffusion rows at the same level t (uniform-target tree kernel)
            cb, cj = (obs & diff_row[:, None]).nonzero(as_tuple=True)
            if len(cb):
                N = hk.table.shape[0]
                xc = hkt.sample_forward(items[cb, cj], t[cb], torch.full((len(cb), N), 1.0 / N, device=dev))
                xin[newid[cb], cj] = hk.table[xc]
                lev[newid[cb], cj] = hkt.digit_levels(t[cb])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out_d = A.encode(m, xin.view(Bd, L), lev.view(Bd, L))
        if not sep:
            lg_d = TG.logits_for(m, HEAD, out_d, items[rows], obs[rows], newid[db], dj, hk, tdrop, y=dy).float()
        else:   # SID head on x_t; prior = the MASK-input prior of the same slots (never sees x_t or t)
            lg_d = TG.logits_for(m, "sid", out_d, items[rows], obs[rows], newid[db], dj, hk, y=dy).float() + prior_alpha(m) * lp_all[sel]
        ce_d = torch.logsumexp(lg_d, 1) - lg_d.gather(1, dy[:, None]).squeeze(1)
        ce = torch.where(sel, torch.zeros_like(ce), ce)
        ce = ce.index_put((sel.nonzero().squeeze(1),), ce_d)
    w = 1.0 / f[tb]
    return (ce * w).sum() / w.sum(), float(w.sum())


@torch.no_grad()
def decode(m, row, kp, hk, hkt, kernel, steps, chains, gen):
    """-> dict of item log-scores [B,N]: 'mask' and f'{steps}x{chains}'."""
    B, L = row.shape
    dev = row.device
    J = L // NH
    ts = (row != PAD).sum(1) - NH
    tslot = ts // NH
    items = A.kp_items(kp, row)
    ar = torch.arange(B, device=dev)
    tidx = ts[:, None] + torch.arange(NH, device=dev)
    obs = items >= 0
    obs[ar, tslot] = False
    xm = A._put(row, tidx, torch.full_like(tidx, MASK))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = A.encode(m, xm, torch.zeros(row.shape, device=dev))
    sep = PRIOR_Q == "mask" or FZ is not None      # 2026-12-03: prior from the MASK-input encoding (see train_loss)
    if sep:
        assert not hasattr(m, "sc_proj")
        lp_pri = fz_logpi(xm, items, obs, ar, tslot, hk) if FZ is not None else \
            TG.logits_for(m, "trig", out, items, obs, ar, tslot, hk).float()
        sc_mask = TG.logits_for(m, "sid", out, items, obs, ar, tslot, hk).float() + prior_alpha(m) * lp_pri
        lp_mask = torch.log_softmax(sc_mask, -1)
    else:
        lp_mask = torch.log_softmax(TG.logits_for(m, HEAD, out, items, obs, ar, tslot, hk).float(), -1)
    if hasattr(m, "sc_proj"):   # self-conditioned model: second pass with its own estimate on the target slot
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = encode_sc(m, xm, torch.zeros(row.shape, device=dev), sc_add(m, lp_mask.exp(), hk, B, J, ar, tslot))
        lp_mask = torch.log_softmax(TG.logits_for(m, HEAD, out, items, obs, ar, tslot, hk).float(), -1)
    res = {"mask": lp_mask}
    if FZ is not None:
        assert kernel == "self"
        pi = torch.softmax(sc_mask, -1).clamp_min(1e-12)
    else:
        pi = kernel_pi(m, kernel, out, items, obs, ar, tslot, hk)
    if sep:
        lp_priC = lp_pri.repeat_interleave(chains, 0)
    piC = pi.repeat_interleave(chains, 0)
    rC = row.repeat_interleave(chains, 0)
    tidxC = tidx.repeat_interleave(chains, 0)
    itemsC, obsC = items.repeat_interleave(chains, 0), obs.repeat_interleave(chains, 0)
    arC, tslotC = torch.arange(B * chains, device=dev), tslot.repeat_interleave(chains, 0)
    x = torch.multinomial(piC, 1, generator=gen).squeeze(1)
    levels = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for s in range(steps):
        t, tp = levels[s], levels[s + 1]
        lev = torch.zeros(rC.shape, device=dev).scatter(1, tidxC, hkt.digit_levels(t).expand(tidxC.shape).contiguous())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = A.encode(m, A._put(rC, tidxC, hk.table[x]), lev)
        if sep:
            logp = torch.log_softmax(TG.logits_for(m, "sid", o, itemsC, obsC, arC, tslotC, hk).float() + prior_alpha(m) * lp_priC, -1)
        else:
            logp = torch.log_softmax(TG.logits_for(m, HEAD, o, itemsC, obsC, arC, tslotC, hk).float(), -1)
        if s == steps - 1:
            res[f"{steps}x{chains}"] = torch.logsumexp(logp.view(B, chains, -1), 1) - math.log(chains)
            break
        post = hkt.posterior(x, logp.exp(), t, tp, piC)
        x = torch.multinomial(post, 1, generator=gen).squeeze(1)
    return res, items, tslot


def evaluate(m, data, ip, kp, hk, hkt, kernel, split, grid, lams, n_users=0, bs=64, seed=7):
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    seqs_all = data.val if split == "val" else data.test
    us = data.users[:n_users] if n_users else data.users
    acc = {}
    for s0 in range(0, len(us), bs):
        ub = us[s0:s0 + bs]
        mi, _ = FR.make_batch(seqs_all[s0:s0 + len(ub)], Identity(), dev)
        row = mi.transformed_sequences["sequence_data"]
        seqs = [u[:-1] if split == "val" else u for u in ub]
        y = torch.tensor([q[-1] for q in seqs], device=dev)
        logP = ip.mix(ip.components([q[:-1] for q in seqs]), TG.P_PRIOR).log().to(dev).float() if any(l != 0 for l in lams) else 0
        for (S, C) in grid:
            res, items, tslot = decode(m, row, kp, hk, hkt, kernel, S, C, gen)
            assert torch.equal(items[torch.arange(len(ub), device=dev), tslot], y)
            for name, sc in res.items():
                if name == "mask" and (S, C) != grid[0]:
                    continue
                for l in lams:
                    mt = {k: float(v.sum()) for k, v in rank_metrics(sc + l * logP, y).items()}
                    key = (name, l)
                    acc[key] = mt if key not in acc else {k: acc[key][k] + mt[k] for k in mt}
    return {k: {kk: v / len(us) for kk, v in d.items()} for k, d in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--kernel", default="self", choices=["self", "trig", "unif", "hardneg"])
    ap.add_argument("--t1", type=int, default=0); ap.add_argument("--ptrans", type=int, default=1)
    ap.add_argument("--emb", default="id"); ap.add_argument("--tdrop", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--accum", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--val_every", type=int, default=2000); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--lams", default="0,0.3,1,3")
    ap.add_argument("--grid", default="1x1,5x4"); ap.add_argument("--eval_only", default="")
    ap.add_argument("--tau", default="learned", choices=["learned", "count", "dir"])
    ap.add_argument("--head", default="both", choices=["both", "mos", "sid"]); ap.add_argument("--p_diff", type=float, default=0.5)
    # 'sid' (2026-12-01, prior x diffusion ablation): SID head only, no trigger prior (no m.trig; kernel 'self' = softmax(S_sid))
    ap.add_argument("--corrupt", default="tree", choices=["tree", "token", "mask"])   # see train_loss docstring (2026-12-01); mask: 12-03
    ap.add_argument("--prior_q", default="noisy", choices=["noisy", "mask"])   # 2026-12-03, see PRIOR_Q at the top
    ap.add_argument("--frozen_prior", default="")   # 2026-12-03: run dir of a tools/trig.py --head trig model (see FZ)
    ap.add_argument("--select", default="1x1", choices=["1x1", "mask"])   # which val metric picks best.pt
    ap.add_argument("--eval_last", type=int, default=0); ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--data", default="beauty", choices=["beauty", "toys", "sports", "yelp"])   # yelp: 12-14 (P5 Yelp)
    ap.add_argument("--reveal_levels", default="")   # e.g. "1,2": prefix-revealed MASK training (see train_loss); "" = off
    ap.add_argument("--selfcond", type=int, default=0)   # 1: self-conditioning (see train_loss); 0 = off
    ap.add_argument("--ctx_noise", type=int, default=0)  # 1: noise the history of diffusion rows too; 0 = off
    ap.add_argument("--dropout", type=float, default=-1.0)  # encoder dropout override (config: 0.25); -1 = config value
    ap.add_argument("--sched_b", default="1,1.5,2,3,4")   # tree schedule tails S_l(t) = (1-t)^b_l, l = 1..5 (non-decreasing)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(d):
        d["time"] = time.time(); logf.write(json.dumps(d) + "\n"); logf.flush(); print(json.dumps(d), flush=True)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    global HEAD, PRIOR_Q, FZ
    HEAD = a.head
    PRIOR_Q = a.prior_q
    if a.prior_q == "mask":
        assert a.head == "both" and not a.frozen_prior and not (a.selfcond or a.reveal_levels or a.ctx_noise or a.tdrop)
    ov = (f"model.model.encoder_layer.dropout={a.dropout}",) if a.dropout >= 0 else ()
    m, data, ip, kp, hk = TG.build(a.head, a.ptrans, emb=a.emb, tau=a.tau, data=a.data, overrides=ov)
    m.level_emb = A.LevelEmbedding(m.embedding_dim).cuda()
    if a.frozen_prior:
        assert a.head == "sid" and a.kernel == "self" and a.prior_q == "noisy" and not (a.selfcond or a.reveal_levels or a.ctx_noise or a.tdrop)
        rng_cpu, rng_cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()   # building FZ must not shift the RNG stream
        FZ, fz_step = load_frozen(a.frozen_prior, a.data)
        torch.set_rng_state(rng_cpu); torch.cuda.set_rng_state_all(rng_cuda)
        m.fz_alpha = torch.nn.Parameter(torch.tensor(1.0, device="cuda"))   # = TrigHead.alpha init
        emit({"frozen_prior": a.frozen_prior, "frozen_step": fz_step})
    hk.pc = prefix_codes(hk.table)
    if a.selfcond:
        m.sc_proj = torch.nn.Linear(m.embedding_dim, m.embedding_dim).cuda()
        torch.nn.init.zeros_(m.sc_proj.weight); torch.nn.init.zeros_(m.sc_proj.bias)
    reveal_levels = tuple(int(v) for v in a.reveal_levels.split(",")) if a.reveal_levels else ()
    hkt = H.HierKernel(ip, kp.index.table, [float(v) for v in a.sched_b.split(",")], TG.P_PRIOR, "cuda")   # used only for tails/posterior (pi passed explicitly)
    lams = [float(v) for v in a.lams.split(",")]
    grid = [tuple(int(v) for v in g.split("x")) for g in a.grid.split(",")]
    def report(step_, fname):
        m.eval()
        res = {sp: evaluate(m, data, ip, kp, hk, hkt, a.kernel, sp, grid, lams) for sp in ("val", "test")}
        names = sorted({k[0] for k in res["val"]})
        rows = [{"dec": n, "lam": l, **{f"{sp}_{k}": v for sp in res for k, v in res[sp][(n, l)].items()}} for n in names for l in lams]
        json.dump({"args": vars(a), "step": step_, "rows": rows, "alpha": float(prior_alpha(m)) if (hasattr(m, "trig") or FZ is not None) else None},
                  open(os.path.join(a.out, fname), "w"), indent=1)
        for n in names:
            rs = [r for r in rows if r["dec"] == n]; r0 = [r for r in rs if r["lam"] == 0][0]; b = max(rs, key=lambda r: r["val_recall@10"])
            print(f"{os.path.basename(a.out)} {n:5s} [{fname} step {step_}]: no-fusion val R10 {r0['val_recall@10']:.4f} test R10 {r0['test_recall@10']:.4f} N10 {r0['test_ndcg@10']:.4f}"
                  f" | +count lam*={b['lam']} test R10 {b['test_recall@10']:.4f} N10 {b['test_ndcg@10']:.4f}", flush=True)

    if a.eval_only:
        ck = torch.load(a.eval_only, map_location="cpu", weights_only=False); m.load_state_dict(ck["state_dict"]); m.eval()
        report(ck.get("step"), "eval.json")
        return
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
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
            g["lr"] = a.lr * FR.lr_factor(step, a.steps, a.warmup, "cosine", 0.0)
        opt.zero_grad(set_to_none=True)
        loss_acc, wtot = 0.0, 0.0
        for _ in range(a.accum):
            if not order:
                order = FR.batch_order(lengths, a.bs, 2, a.accum, rng)
            b = order.pop()
            mi, _ = FR.make_batch([data.train[i] for i in b], Identity(), "cuda")
            loss, w = train_loss(m, mi.transformed_sequences["sequence_data"], kp, hk, hkt, a.kernel, a.t1, a.tdrop, a.p_diff,
                                 reveal_levels, bool(a.selfcond), bool(a.ctx_noise), a.corrupt)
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
            emit({"step": step, "train_loss": round(loss_acc / wtot, 4), "lr": opt.param_groups[0]["lr"],
                  "alpha": round(float(prior_alpha(m)), 3) if (hasattr(m, "trig") or FZ is not None) else None,
                  "elapsed_h": round((time.time() - t0) / 3600, 3)})
        if step % a.val_every == 0 or step == a.steps:
            ema_swap(); m.eval()
            r = evaluate(m, data, ip, kp, hk, hkt, a.kernel, "val", [(1, 1)], [0.0])
            m.train()
            emit({"step": step, "split": "val", **{f"{n}_{k}": v for (n, _), d in r.items() for k, v in d.items()},
                  "recall@10": r[(a.select, 0.0)]["recall@10"]})
            if r[(a.select, 0.0)]["recall@10"] > best:
                best = r[(a.select, 0.0)]["recall@10"]
                torch.save({"state_dict": m.state_dict(), "step": step}, os.path.join(a.out, "best.pt"))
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

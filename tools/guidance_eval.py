"""Inference-time condition / guidance (2026-11-26). Eval only, on a tools/trig.py or tools/trig_diff.py checkpoint.

Components from MASK passes of the same model (target block = MASK):
  S_c, lpi_c : SID-head logits and log trigger prior with the user's history (trained score: S_c + a * lpi_c)
  S_u, lpi_u : the same with EVERY history block masked as well ("unconditional"). MaskGR's region masking
               (f ~ U(0,1)) trains this case: a whole row is masked w.p. 1/(L+1). With no usable trigger the prior
               is the null component, lpi_u = log softmax(b).
  S_l, lpi_l : the same with only the LAST history block masked ("no-last"; recency contrast, lag 1 carries ~65% of
               the trigger posterior on Beauty)
Families (each term log_softmax-normalised; g = 1, w = 0 reproduces the trained model exactly):
  prior_g    : S_c + g a lpi_c                                     prior-guidance scale (g = 0: SID head alone)
  cfg_w      : (1+w) log p_c - w log p_u,  p = softmax(S + a lpi)  classifier-free guidance on the history
  trigcfg_w  : S_c + a [(1+w) lpi_c - w lpi_u]                     CFG on the trigger prior only (uncond = pop)
  cfg_w_prior_g : (1+w) log softmax(S_c + g a lpi_c) - w log p_u   grid of both
  lastcfg_w  : (1+w) log p_c - w log p_l                           recency guidance on the whole score
  lasttrig_w : S_c + a [(1+w) lpi_c - w lpi_l]                     recency guidance on the trigger prior only
Every score is also combined with the hand count prior (+ lam log P_count, lam in --lams) as in trig.py.
Selection: per family, the val-best (R@10) setting; its test numbers are reported (no test-side selection).
usage: python tools/guidance_eval.py --ckpt logs/trig/X/best.pt --out logs/trig/X/guidance.json
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastrain as FR, arms as A, hier as H, trig as TG, trig_diff as TD
from prior import rank_metrics
from src.data.loading.components.label_function import Identity

torch.set_float32_matmul_precision("medium")
torch.set_num_threads(4)
NH, PAD, MASK = TG.NH, TG.PAD, TG.MASK
PRIOR_G = (0.0, 0.5, 1.5, 2.0, 3.0)
CFG_W = (-0.5, -0.25, 0.25, 0.5, 1.0)
TRIG_W = (-0.5, 0.25, 0.5, 0.75, 1.0, 2.0)
LAST_W = (-0.25, 0.25, 0.5, 1.0)
GRID_W, GRID_G = (-0.25, 0.25, 0.5), (0.5, 1.5, 2.0)


@torch.no_grad()
def components(m, row, kp, hk, uncond, nolast=False, drop=None):
    """-> S [B,N], lpi [B,N] (float), items, tslot for eval rows (target = last block).
    uncond: every history block masked; nolast: only the history block right before the target masked.
    drop [B,J] bool (or None): these history blocks are MASKed and removed from the usable triggers (drop TTA, 11-27)."""
    B, L = row.shape
    dev = row.device
    J = L // NH
    ts = (row != PAD).sum(1) - NH
    tslot = ts // NH
    items = A.kp_items(kp, row)
    ar = torch.arange(B, device=dev)
    tidx = ts[:, None] + torch.arange(NH, device=dev)
    xin = A._put(row, tidx, torch.full_like(tidx, MASK))
    obs = items >= 0
    obs[ar, tslot] = False
    if uncond:
        xin = torch.where(row != PAD, torch.full_like(row, MASK), row)
        obs = torch.zeros_like(obs)
    elif nolast:
        assert bool((tslot >= 1).all())
        lidx = (ts - NH)[:, None] + torch.arange(NH, device=dev)
        xin = A._put(xin, lidx, torch.full_like(lidx, MASK))
        obs[ar, tslot - 1] = False
    if drop is not None:
        assert not uncond and not nolast
        d = drop & obs & (torch.arange(J, device=dev)[None] < tslot[:, None])
        xin = torch.where(d.repeat_interleave(NH, 1), torch.full_like(xin, MASK), xin)
        obs = obs & ~d
    lev = torch.zeros(row.shape, device=dev) if hasattr(m, "level_emb") else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = A.encode(m, xin, lev)
    V = obs & (torch.arange(J, device=dev)[None] < tslot[:, None])

    def heads(out):
        blk = out.view(B, J, NH, -1)
        ob = blk[ar, tslot]
        S = H.item_logits(m, ob, hk).float()
        lpi = m.trig.log_pi(ob.mean(1), ar, V, blk.mean(2), items.clamp_min(0), tj=tslot).float()
        return S, lpi
    S, lpi = heads(out)
    if hasattr(m, "sc_proj"):   # self-conditioned trig_diff model (2026-11-27): second pass with its own estimate
        p = torch.softmax(S + float(m.trig.alpha) * lpi, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = TD.encode_sc(m, xin, lev, TD.sc_add(m, p, hk, B, J, ar, tslot))
        S, lpi = heads(out)
    return S, lpi, items, tslot


def family_scores(Sc, lc, Su, lu, a, Sl=None, ll=None):
    ls = lambda x: torch.log_softmax(x, -1)
    pc, pu = ls(Sc + a * lc), ls(Su + a * lu)
    out = {"model": pc}
    for g in PRIOR_G:
        out[f"prior_g{g:g}"] = ls(Sc + g * a * lc)
    for w in CFG_W:
        out[f"cfg_w{w:g}"] = (1 + w) * pc - w * pu
    for w in TRIG_W:
        out[f"trigcfg_w{w:g}"] = ls(Sc + a * ((1 + w) * lc - w * lu))
    for w in GRID_W:
        for g in GRID_G:
            out[f"cfg_w{w:g}_prior_g{g:g}"] = (1 + w) * ls(Sc + g * a * lc) - w * pu
    if Sl is not None:
        pl = ls(Sl + a * ll)
        for w in LAST_W:
            out[f"lastcfg_w{w:g}"] = (1 + w) * pc - w * pl
            out[f"lasttrig_w{w:g}"] = ls(Sc + a * ((1 + w) * lc - w * ll))
    return out


def evaluate(m, data, ip, kp, hk, split, lams, bs=128, n_users=0, dump=(), per_user=None):
    dev = "cuda"
    seqs_all = data.val if split == "val" else data.test
    us = data.users[:n_users] if n_users else data.users
    a = float(m.trig.alpha)
    acc = {}
    for s0 in range(0, len(us), bs):
        ub = us[s0:s0 + bs]
        mi, _ = FR.make_batch(seqs_all[s0:s0 + len(ub)], Identity(), dev)
        row = mi.transformed_sequences["sequence_data"]
        Sc, lc, items, tslot = components(m, row, kp, hk, False)
        Su, lu, _, _ = components(m, row, kp, hk, True)
        Sl, ll, _, _ = components(m, row, kp, hk, False, nolast=True)
        seqs = [u[:-1] if split == "val" else u for u in ub]
        y = torch.tensor([q[-1] for q in seqs], device=dev)
        assert torch.equal(items[torch.arange(len(ub), device=dev), tslot], y)
        logP = ip.mix(ip.components([q[:-1] for q in seqs]), TG.P_PRIOR).log().to(dev).float() if any(l != 0 for l in lams) else 0
        for name, sc in family_scores(Sc, lc, Su, lu, a, Sl, ll).items():
            for l in lams:
                rm = rank_metrics(sc + l * logP, y)
                if name in dump and l == 0 and per_user is not None:          # per-user metrics for paired tests
                    for k, v in rm.items():
                        per_user.setdefault(f"{split}/{name}/{k}", []).append(v.cpu())
                mt = {k: float(v.sum()) for k, v in rm.items()}
                key = (name, l)
                acc[key] = mt if key not in acc else {k: acc[key][k] + mt[k] for k in mt}
    return {k: {kk: v / len(us) for kk, v in d.items()} for k, d in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lams", default="0,0.3"); ap.add_argument("--n_users", type=int, default=0)
    ap.add_argument("--dump", default="", help="comma-separated decoders whose per-user lam-0 metrics are saved to "
                    "<out without .json>_peruser.pt (paired significance tests)")
    a = ap.parse_args()
    targs = json.load(open(os.path.join(os.path.dirname(a.ckpt), "args.json")))
    assert targs["head"] == "both", "guidance families need the SID head + trigger prior ('both')"
    m, data, ip, kp, hk = TG.build("both", targs["ptrans"], emb=targs["emb"], tau=targs["tau"],
                                   sim=targs.get("sim", 0), data=targs.get("data", "beauty"))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if any(k.startswith("level_emb.") for k in ck["state_dict"]):       # trig_diff checkpoint
        m.level_emb = A.LevelEmbedding(m.embedding_dim).cuda()
    if any(k.startswith("sc_proj.") for k in ck["state_dict"]):         # self-conditioned trig_diff checkpoint
        m.sc_proj = torch.nn.Linear(m.embedding_dim, m.embedding_dim).cuda()
    m.load_state_dict(ck["state_dict"]); m.eval()
    lams = [float(v) for v in a.lams.split(",")]
    t0 = time.time()
    dump = [v for v in a.dump.split(",") if v]
    per_user = {}
    res = {sp: evaluate(m, data, ip, kp, hk, sp, lams, n_users=a.n_users, dump=dump, per_user=per_user) for sp in ("val", "test")}
    if dump:
        torch.save({k: torch.cat(v) for k, v in per_user.items()}, a.out.replace(".json", "") + "_peruser.pt")
    rows = [{"dec": n, "lam": l, **{f"{sp}_{k}": v for sp in res for k, v in res[sp][(n, l)].items()}} for (n, l) in res["val"]]
    fams = {"model": lambda n: n == "model", "prior": lambda n: n.startswith("prior_"), "cfg": lambda n: n.startswith("cfg_") and "prior" not in n,
            "trigcfg": lambda n: n.startswith("trigcfg_"), "cfg_x_prior": lambda n: n.startswith("cfg_") and "prior" in n,
            "lastcfg": lambda n: n.startswith("lastcfg_"), "lasttrig": lambda n: n.startswith("lasttrig_")}
    summary = {}
    for lam in lams:
        for f, sel in fams.items():
            cand = [r for r in rows if sel(r["dec"]) and r["lam"] == lam]
            if f != "model":
                cand += [r for r in rows if r["dec"] == "model" and r["lam"] == lam]     # g = 1 / w = 0 is in every family
            b = max(cand, key=lambda r: r["val_recall@10"])
            summary[f"{f}_lam{lam:g}"] = {"dec": b["dec"], **{k: b[k] for k in ("val_recall@10", "val_ndcg@10", "test_recall@10", "test_ndcg@10")}}
    json.dump({"args": vars(a), "train_args": targs, "ckpt_step": ck.get("step"), "alpha": float(m.trig.alpha), "rows": rows,
               "summary": summary, "elapsed_s": time.time() - t0}, open(a.out, "w"), indent=1)
    print(f"ckpt {a.ckpt} step {ck.get('step')} alpha {float(m.trig.alpha):.3f}  ({time.time() - t0:.0f}s)")
    for k, v in summary.items():
        print(f"  {k:18s} {v['dec']:24s} val R10 {v['val_recall@10']:.4f} N10 {v['val_ndcg@10']:.4f} | test R10 {v['test_recall@10']:.4f} N10 {v['test_ndcg@10']:.4f}")


if __name__ == "__main__":
    main()

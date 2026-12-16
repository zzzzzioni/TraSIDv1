"""Evaluate a trained run with trigger-only classifier-free guidance, on validation and test.

One [MASK] pass per user gives the SID-head scores S and the trigger prior log pi of the last item. The guided score is
    s_w(j) = S(j) + alpha * [(1 + w) log pi(j | h) - w log rho_j],        rho = softmax(b)
where rho is the prior with no usable trigger (the "unconditional" prior). w = 0 is the trained score. Recall/NDCG@5,10
(full-catalogue ranking, ties counted against the target) are written for every w in W_GRID to <run>/guidance.json;
scripts/select_w.py picks w on validation.

usage: python tools/evaluate.py --run runs/toys_s7
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MASK, NH, PAD, make_batch  # noqa: E402
from model import block_items, build_model, encode, item_logits, put_block  # noqa: E402

torch.set_num_threads(4)
W_GRID = (0.0, -0.5, 0.25, 0.5, 0.75, 1.0, 2.0)   # w = 0 (the trained score) first: it wins ties in select_w.py


def rank_metrics(scores, targets, ks=(5, 10)):
    """Per-user Recall@k / NDCG@k. Pessimistic ties: rank = number of other items scored >= the target."""
    st = scores.gather(1, targets.view(-1, 1))
    rank = (scores >= st).sum(1) - 1  # 0 = top
    out = {}
    for k in ks:
        hit = (rank < k).float()
        out[f"recall@{k}"] = hit
        out[f"ndcg@{k}"] = hit / torch.log2(rank.float() + 2)
    return out


@torch.no_grad()
def components(m, row, index, table):
    """Evaluation rows (target = last block) -> S [B, N], log pi [B, N], items, target slot ([MASK] pass)."""
    B, L = row.shape
    dev = row.device
    J = L // NH
    ts = (row != PAD).sum(1) - NH
    tslot = ts // NH
    items = block_items(index, row)
    ar = torch.arange(B, device=dev)
    tidx = ts[:, None] + torch.arange(NH, device=dev)
    xin = put_block(row, tidx, torch.full_like(tidx, MASK))
    obs = items >= 0
    obs[ar, tslot] = False
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = encode(m, xin, torch.zeros(row.shape, device=dev))
    V = obs & (torch.arange(J, device=dev)[None] < tslot[:, None])
    blk = out.view(B, J, NH, -1)
    ob = blk[ar, tslot]
    S = item_logits(m, ob, table).float()
    lpi = m.trigger_prior.log_pi(ob.mean(1), ar, V, blk.mean(2), items.clamp_min(0)).float()
    return S, lpi, items, tslot


def guided_scores(S, lpi, lrho, a):
    ls = lambda x: torch.log_softmax(x, -1)
    return {w: ls(S + a * lpi) if w == 0 else ls(S + a * ((1 + w) * lpi - w * lrho)) for w in W_GRID}


def evaluate(m, data, index, table, split, bs=128):
    dev = table.device
    seqs_all = data.val if split == "val" else data.test
    a = float(m.trigger_prior.alpha)
    with torch.no_grad():   # log rho = log pi with no usable trigger (the null component alone)
        lrho = torch.softmax(m.trigger_prior.bias, 0).clamp_min(1e-30).log()[None]
    acc = {}
    for s0 in range(0, len(data.users), bs):
        ub = data.users[s0:s0 + bs]
        row = make_batch(seqs_all[s0:s0 + len(ub)], dev)
        S, lpi, items, tslot = components(m, row, index, table)
        y = torch.tensor([(u[:-1] if split == "val" else u)[-1] for u in ub], device=dev)
        assert torch.equal(items[torch.arange(len(ub), device=dev), tslot], y)
        for w, sc in guided_scores(S, lpi, lrho, a).items():
            mt = {k: float(v.sum()) for k, v in rank_metrics(sc, y).items()}
            acc[w] = mt if w not in acc else {k: acc[w][k] + mt[k] for k in mt}
    return {w: {k: v / len(data.users) for k, v in d.items()} for w, d in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory of tools/train.py (args.json, best.pt)")
    a = ap.parse_args()
    targs = json.load(open(os.path.join(a.run, "args.json")))
    m, data, index, table = build_model(targs["data"], "cuda")
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    t0 = time.time()
    res = {sp: evaluate(m, data, index, table, sp) for sp in ("val", "test")}
    rows = [{"w": w, **{f"{sp}_{k}": v for sp in res for k, v in res[sp][w].items()}} for w in W_GRID]
    json.dump({"run": a.run, "data": targs["data"], "ckpt_step": ck.get("step"), "alpha": float(m.trigger_prior.alpha),
               "rows": rows, "elapsed_s": time.time() - t0}, open(os.path.join(a.run, "guidance.json"), "w"), indent=1)
    print(f"{a.run}: best step {ck.get('step')}, alpha {float(m.trigger_prior.alpha):.3f} ({time.time() - t0:.0f}s)")
    for r in rows:
        print(f"  w {r['w']:>5g}  val R@10 {r['val_recall@10']:.4f} N@10 {r['val_ndcg@10']:.4f} | "
              f"test R@10 {r['test_recall@10']:.4f} N@10 {r['test_ndcg@10']:.4f}")


if __name__ == "__main__":
    main()

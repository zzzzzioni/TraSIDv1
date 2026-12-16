"""Train the model (masked SID modelling + trigger prior + prefix-tree denoising) and keep the best checkpoint.

Training rows (MaskGR's recipe): each row draws a masking rate f ~ U(0, 1); each item block is a prediction slot with
probability f, and a slot's cross-entropy is weighted by 1/f (normalised over the batch). A row is then
  - a [MASK] row (probability 1 - p_diff): the slots are replaced by [MASK];
  - a denoising row (probability p_diff): each slot is replaced by x_t ~ q_t(. | x_0) (tools/noise.py) with
    t ~ U(0, 1) per row, and the per-digit corruption level is given to the encoder by the level embedding.
    The kernel pi is the model's own prediction for that slot from the [MASK] pass (no gradient, leave-one-out
    counts), so x_t is an item that the current model finds plausible for this user.
Both kinds of rows use the item-level cross-entropy of score = S + alpha * log pi over the whole catalogue.
Validation (every --val_every steps): Recall@10 of the [MASK]-pass score of the last item; best.pt keeps the best step.

usage: python tools/train.py --data toys --seed 7 --out runs/toys_s7 [--steps 8000] [--p_diff 0.5]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import MASK, NH, PAD, batch_order, lr_factor, make_batch  # noqa: E402
from model import block_items, build_model, encode, put_block, slot_logits  # noqa: E402
from noise import TreeNoise  # noqa: E402
from evaluate import rank_metrics  # noqa: E402

torch.set_num_threads(4)


def train_loss(m, x, index, table, noise, p_diff):
    """x [B, L] training tokens -> (weighted mean cross-entropy, sum of weights)."""
    B, L = x.shape
    J = L // NH
    dev = x.device
    items = block_items(index, x)
    valid = items >= 0
    f = torch.rand(B, device=dev)
    region = (torch.rand(B, J, device=dev) < f[:, None]) & valid               # prediction slots
    obs = valid & ~region
    xm = torch.where(region.repeat_interleave(NH, 1), torch.full_like(x, MASK), x)
    tb, tj = region.nonzero(as_tuple=True)
    y = items[tb, tj]
    diff_row = torch.rand(B, device=dev) < p_diff
    # [MASK] pass: every row (also gives the kernel of the denoising rows)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_m = encode(m, xm, torch.zeros(x.shape, device=dev))
    lg_m = slot_logits(m, out_m, items, obs, tb, tj, table, y=y).float()
    ce = torch.logsumexp(lg_m, 1) - lg_m.gather(1, y[:, None]).squeeze(1)
    # denoising rows: slots filled with x_t instead of [MASK]
    sel = diff_row[tb]
    if sel.any():
        db, dj, dy = tb[sel], tj[sel], y[sel]
        with torch.no_grad():
            pi = torch.softmax(slot_logits(m, out_m.detach(), items, obs, db, dj, table, y=dy).float(), -1).clamp_min(1e-12)
        t = torch.rand(B, device=dev)
        xt_tok = table[noise.sample_forward(dy, t[db], pi)]
        rows = diff_row.nonzero().squeeze(1)                                       # encode only the denoising rows
        newid = torch.full((B,), -1, dtype=torch.long, device=dev)
        newid[rows] = torch.arange(len(rows), device=dev)
        Bd = len(rows)
        xin = x[rows].clone().view(Bd, J, NH)
        xin[newid[db], dj] = xt_tok
        lev = torch.zeros(Bd, J, NH, device=dev)
        lev[newid[db], dj] = noise.digit_levels(t[db])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out_d = encode(m, xin.view(Bd, L), lev.view(Bd, L))
        lg_d = slot_logits(m, out_d, items[rows], obs[rows], newid[db], dj, table, y=dy).float()
        ce_d = torch.logsumexp(lg_d, 1) - lg_d.gather(1, dy[:, None]).squeeze(1)
        ce = torch.where(sel, torch.zeros_like(ce), ce)
        ce = ce.index_put((sel.nonzero().squeeze(1),), ce_d)
    w = 1.0 / f[tb]
    return (ce * w).sum() / w.sum(), float(w.sum())


@torch.no_grad()
def mask_scores(m, row, index, table):
    """Evaluation rows (target = last block) -> log-softmax item scores of the [MASK] pass [B, N], items, target slot."""
    B, L = row.shape
    dev = row.device
    ts = (row != PAD).sum(1) - NH
    tslot = ts // NH
    items = block_items(index, row)
    ar = torch.arange(B, device=dev)
    tidx = ts[:, None] + torch.arange(NH, device=dev)
    obs = items >= 0
    obs[ar, tslot] = False
    xm = put_block(row, tidx, torch.full_like(tidx, MASK))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = encode(m, xm, torch.zeros(row.shape, device=dev))
    return torch.log_softmax(slot_logits(m, out, items, obs, ar, tslot, table).float(), -1), items, tslot


def evaluate_split(m, data, index, table, split, bs=64):
    """Mean Recall/NDCG@5,10 of the [MASK]-pass score on 'val' (target = second to last item) or 'test' (last)."""
    dev = table.device
    seqs_all = data.val if split == "val" else data.test
    acc = None
    for s0 in range(0, len(data.users), bs):
        ub = data.users[s0:s0 + bs]
        row = make_batch(seqs_all[s0:s0 + len(ub)], dev)
        sc, items, tslot = mask_scores(m, row, index, table)
        y = torch.tensor([(u[:-1] if split == "val" else u)[-1] for u in ub], device=dev)
        assert torch.equal(items[torch.arange(len(ub), device=dev), tslot], y)
        mt = {k: float(v.sum()) for k, v in rank_metrics(sc, y).items()}
        acc = mt if acc is None else {k: acc[k] + mt[k] for k in mt}
    return {k: v / len(data.users) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["beauty", "toys", "sports", "yelp"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--p_diff", type=float, default=0.5)     # share of denoising rows (0 = [MASK] objective only)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val_every", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def emit(d):
        d["time"] = time.time()
        logf.write(json.dumps(d) + "\n"); logf.flush()
        print(json.dumps(d), flush=True)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    m, data, index, table = build_model(a.data, dev)
    noise = TreeNoise(data.table, device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.999))
    lengths = np.array([len(s) for s in data.train])
    rng = np.random.default_rng(a.seed)
    best, step, t0, order = -1.0, 0, time.time(), []
    m.train()
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = a.lr * lr_factor(step, a.steps, a.warmup)
        opt.zero_grad(set_to_none=True)
        loss_acc, wtot = 0.0, 0.0
        for _ in range(a.accum):
            if not order:
                order = batch_order(lengths, a.bs, a.accum, rng)
            b = order.pop()
            x = make_batch([data.train[i] for i in b], dev)
            loss, w = train_loss(m, x, index, table, noise, a.p_diff)
            (loss * w).backward()
            loss_acc += float(loss) * w
            wtot += w
        for p in m.parameters():
            if p.grad is not None:
                p.grad.div_(wtot)
        torch.nn.utils.clip_grad_norm_(m.parameters(), a.clip)
        opt.step()
        step += 1
        if step % 100 == 0:
            emit({"step": step, "train_loss": round(loss_acc / wtot, 4), "lr": opt.param_groups[0]["lr"],
                  "alpha": round(float(m.trigger_prior.alpha), 3), "elapsed_h": round((time.time() - t0) / 3600, 3)})
        if step % a.val_every == 0 or step == a.steps:
            m.eval()
            r = evaluate_split(m, data, index, table, "val")
            m.train()
            emit({"step": step, "split": "val", **r})
            if r["recall@10"] > best:
                best = r["recall@10"]
                torch.save({"state_dict": m.state_dict(), "step": step}, os.path.join(a.out, "best.pt"))
    emit({"done": True, "best_val_recall@10": best})


if __name__ == "__main__":
    main()

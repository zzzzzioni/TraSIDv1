"""Lean single-GPU trainer/evaluator for MaskGR that reuses the original module.

What is reused unchanged from MaskGR (so the model/objective/decoder are the paper's):
  - DiscreteDiffusionModule built from the same hydra config (encoder, embedding table, loss)
  - module.mask_input_and_labels / module.model_step   (training objective)
  - module.eval_step (beam search decoding) + module.evaluator (Recall/NDCG)
  - collate_fn_train + Identity / NextKTokenMasking label functions (batch format)

What is replaced (the slow / rigid parts):
  - TFRecord + IterableDataset + Lightning DDP  ->  in-memory tensors on one GPU
  - fixed-content random batches padded to 120   ->  optional length-bucketed batches
    (each batch is padded only to its own longest sequence)
  - Lightning loop                               ->  plain AdamW loop with optional bf16
    autocast and a schedule whose decay actually ends inside the training budget

Data: sequential.txt (1-based P5 item ids, user per line), shifted to 0-based like
tools/prepare_local_p5.py; train = seq[:-2], val = seq[:-1], test = seq; tokens are the
last 120 (24 items x 5 digits), matching pad_or_trim_sequence in the Lightning pipeline.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.loading.components.collate_functions import collate_fn_train  # noqa: E402
from src.data.loading.components.label_function import Identity, NextKTokenMasking  # noqa: E402

torch.set_float32_matmul_precision("medium")  # same as src/train.py:14 (TF32 matmuls)

PAD = -1        # model.padding_token_id
MASK = 256      # model.masking_token_id (= vocab_size)
SEQ_LEN = 120   # seq_len in the experiment config
NH = 5          # num_hierarchies


# ----------------------------------------------------------------------------- model
def build_module(sid_path, overrides=()):
    """Instantiate DiscreteDiffusionModule from the exact experiment config."""
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=os.path.join(ROOT, "configs"), version_base="1.3"):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=discrete_diffusion_train", f"sid_data_path={sid_path}",
                       "paths.output_dir=/tmp/unused", *overrides],
            return_hydra_config=False,
        )
    module = instantiate(cfg.model)
    return module, cfg


# ----------------------------------------------------------------------------- data
def load_splits(seq_path, sid_path):
    sid = torch.load(sid_path)  # [NH, num_items], 0-based item index
    assert sid.shape[0] == NH, sid.shape
    table = sid.t().contiguous()  # [num_items, NH]
    users = []
    with open(seq_path) as f:
        for line in f:
            p = line.split()
            if p:
                users.append([int(x) - 1 for x in p[1:]])
    assert min(min(u) for u in users) >= 0 and max(max(u) for u in users) < table.shape[0]

    def tok(items):
        return table[torch.tensor(items)].reshape(-1)[-SEQ_LEN:].clone()

    train = [tok(u[:-2]) for u in users]
    val = [tok(u[:-1]) for u in users]
    test = [tok(u) for u in users]
    hist = [u[:-2] for u in users]  # items available as history at training time
    return SimpleNamespace(train=train, val=val, test=test, users=users, hist=hist,
                           table=table, num_items=table.shape[0])


def make_batch(seqs, label_fn, device):
    mi, ld = collate_fn_train(
        batch={"sequence_data": list(seqs)},
        labels={"sequence_data": SimpleNamespace(transform=label_fn)},
        sequence_length=SEQ_LEN, masking_token=MASK, padding_token=PAD,
    )
    mi.transformed_sequences["sequence_data"] = mi.transformed_sequences["sequence_data"].to(device)
    for k in ("labels", "label_location"):
        d = getattr(ld, k)
        if d.get("sequence_data") is not None:
            d["sequence_data"] = d["sequence_data"].to(device)
    return mi, ld


def batch_order(lengths, bs, bucket, pool_batches, rng):
    """One epoch of batches (lists of indices). bucket=False -> plain random batches."""
    idx = rng.permutation(len(lengths))
    if bucket == 2:
        # Within-step sorting: each consecutive group of `pool_batches` (= accum) micro-batches is
        # ONE uniformly random sample of bs*accum users, sorted by length and split. The step's
        # gradient is therefore over the same kind of random sample as an unbucketed step; only the
        # padding inside each micro-batch shrinks. No batch-level shuffle (would break the groups).
        pool = bs * pool_batches
        out = []
        for s in range(0, len(idx) - pool + 1, pool):  # drop the incomplete last pool
            chunk = idx[s:s + pool]
            chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
            out += [chunk[i:i + bs] for i in range(0, pool, bs)]
        return out
    if bucket:
        out = []
        pool = bs * pool_batches
        for s in range(0, len(idx), pool):
            chunk = idx[s:s + pool]
            chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
            out += [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
        out = [b for b in out if len(b) == bs]  # drop_last, as the Lightning loader
        rng.shuffle(out)
        return out
    return [idx[i:i + bs] for i in range(0, len(idx) - bs + 1, bs)]


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(module, seqs, device, bs=768, seed=7, amp=False):
    module.eval()
    torch.manual_seed(seed)
    module.evaluator.reset()
    label_fn = NextKTokenMasking(next_k=NH)
    for s in range(0, len(seqs), bs):
        batch = make_batch(seqs[s:s + bs], label_fn, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            module.eval_step(batch, None)
    out = {k: float(m.compute()) for k, m in module.evaluator.metrics.items()}
    module.evaluator.reset()
    module.train()
    return out


# ----------------------------------------------------------------------------- train
def lr_factor(step, total, warmup, schedule, min_ratio):
    if schedule == "paper":  # WarmupLinearScheduler with scheduler_steps=700000
        if step < warmup:
            return (1 - min_ratio) * step / max(1, warmup) + min_ratio
        return max(0.0, 1.0 + (min_ratio - 1) * (step - warmup) / max(1.0, 700000 - warmup)) + 5e-5
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    if schedule == "cosine":
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    if schedule == "linear":
        return min_ratio + (1 - min_ratio) * (1 - p)
    if schedule == "constant":
        return 1.0
    raise ValueError(schedule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", default=os.path.join(ROOT, "data/beauty/sequential.txt"))
    ap.add_argument("--sid", default=os.path.join(ROOT, "data/beauty/sids/flan-t5-xl_rkmeans_4_256.pt"))
    ap.add_argument("--ckpt", default=None, help="load a Lightning ckpt state_dict")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--eval_seeds", default="7")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--schedule", default="cosine", choices=["paper", "cosine", "linear", "constant"])
    ap.add_argument("--min_ratio", type=float, default=0.0)
    ap.add_argument("--bucket", type=int, default=1)
    ap.add_argument("--pool_batches", type=int, default=16)
    ap.add_argument("--amp", type=int, default=1, help="bf16 autocast for training")
    ap.add_argument("--eval_amp", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--val_users", type=int, default=0, help="0 = all users")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max_hours", type=float, default=1e9)
    ap.add_argument("--clip", type=float, default=1.0, help="grad-norm clip (experiment cfg: 1.0)")
    ap.add_argument("--loss_norm", default="tokens", choices=["tokens", "batch"])
    ap.add_argument("--arm", default="mask", choices=["mask", "unif", "pers", "hier"])
    ap.add_argument("--hier_b", default="1,1.5,2,3,4", help="hier arm: tail exponents b_l (S_l=(1-t)^b_l)")
    ap.add_argument("--hier_prior", default='{"pop":1,"trans":0.3}', help="hier arm: item prior weights")
    ap.add_argument("--hier_loss", default="token", choices=["token", "item", "resid"],
                    help="token: MaskGR per-token CE; item: catalogue-softmax CE; resid: Bayes-residual catalogue CE")
    ap.add_argument("--hier_alpha", default="fixed", choices=["fixed", "learn"], help="resid: prior weight alpha")
    ap.add_argument("--t1", type=int, default=0, help="non-absorbing arms: level fixed at t=1 inside the region")
    ap.add_argument("--t1_prob", type=float, default=0.0, help="hier arm: per-row t=1 with this prob, else t~U(0,1)")
    ap.add_argument("--kp_w", default="1,1,1", help="kernel prior weights pop,sem,rep[,trans]")
    ap.add_argument("--na_steps", type=int, default=5)
    ap.add_argument("--na_chains", type=int, default=4)
    ap.add_argument("--override", action="append", default=[], help="hydra override for the model config")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    def emit(d):
        d["time"] = time.time()
        log.write(json.dumps(d) + "\n"); log.flush()
        print(json.dumps(d), flush=True)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda")
    module, _ = build_module(args.sid, args.override)
    kp = hk = None
    if args.arm != "mask":
        from arms import LevelEmbedding
        module.level_emb = LevelEmbedding(module.embedding_dim)
    if args.arm == "hier" and args.hier_loss == "resid" and args.hier_alpha == "learn":
        module.prior_alpha = torch.nn.Parameter(torch.tensor(1.0))
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = module.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(("evaluator", "train_loss", "val_loss", "test_loss"))]
        assert not bad and not unexpected, (bad, unexpected)
    module.to(device)
    data = load_splits(args.seq, args.sid)
    val_seqs = data.val if not args.val_users else data.val[: args.val_users]
    val_tg = [u[-2] for u in data.users][: len(val_seqs)]
    if args.arm != "mask":
        from arms import KernelPrior, SidIndex
        from prior import ItemPrior
        wp, ws, wr, wt = ([float(v) for v in args.kp_w.split(",")] + [0.0])[:4]
        ip = ItemPrior(data.table, data.hist, data.num_items)
        kp = KernelPrior(ip, wp, ws, wr, device, w_tr=wt)
        kp.index = SidIndex(data.table).to(device)
        if args.arm == "hier":
            from hier import HierKernel
            hk = HierKernel(ip, kp.index.table, [float(v) for v in args.hier_b.split(",")],
                            json.loads(args.hier_prior), device)
            module.hier_residual = args.hier_loss == "resid"

    def validate(seed=7):
        if args.arm == "mask":
            return evaluate(module, val_seqs, device, seed=seed, amp=bool(args.eval_amp))
        from eval_arms import eval_split
        return eval_split(module, kp, val_seqs, val_tg, "hier" if args.arm == "hier" else "na", steps=args.na_steps,
                          chains=args.na_chains, init="nu", seed=seed, kernel=args.arm, hk=hk)[0.0]

    if args.eval_only:
        for s in [int(x) for x in args.eval_seeds.split(",")]:
            for name, seqs in (("val", data.val), ("test", data.test)):
                t = time.time()
                emit({"split": name, "eval_seed": s, **evaluate(module, seqs, device, seed=s, amp=bool(args.eval_amp)),
                      "sec": round(time.time() - t, 1)})
        return

    opt = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.999))
    lengths = np.array([len(s) for s in data.train])
    if args.bucket == 2:
        assert args.pool_batches == args.accum, "bucket=2 needs --pool_batches == --accum"
    rng = np.random.default_rng(args.seed)
    label_fn = Identity()
    best, step, t0, tok_real, tok_padded = -1.0, 0, time.time(), 0, 0
    order = []
    module.train()
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(step, args.steps, args.warmup, args.schedule, args.min_ratio)
        opt.zero_grad(set_to_none=True)
        loss_acc, wtot = 0.0, 0.0
        for _ in range(args.accum):
            if not order:
                order = batch_order(lengths, args.bs, args.bucket, args.pool_batches, rng)
            b = order.pop()
            mi, ld = make_batch([data.train[i] for i in b], label_fn, device)
            x = mi.transformed_sequences["sequence_data"]
            tok_real += int((x != PAD).sum()); tok_padded += x.numel()
            if args.arm == "mask":
                mi, ld, fr = module.mask_input_and_labels(mi, ld)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                    _, loss = module.model_step(mi, ld, fr)
            else:
                from arms import corrupt_na, na_loss, token_nu
                hier_item = args.arm == "hier" and args.hier_loss != "token"
                if args.arm == "hier":
                    from hier import corrupt_hier, hier_item_loss
                    if hier_item:
                        xin, lev, region, fr, aux = corrupt_hier(x, hk, kp, return_aux=True, t_fixed=1.0 if args.t1 else None, t1_prob=args.t1_prob)
                    else:
                        xin, lev, region, fr = corrupt_hier(x, hk, kp, t_fixed=1.0 if args.t1 else None, t1_prob=args.t1_prob)
                else:
                    xin, lev, region, fr = corrupt_na(x, token_nu(kp, x, args.arm), t_fixed=1.0 if args.t1 else None)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
                    if hier_item:
                        loss, _ = hier_item_loss(module, xin, lev, aux, fr, hk, residual=args.hier_loss == "resid")
                    else:
                        loss, _ = na_loss(module, x, xin, lev, region, fr)
                # same token weight as below: sum over region of 1/f
                ld.label_location["sequence_data"] = torch.nonzero(region)
            if args.loss_norm == "tokens":
                # model_step returns sum(w*l)/sum(w) per micro-batch, w = 1/f_row per masked
                # token (same expression as model_step). Re-weight by sum(w) so the step loss is
                # sum(w*l)/sum(w) over the WHOLE step: a short-sequence bucket then counts by its
                # token count, as it does inside a mixed-length Lightning batch.
                w = float((1.0 / fr)[ld.label_location["sequence_data"][:, 0]].sum())
            else:
                w = 1.0  # Lightning semantics: each micro-batch weighted equally
            (loss * w).backward()
            loss_acc += float(loss) * w
            wtot += w
        for p in module.parameters():
            if p.grad is not None:
                p.grad.div_(wtot)
        loss_acc /= wtot
        if args.clip > 0:  # Lightning trainer.gradient_clip_val=1.0 (norm clipping)
            torch.nn.utils.clip_grad_norm_(module.parameters(), args.clip)
        opt.step()
        step += 1
        if step % 100 == 0:
            if getattr(module, "prior_alpha", None) is not None:
                emit({"step": step, "prior_alpha": float(module.prior_alpha)})
            emit({"step": step, "train_loss": round(loss_acc, 4), "lr": opt.param_groups[0]["lr"],
                  "elapsed_h": round((time.time() - t0) / 3600, 3),
                  "pad_frac": round(1 - tok_real / max(1, tok_padded), 3)})
        if step % args.val_every == 0 or step == args.steps:
            tv = time.time()
            m = validate()
            emit({"step": step, "split": "val", **m, "val_sec": round(time.time() - tv, 1),
                  "elapsed_h": round((time.time() - t0) / 3600, 3)})
            r10 = m.get("recall@10", -1)
            torch.save({"state_dict": module.state_dict(), "step": step}, os.path.join(args.out, "last.pt"))
            if r10 > best:
                best = r10
                torch.save({"state_dict": module.state_dict(), "step": step, "val": m},
                           os.path.join(args.out, "best.pt"))
        if (time.time() - t0) / 3600 > args.max_hours:
            emit({"stopped": "max_hours", "step": step}); break
    emit({"done": True, "best_val_recall@10": best, "steps": step})


if __name__ == "__main__":
    main()

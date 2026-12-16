"""Data loading and model construction shared by tools/trig.py and tools/trig_diff.py.

  - build_module: the MaskGR DiscreteDiffusionModule (encoder + SID embedding tables) from configs/model.yaml
  - load_splits:  sequential.txt (1-based P5 item ids, one user per line) -> 0-based ids; leave-one-out splits
                  train = seq[:-2], val = seq[:-1], test = seq; tokens are the last 120 (24 items x 5 SID digits)
  - make_batch / batch_order / lr_factor: batching (optionally length-bucketed) and the learning-rate schedule
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.loading.components.collate_functions import collate_fn_train  # noqa: E402

torch.set_float32_matmul_precision("medium")  # TF32 matmuls, as in the original MaskGR train.py

PAD = -1        # model.padding_token_id
MASK = 256      # model.masking_token_id (= vocab_size)
SEQ_LEN = 120   # seq_len in the experiment config
NH = 5          # num_hierarchies


# ----------------------------------------------------------------------------- model
def build_module(sid_path, overrides=()):
    """Instantiate DiscreteDiffusionModule from configs/model.yaml (the resolved MaskGR experiment config).
    overrides: "model.<key path>=<value>" strings, e.g. "model.model.encoder_layer.dropout=0.1"."""
    import yaml
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"sid_path": sid_path, "model": OmegaConf.load(os.path.join(ROOT, "configs", "model.yaml"))})
    for ov in overrides:
        key, val = ov.split("=", 1)
        assert OmegaConf.select(cfg, key) is not None, f"unknown config key {key}"
        OmegaConf.update(cfg, key, yaml.safe_load(val), merge=False)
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

"""Data loading, batching, and the MaskGR backbone.

  load_splits    : data/<name>/sequential.txt (one user per line: user id, then 1-based item ids in time order)
                   -> 0-based item ids and leave-one-out splits: train = seq[:-2], val = seq[:-1], test = seq.
                   Each split keeps the SID tokens of the last 24 items (24 items x 5 digits = 120 tokens).
  make_batch     : right-padded token batch (MaskGR's collate function).
  batch_order    : one epoch of micro-batches. Each optimizer step uses one random sample of bs * accum users,
                   sorted by length inside the step so that its micro-batches need less padding.
  lr_factor      : linear warm-up, then cosine decay to 0.
  build_backbone : MaskGR's DiscreteDiffusionModule (Transformer encoder + SID embedding tables) from
                   configs/model.yaml.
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
from src.data.loading.components.label_function import Identity  # noqa: E402

torch.set_float32_matmul_precision("medium")  # TF32 matmuls, as in the original MaskGR train.py

NH = 5          # SID digits per item
PAD = -1        # padding token
MASK = 256      # [MASK] token (= codebook size)
SEQ_LEN = 120   # 24 items x 5 digits


def data_paths(data):
    """-> (sequential.txt, SID table [5, num_items]) of a dataset under <repo>/data/<data>/."""
    return (os.path.join(ROOT, f"data/{data}/sequential.txt"),
            os.path.join(ROOT, f"data/{data}/sids/flan-t5-xl_rkmeans_4_256.pt"))


def load_splits(data):
    seq_path, sid_path = data_paths(data)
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
    hist = [u[:-2] for u in users]  # training part of every sequence (the only source of transition counts)
    return SimpleNamespace(train=train, val=val, test=test, users=users, hist=hist,
                           table=table, num_items=table.shape[0])


def make_batch(seqs, device):
    """list of token sequences -> [B, L] right-padded tokens (PAD = -1)."""
    mi, _ = collate_fn_train(
        batch={"sequence_data": list(seqs)},
        labels={"sequence_data": SimpleNamespace(transform=Identity())},
        sequence_length=SEQ_LEN, masking_token=MASK, padding_token=PAD,
    )
    return mi.transformed_sequences["sequence_data"].to(device)


def batch_order(lengths, bs, accum, rng):
    """One epoch of micro-batches (index arrays), consumed from the end with list.pop()."""
    idx = rng.permutation(len(lengths))
    pool = bs * accum
    out = []
    for s in range(0, len(idx) - pool + 1, pool):  # drop the incomplete last pool
        chunk = idx[s:s + pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out += [chunk[i:i + bs] for i in range(0, pool, bs)]
    return out


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * p))


def build_backbone(sid_path):
    """MaskGR's DiscreteDiffusionModule from configs/model.yaml (resolved from MaskGR's hydra experiment config)."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"sid_path": sid_path, "model": OmegaConf.load(os.path.join(ROOT, "configs", "model.yaml"))})
    return instantiate(cfg.model)

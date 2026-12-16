# Masked Generative Recommendation with a Learned Trigger Prior

A masked generative recommender over semantic IDs (SIDs), built on the MaskGR backbone, with three additions:

1. **Learned multi-trigger transition prior** `π(j | h)`, trained jointly with the SID model. Each observed history item (a "trigger") proposes next items through its Dirichlet-smoothed transition-count row. A learned attention mixes these proposals with a learned global popularity `ρ = softmax(b)`. The prior enters the item score log-linearly:

   ```
   score(j) = S_sid(j | h) + α · log π(j | h)
   ```

2. **Prefix-tree denoising objective.** Half of the training rows fill the target block with an item corrupted inside its SID prefix tree, instead of `[MASK]`. The corruption kernel is the model's own prediction, with gradients stopped. The model then reconstructs the original item.

3. **Trigger-only classifier-free guidance at inference.** The guided score is

   ```
   S + α[(1+w) · log π − w · log ρ]
   ```

   `w` is chosen on the validation set from {−0.5, 0, 0.25, 0.5, 0.75, 1, 2}.

All items are scored with one forward pass (target block = `[MASK]`). The ranking is over the full catalogue, and previously seen items are not removed.

## Layout

| Path | What it is |
|---|---|
| `tools/trig.py` | `TrigHead`: the prior (transition counts `C`, learned `ρ = softmax(b)`, concentration `β`, trigger attention, weight `α`). Also `build()` (model + data) and `data_paths()`. |
| `tools/hier.py` | SID prefix-tree forward kernel (keep-or-resample per depth, `S_l(t) = (1-t)^b_l`) and the SID head `item_logits`. |
| `tools/trig_diff.py` | Training: `[MASK]` rows plus denoising rows, item-level softmax CE, `1/f` weights. Also validation, `best.pt` selection, and `--eval_only`. |
| `tools/arms.py` | Encoder call, level (noise) embedding, SID index helpers. |
| `tools/fastrain.py` | Loads `sequential.txt` and the SID table, builds the leave-one-out splits, and instantiates the MaskGR module from `configs/model.yaml`. |
| `tools/prior.py` | Transition-count matrix from the training split, and Recall/NDCG. |
| `tools/guidance_eval.py` | Scores val/test for every guidance weight and writes `guidance.json`. |
| `scripts/run.sh` | One run end to end: train → eval → guidance grid → select `w`. |
| `scripts/select_w.py` | Selects `w` on validation and prints test metrics (mean ± std over several runs). |
| `src/` | MaskGR backbone (Snap Inc., see `LICENSE`): the masked-diffusion module, rotary Transformer encoder, and batch/label helpers. Trimmed to what this pipeline uses; the only edits are removed imports of the deleted training-infrastructure files. |
| `configs/model.yaml` | The backbone config, resolved once from MaskGR's hydra experiment config (`discrete_diffusion_train`). |
| `data/<dataset>/` | `sequential.txt` and `sids/flan-t5-xl_rkmeans_4_256.pt` for beauty, toys, sports and yelp. |

`tools/*.py` also contain options from experiments that the final model does not use (for example `--frozen_prior`, `--corrupt`, `--selfcond`). `scripts/run.sh` passes the exact arguments of the reported model.

## Data

- **Interactions:** `data/<d>/sequential.txt` is the 5-core P5 preprocessing. Each line is `user item_1 item_2 ...`, with 1-based item ids in time order.
- **Split:** leave-one-out. The last item of each user is test, the second to last is validation, and the rest is training. The transition counts are built from the training part only.
- **SIDs:** 5 digits per item. The first four come from residual k-means (4 levels × 256) on flan-t5-xl embeddings of the item text, generated with the GRID pipeline (not included). The fifth digit makes the ID unique among items that share the first four.

| Dataset | #Users | #Items | #Interactions | Avg. length |
|---|---|---|---|---|
| Beauty | 22,363 | 12,101 | 198,502 | 8.88 |
| Toys | 19,412 | 11,924 | 167,597 | 8.63 |
| Sports | 35,598 | 18,357 | 296,337 | 8.32 |
| Yelp | 30,431 | 20,033 | 316,354 | 10.40 |

## Setup

Tested with Python 3.10 and PyTorch 2.6.0 (CUDA 12.4) on one NVIDIA RTX A6000 (48 GB).

```bash
pip install -r requirements.txt
```

The default batch (512 × 4 accumulation) needs about 25–30 GB of GPU memory.

## Run

```bash
# full model, one dataset and seed (outputs in runs/toys_s7/)
CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh toys 7

# three seeds, then mean +- std
for s in 7 8 9; do CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh toys $s; done
python scripts/select_w.py runs/toys_s7 runs/toys_s8 runs/toys_s9

# ablation "w/o denoising" ([MASK] objective only)
P_DIFF=0.0 bash scripts/run.sh toys 7 runs_nodenoise
# ablation "w/o guidance" = the "w = 0" line printed by select_w.py
```

- **Training length:** 8,000 steps for the Amazon datasets and 24,000 steps for Yelp. The Yelp length was chosen on Yelp validation; nothing else differs between datasets.
- **Checkpoint selection:** validation every 2,000 steps, and `best.pt` is the step with the best validation Recall@10.
- **Training time:** about 1.5–3 h for 8k steps on an A6000.
- **Quick pipeline check (a few minutes):**

  ```bash
  STEPS=40 EXTRA="--val_every 20 --bs 64 --accum 1" bash scripts/run.sh toys 7 runs_smoke
  ```

## Expected results

Test set, mean ± sample std over seeds 7, 8 and 9. `w` is selected on validation.

| Dataset | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| Beauty | 0.0632 ± 0.0006 | 0.0454 ± 0.0007 | 0.0876 ± 0.0008 | 0.0532 ± 0.0003 |
| Toys | 0.0720 ± 0.0008 | 0.0531 ± 0.0005 | 0.0950 ± 0.0014 | 0.0605 ± 0.0007 |
| Sports | 0.0364 ± 0.0012 | 0.0256 ± 0.0012 | 0.0519 ± 0.0009 | 0.0306 ± 0.0010 |
| Yelp (24k steps) | 0.0357 ± 0.0009 | 0.0247 ± 0.0004 | 0.0531 ± 0.0016 | 0.0303 ± 0.0007 |

Ablations (Recall@10 / NDCG@10, same seeds):

| Variant | Beauty | Toys | Sports |
|---|---|---|---|
| Full model | 0.0876 / 0.0532 | 0.0950 / 0.0605 | 0.0519 / 0.0306 |
| w/o guidance (w = 0) | 0.0863 / 0.0519 | 0.0912 / 0.0569 | 0.0509 / 0.0297 |
| w/o denoising (`P_DIFF=0.0`) | 0.0864 / 0.0523 | 0.0933 / 0.0594 | 0.0514 / 0.0304 |

Training on GPU is not bit-deterministic (bf16 autocast and atomic adds). A rerun with the same seed can therefore differ by about ±0.001 Recall@10. Evaluating a fixed checkpoint is deterministic.

## License

`src/` and `configs/model.yaml` come from MaskGR (Copyright (c) 2025 Snap Inc.). They are distributed for non-commercial research and instruction only; see `LICENSE` and `notices.txt`.

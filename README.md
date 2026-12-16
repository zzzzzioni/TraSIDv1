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
| `tools/model.py` | The model: SID head (`item_logits`), the trigger prior (`TriggerPrior`: transition counts `C`, learned `ρ = softmax(b)`, concentration `β`, trigger attention, weight `α`), the combined score (`slot_logits`), and `build_model`. |
| `tools/noise.py` | The prefix-tree forward process `q_t(x_t | x_0)` used to corrupt the denoising rows (`TreeNoise`). |
| `tools/train.py` | Training: `[MASK]` rows plus denoising rows, item-level cross-entropy with `1/f` weights, validation, and `best.pt` selection. |
| `tools/evaluate.py` | Trigger-guided scores of `best.pt` for every `w`, on validation and test → `guidance.json`. |
| `tools/data.py` | Leave-one-out splits from `sequential.txt`, batching, learning-rate schedule, and the MaskGR backbone from `configs/model.yaml`. |
| `scripts/run.sh` | One run end to end: train → evaluate → select `w`. |
| `scripts/select_w.py` | Selects `w` on validation and prints test metrics (mean ± std over several runs). |
| `src/` | MaskGR backbone (Snap Inc., see `LICENSE`): the masked-diffusion module, rotary Transformer encoder, and batch/label helpers. Trimmed to what this pipeline uses; the only edits are removed imports of the deleted training-infrastructure files. |
| `configs/model.yaml` | The backbone config, resolved once from MaskGR's hydra experiment config (`discrete_diffusion_train`). |
| `data/<dataset>/` | `sequential.txt` and `sids/flan-t5-xl_rkmeans_4_256.pt` for beauty, toys, sports and yelp. |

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
- **Training time:** about 1.5–3 h for 8k steps on an A6000. Evaluation takes under a minute.
- **Quick pipeline check (about a minute):**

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

The numbers above come from the research code this repository was extracted from. The extracted code computes the same objective and the same scores: on CPU in fp32, the training loss and every gradient of a batch, the validation scores and the guided test scores are bit-identical to the research code for the same weights and random state, and on GPU it reproduces the research code's evaluation of a trained checkpoint exactly. A run started from scratch is not bit-identical, for two reasons. The research code also created two unused item-embedding tables, so the random initial values of the prior's attention projections differ. In addition, GPU training is not bit-deterministic (bf16 autocast, atomic adds), so even the same code and seed varies by about ±0.001 Recall@10.

## License

`src/` and `configs/model.yaml` come from MaskGR (Copyright (c) 2025 Snap Inc.). They are distributed for non-commercial research and instruction only; see `LICENSE` and `notices.txt`.

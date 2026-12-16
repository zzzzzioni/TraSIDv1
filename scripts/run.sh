#!/bin/bash
# Train + evaluate one run of the model (one dataset, one seed) on one GPU, then pick the guidance weight on validation.
#
#   bash scripts/run.sh <beauty|toys|sports|yelp> <seed> [out_root=runs]
#   e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh toys 7
#
# Steps (all outputs in <out_root>/<data>_s<seed>/, logs next to it):
#   1. tools/trig_diff.py           train; best.pt = checkpoint with the best val Recall@10 (val every 2000 steps)
#   2. tools/trig_diff.py --eval_only   re-evaluate best.pt -> eval.json
#   3. tools/guidance_eval.py       score val/test for every trigger-guidance weight w -> guidance.json
#   4. scripts/select_w.py          choose w on val, print test Recall/NDCG@5/10
# Optional environment variables:
#   P_DIFF=0.0     ablation "w/o denoising" (default 0.5 = the full model); "w/o guidance" = the w = 0 row of step 4
#   STEPS=<n>      training steps (default: 8000 for Amazon, 24000 for Yelp, the val-selected length)
#   EXTRA="..."    extra arguments appended to trig_diff.py (later arguments override earlier ones)
#   PY=<python>    interpreter (default: python)
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:?data: beauty|toys|sports|yelp}; S=${2:?seed}; OUT=${3:-runs}
case "$D" in beauty|toys|sports) DEF_STEPS=8000 ;; yelp) DEF_STEPS=24000 ;; *) echo "unknown data $D"; exit 1 ;; esac
STEPS=${STEPS:-$DEF_STEPS}; P_DIFF=${P_DIFF:-0.5}; EXTRA=${EXTRA:-}; PY=${PY:-python}
export PYTHONPATH=. MASKGR_ATTENTION_IMPL=sdpa OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_TF=0   # transformers is only used for small utilities; never load TensorFlow even if it is installed

ARGS="--accum 4 --bs 512 --clip 1.0 --ema 0.0 --emb id --eval_last 1 --grid 1x1 --head both --lams 0,0.3,1,3 --lr 0.003 \
 --ptrans 0 --select mask --t1 0 --tau count --tdrop 0.0 --val_every 2000 --warmup 1000 --wd 0.001 --steps $STEPS \
 --kernel self --p_diff $P_DIFF --seed $S --data $D $EXTRA"
L=$OUT/${D}_s$S
mkdir -p "$OUT"
if [ -e "$L" ]; then echo "$L already exists; remove it or use another out_root"; exit 1; fi

echo "[$(date)] train $L"
$PY tools/trig_diff.py $ARGS --out "$L" > "$L.log" 2>&1
grep -q '"done": true' "$L.log" || { echo "training did not finish, see $L.log"; exit 1; }
echo "[$(date)] eval_only"
$PY tools/trig_diff.py $ARGS --out "$L" --eval_only "$L/best.pt" > "${L}_eval.log" 2>&1
echo "[$(date)] guidance grid"
$PY tools/guidance_eval.py --ckpt "$L/best.pt" --out "$L/guidance.json" > "${L}_guid.log" 2>&1
$PY scripts/select_w.py "$L"

#!/bin/bash
# Train + evaluate one run (one dataset, one seed) on one GPU, then pick the guidance weight on validation.
#
#   bash scripts/run.sh <beauty|toys|sports|yelp> <seed> [out_root=runs]
#   e.g. CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh toys 7
#
# Steps (outputs in <out_root>/<data>_s<seed>/, logs next to it):
#   1. tools/train.py       train; best.pt = the step with the best validation Recall@10 (checked every 2000 steps)
#   2. tools/evaluate.py    val/test metrics of best.pt for every guidance weight w -> guidance.json
#   3. scripts/select_w.py  choose w on validation, print test Recall/NDCG@5,10
# Optional environment variables:
#   P_DIFF=0.0     ablation "w/o denoising" (default 0.5 = the full model); "w/o guidance" = the w = 0 line of step 3
#   STEPS=<n>      training steps (default: 8000 for Amazon, 24000 for Yelp, the length selected on Yelp validation)
#   EXTRA="..."    extra arguments for tools/train.py (later arguments override earlier ones)
#   PY=<python>    interpreter (default: python)
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:?data: beauty|toys|sports|yelp}; S=${2:?seed}; OUT=${3:-runs}
case "$D" in beauty|toys|sports) DEF_STEPS=8000 ;; yelp) DEF_STEPS=24000 ;; *) echo "unknown data $D"; exit 1 ;; esac
STEPS=${STEPS:-$DEF_STEPS}; P_DIFF=${P_DIFF:-0.5}; EXTRA=${EXTRA:-}; PY=${PY:-python}
export MASKGR_ATTENTION_IMPL=sdpa OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export USE_TF=0   # transformers is only used for small utilities; never load TensorFlow even if it is installed

L=$OUT/${D}_s$S
mkdir -p "$OUT"
if [ -e "$L" ]; then echo "$L already exists; remove it or use another out_root"; exit 1; fi

echo "[$(date)] train $L"
$PY tools/train.py --data "$D" --seed "$S" --steps "$STEPS" --p_diff "$P_DIFF" --out "$L" $EXTRA > "$L.log" 2>&1
grep -q '"done": true' "$L.log" || { echo "training did not finish, see $L.log"; exit 1; }
echo "[$(date)] evaluate"
$PY tools/evaluate.py --run "$L" > "${L}_eval.log" 2>&1
$PY scripts/select_w.py "$L"

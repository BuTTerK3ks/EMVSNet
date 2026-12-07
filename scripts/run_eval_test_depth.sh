#!/usr/bin/env bash
# Run eval_test_depth.py: evaluate checkpoint depth on test set (using training data path for ground truth).

set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
WORKDIR="${WORKSPACE:-$(cd -P "$SCRIPT_DIR/.." && pwd)}"
TRAINPATH="${TRAINPATH:-${DTU_TESTING:-${MVS_TRAINING:-/path/to/mvs_training}/dtu}}"

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$WORKDIR"
cd "$WORKDIR" || exit

python eval_test_depth.py \
    --dataset=dtu_yao \
    --trainpath="$TRAINPATH" \
    --testlist=lists/dtu_emvs/test.txt \
    --batch_size=1 \
    --inverse_depth=False \
    --origin_size=False \
    --max_h=512 \
    --max_w=640 \
    --image_scale=0.25 \
    --light_idx=3 \
    --view_num=7 \
    --numdepth=64 \
    --interval_scale=3.18 \
    --loadckpt=./checkpoints/best_model_64.ckpt \
    --both=False \
    --outdir=./test_eval_results \
    --evidential_method=der

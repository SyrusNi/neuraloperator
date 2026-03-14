#!/bin/bash
#SBATCH -J rotation_generalization_darcy
#SBATCH -p a800
#SBATCH -q unlimited_time
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH -t 4:00:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

set -euo pipefail

cd /remote-home1/zfhe/projects_nsd/neuraloperator

MODEL="${MODEL:-fno}"
TRAIN_ROTATIONS="${TRAIN_ROTATIONS:-0}"
EVAL_ROTATIONS="${EVAL_ROTATIONS:-0,1,2,3}"
RUN_DIR="./experiments/$(date +%m%d)-${SLURM_JOB_ID}-${MODEL}-rotation-generalization"
mkdir -p "$RUN_DIR"
cp scripts/rotation_generalization_darcy.sbatch "$RUN_DIR"/
exec > >(tee -a "$RUN_DIR/stdout.log") 2> >(tee -a "$RUN_DIR/stderr.log" >&2)

if [ -f "$HOME/.bashrc" ]; then
  source "$HOME/.bashrc"
fi

conda run -n neural python scripts/rotation_generalization_darcy.py \
  --run-dir "$RUN_DIR" \
  --model "$MODEL" \
  --data-root data/PDE \
  --train-resolution 16 \
  --test-resolutions 16 \
  --n-train 100 \
  --n-test 100 \
  --batch-size 16 \
  --test-batch-size 32 \
  --epochs 20 \
  --train-rotations "$TRAIN_ROTATIONS" \
  --eval-rotations "$EVAL_ROTATIONS" \
  --equivariance-test-samples 32

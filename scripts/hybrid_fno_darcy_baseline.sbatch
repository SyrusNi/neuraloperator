#!/bin/bash
#SBATCH -J hybrid_fno_darcy_baseline
#SBATCH -p a800
#SBATCH -q unlimited_time
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH -t 4:00:00
#SBATCH -o experiments/%j.out
#SBATCH -e experiments/%j.err

set -euo pipefail

cd /remote-home1/zfhe/projects_nsd/neuraloperator

RUN_DIR="./experiments/$(date +%m%d)-train-$SLURM_JOB_ID"
mkdir -p "$RUN_DIR"
cp scripts/hybrid_fno_darcy_baseline.sbatch "$RUN_DIR"/

if [ -f "$HOME/.bashrc" ]; then
  source "$HOME/.bashrc"
fi

conda run -n neural python scripts/hybrid_fno_darcy_baseline.py \
  --data-root data/PDE \
  --train-resolution 421 \
  --test-resolutions 421 \
  --n-train 1000 \
  --n-test 200 \
  --batch-size 512 \
  --test-batch-size 128 \
  --epochs 100 \
  --wandb \
  --wandb-project neuraloperator \
  --wandb-run-name hybrid_fno_darcy_baseline

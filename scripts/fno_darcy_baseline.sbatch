#!/bin/bash
#SBATCH -J fno_darcy_baseline
#SBATCH -p a800
#SBATCH -q unlimited_time
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH -t 12:00:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

set -euo pipefail

cd /remote-home1/zfhe/projects_nsd/neuraloperator

TRAIN_RESOLUTION="421"
TEST_RESOLUTIONS="421"
N_TRAIN="1000"
N_TEST="200"
BATCH_SIZE="64"
TEST_BATCH_SIZE="128"
EPOCHS="500"
JOB_TAG="fno-darcy-baseline-500ep-ntest200-bs64"

RUN_DIR="./experiments/$(date +%m%d)-${SLURM_JOB_ID}-${JOB_TAG}"
mkdir -p "$RUN_DIR"
cp scripts/fno_darcy_baseline.sbatch "$RUN_DIR"/
exec > >(tee -a "$RUN_DIR/stdout.log") 2> >(tee -a "$RUN_DIR/stderr.log" >&2)

if [ -f "$HOME/.bashrc" ]; then
  source "$HOME/.bashrc"
fi

cat > "$RUN_DIR/launch_config.txt" <<EOF
slurm_job_id=${SLURM_JOB_ID}
slurm_job_name=${SLURM_JOB_NAME}
slurm_job_node=${SLURMD_NODENAME:-unknown}
run_dir=${RUN_DIR}
train_resolution=${TRAIN_RESOLUTION}
test_resolutions=${TEST_RESOLUTIONS}
n_train=${N_TRAIN}
n_test=${N_TEST}
batch_size=${BATCH_SIZE}
test_batch_size=${TEST_BATCH_SIZE}
epochs=${EPOCHS}
job_tag=${JOB_TAG}
command=conda run -n neural python scripts/fno_darcy_baseline.py --run-dir ${RUN_DIR} --data-root data/PDE --train-resolution ${TRAIN_RESOLUTION} --test-resolutions ${TEST_RESOLUTIONS} --n-train ${N_TRAIN} --n-test ${N_TEST} --batch-size ${BATCH_SIZE} --test-batch-size ${TEST_BATCH_SIZE} --epochs ${EPOCHS}
EOF

conda run -n neural python scripts/fno_darcy_baseline.py \
  --run-dir "$RUN_DIR" \
  --data-root data/PDE \
  --train-resolution "$TRAIN_RESOLUTION" \
  --test-resolutions "$TEST_RESOLUTIONS" \
  --n-train "$N_TRAIN" \
  --n-test "$N_TEST" \
  --batch-size "$BATCH_SIZE" \
  --test-batch-size "$TEST_BATCH_SIZE" \
  --epochs "$EPOCHS"

#!/bin/bash
#SBATCH -J ns3d_so2_time
#SBATCH -p a800
#SBATCH -q unlimited_time
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH -t 24:00:00
#SBATCH -o /dev/null
#SBATCH -e /dev/null

set -euo pipefail

cd /remote-home1/zfhe/projects_nsd/neuraloperator

CONFIG_PATH="${CONFIG_PATH:-scripts/configs/navier_stokes_3d_so2_time_baseline.json}"
JOB_TAG="${JOB_TAG:-$(basename "${CONFIG_PATH}" .json)}"
RUN_DIR="${RUN_DIR:-./experiments/$(date +%m%d)-${SLURM_JOB_ID}-${JOB_TAG}}"

mkdir -p "$RUN_DIR"
cp scripts/navier_stokes_3d_so2_time_baseline.sbatch "$RUN_DIR"/
cp "$CONFIG_PATH" "$RUN_DIR"/
exec > >(tee -a "$RUN_DIR/stdout.log") 2> >(tee -a "$RUN_DIR/stderr.log" >&2)

if [ -f "$HOME/.bashrc" ]; then
  source "$HOME/.bashrc"
fi

cat > "$RUN_DIR/launch_config.txt" <<EOF
slurm_job_id=${SLURM_JOB_ID}
slurm_job_name=${SLURM_JOB_NAME}
slurm_job_node=${SLURMD_NODENAME:-unknown}
run_dir=${RUN_DIR}
config_path=${CONFIG_PATH}
job_tag=${JOB_TAG}
command=conda run -n neural python -m scripts.run_navier_stokes_3d_baseline --config ${CONFIG_PATH} --run-dir ${RUN_DIR}
EOF

conda run -n neural python -m scripts.run_navier_stokes_3d_baseline   --config "$CONFIG_PATH"   --run-dir "$RUN_DIR"

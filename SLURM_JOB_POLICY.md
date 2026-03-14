# Slurm Job Output Policy

## Purpose
This project stores each Slurm run under a directory named by:

- date
- Slurm job ID
- experiment label

```text
experiments/<mmdd>-<jobid>-<task>/
```

The goal is to keep everything for a single run in one place:
- the submitted sbatch script copy,
- training logs,
- metrics JSON,
- checkpoints,
- any other run artifacts.

## Directory Convention
For every newly submitted job, the run directory should be:

```text
experiments/$(date +%m%d)-$SLURM_JOB_ID-<task>/
```

Typical contents:
- `stdout.log`
- `stderr.log`
- a copy of the submitted `*.sbatch` script
- model checkpoints
- `metrics.json`

## Logging Convention
Inside the sbatch script, stdout and stderr are redirected into the job directory:

```bash
exec > >(tee -a "$RUN_DIR/stdout.log") 2> >(tee -a "$RUN_DIR/stderr.log" >&2)
```

This means:
- standard output is appended to `stdout.log`
- standard error is appended to `stderr.log`
- logs stay inside the job-specific directory

## Why `#SBATCH -o /dev/null` and `#SBATCH -e /dev/null` are used
Slurm normally creates default log files such as:

```text
experiments/<jobid>.out
experiments/<jobid>.err
```

To avoid splitting logs across two locations, the sbatch scripts set:

```bash
#SBATCH -o /dev/null
#SBATCH -e /dev/null
```

This disables the default Slurm `.out` and `.err` files.

As a result:
- Slurm does not keep separate `experiments/<jobid>.out`
- Slurm does not keep separate `experiments/<jobid>.err`
- the only retained logs are the ones explicitly written to:
  - `experiments/<mmdd>-<jobid>-<task>/stdout.log`
  - `experiments/<mmdd>-<jobid>-<task>/stderr.log`

## Important Note
This policy only affects newly submitted jobs.

Jobs submitted before this change may still have:
- `experiments/<jobid>.out`
- `experiments/<jobid>.err`

Those older jobs will not be rewritten automatically.

## Recommended Practice
- Always pass `--run-dir "$RUN_DIR"` from the sbatch script to the Python entry point.
- Always copy the submitted sbatch script into the run directory.
- Keep all experiment artifacts inside `experiments/<mmdd>-<jobid>-<task>/`.
- Use stable, readable task labels such as `fno-darcy-baseline`, `so2fno-darcy-baseline`, or `check-gpu`.

## Node Selection
Not all GPU nodes are equally usable in practice. A node can be present in the `a800` partition and still have a broken CUDA runtime from inside the conda environment.

Current operational rule:
- prefer nodes that pass a direct CUDA smoke test with the target conda environment,
- do not assume that any node in the partition is healthy just because it advertises GPUs.

Example workflow:
1. inspect candidate nodes with `sinfo -p a800 -N`
2. run a minimal `torch.cuda.is_available()` check on a candidate node with `srun -w <node> ...`
3. pin important jobs to a known-good node if needed using `sbatch -w <node> ...`

Observed in this session:
- `slurmd-1`: CUDA check passed
- `slurmd-9`: CUDA initialization failed inside the `neural` environment
- therefore baseline jobs were resubmitted away from `slurmd-9`

## Summary
The rule is simple:

1. One Slurm job maps to one directory.
2. That directory is `experiments/<mmdd>-<jobid>-<task>/`.
3. All logs and artifacts for that job should live there.
4. Default Slurm `.out` and `.err` files are intentionally disabled by redirecting them to `/dev/null`.

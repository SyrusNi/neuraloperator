# SO(2) Hybrid Improvement Progress

## 1. Current Idea

The current direction is no longer to let the SO(2) branch dominate the model.  
Instead, the model is designed as:

- `FNO` as the main backbone
- `SO(2)` as a conservative residual correction branch
- a learnable gate to control how much the SO(2) branch contributes

The motivation is:

- `darcy_128` is not a strictly rotation-equivariant task
- a strong SO(2) inductive bias can easily hurt performance because of square boundaries and Cartesian sampling
- SO(2) is more suitable as a shallow structural prior than as the main representation mechanism

So the practical hypothesis is:

> `FNO backbone + shallow gated SO(2) correction` is more suitable for `darcy_128` than deeper SO(2) injection.


## 2. Implemented Model Change

`HybridFNO` has been modified to use a gated residual SO(2) branch:

\[
x_{l+1} = FNO_l(x_l) + \alpha_l \cdot SO2_l(x_l)
\]

where:

- `FNO_l(x_l)` is the main update
- `SO2_l(x_l)` is the SO(2) residual branch output
- `\alpha_l` is a learnable gate
- `so2_gate_init = 0.0` makes the model start close to pure FNO

This means the SO(2) branch is now used in a controlled and conservative way.


## 3. Completed Experiments

### 3.1 Baseline: FNO 128

- Config: [darcy_fno_128.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\scripts\configs\darcy_fno_128.json)
- Result: [metrics.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0403-47760-darcy_fno_128\metrics.json)

Main metrics:

- `128_h1 = 0.112748`
- `128_l2 = 0.037069`
- `n_params = 671113`


### 3.2 Hybrid Gated, `so2_layers = 2`

- Config: [darcy_hybrid_128_gated.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\scripts\configs\darcy_hybrid_128_gated.json)
- Result: [metrics.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\darcy_hybrid_128_gated_formal_20260403\metrics.json)

Main metrics:

- `128_h1 = 0.114705`
- `128_l2 = 0.039416`
- `n_params = 802611`

Comparison to baseline:

- worse than baseline on both `H1` and `L2`
- more parameters
- slower training

Interpretation:

- injecting SO(2) too deeply is harmful on `darcy_128`


### 3.3 Hybrid Gated, `so2_layers = 1`

- Config: [darcy_gatedhybrid_l1.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\scripts\configs\darcy_gatedhybrid_l1.json)
- Result: [metrics.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\darcy_hybrid_128_gated_l1_formal_20260403_r3\metrics.json)

Main metrics:

- `128_h1 = 0.110508`
- `128_l2 = 0.036338`
- `n_params = 736862`

Comparison to baseline:

- `H1` improved by about `1.99%`
- `L2` improved by about `1.97%`

Interpretation:

- a shallow SO(2) correction is useful
- this is currently the best completed formal result


### 3.4 Re-run of `so2_layers = 1` with Log Only

- Run directory: [0404-26756-darcy_hybrid_128_gated_l1](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0404-26756-darcy_hybrid_128_gated_l1)
- Logs:
  - [out.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0404-26756-darcy_hybrid_128_gated_l1\out.log)
  - [err.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0404-26756-darcy_hybrid_128_gated_l1\err.log)

Status:

- training log exists
- `metrics.json` is missing
- this run should not be treated as an official recorded result

From the log:

- last printed evaluation is approximately `128_h1 = 0.1146`, `128_l2 = 0.0380`
- best logged `H1` is approximately `0.1067`
- best logged `L2` is approximately `0.0363`

Important note:

- because there is no final `metrics.json` or formal best-checkpoint record, this run is useful only as a reference, not as a final reported experiment


## 4. Current Conclusion

At the current stage, the conclusion is clear:

1. `FNO` remains a strong baseline on `darcy_128`
2. the new gated hybrid structure is a valid direction
3. `so2_layers = 2` is too aggressive
4. `so2_layers = 1` is currently the best formal improvement

So the main takeaway is:

> The SO(2) branch should be shallow, gated, and conservative.


## 5. What Has Not Been Done Yet

The following follow-up experiments are still missing:

- scan `m_max / n_radial`
- compare `radial_mixing`
- run a clean formal `SO2FNO` result on `darcy_128`
- multi-seed verification
- hyperparameter tuning after fixing the architecture


## 6. Remote 421 Environment Status

The remote environment has now been configured to run the `421` experiments directly on the remote machine.

Current status:

- remote local repo mirror is used at `D:\4\neuraloperator`
- data root for `421` experiments now comes from the training parser default: `D:/4/data/PDE/darcy`
- the remote Conda environment is available locally, so training no longer depends on launching Python from `\\tsclient\...`

Important operational conclusion:

- running training directly from `\\tsclient\...` caused multiple issues:
  - slow I/O
  - UNC path problems in `cmd.exe` / `conda activate`
  - PowerShell execution-policy friction for `.ps1`
- the stable workflow is now:
  1. sync code from the mapped local repo to `D:\4\neuraloperator`
  2. launch training from the remote local copy

Recommended sync command:

```powershell
robocopy "\\tsclient\C\Users\nishe\.codex\worktrees\9325\neuraloperator" "D:\4\neuraloperator" /MIR /FFT /R:2 /W:1 /XD .git .pytest_cache experiments __pycache__ /XF *.pyc
```


## 7. Updated Launch Method

To avoid PowerShell script restrictions and UNC-path issues, a Python launcher has been added:

- launcher: `scripts/launch_darcy.py`
- training entrypoint: `scripts/train_darcy_from_json.py`

Current behavior:

- `launch_darcy.py` creates a run directory under `experiments/`
- it starts training in the background
- it writes `out.log` and `err.log`
- it prints:
  - `child_pid`
  - `run_dir`
  - `out_log`
  - `err_log`

The Darcy training script now also supports:

- `--device`, default `0`
- `--data-root`, default `D:/4/data/PDE/darcy`
- `--seed`, optional
- `--ckpt-dir`, optional best-checkpoint directory

Seed behavior:

- `--seed` overrides the config value when provided
- if `--seed` is omitted, the training entrypoint also accepts optional `seed` or `train.seed` from JSON
- the launcher appends `-s{seed}` to the run directory name when a seed is provided

Checkpoint behavior:

- if `--ckpt-dir` is provided, the training script saves the best `421_l2` checkpoint
- when `scripts/launch_darcy.py` is called with bare `--ckpt-dir`, the checkpoint is saved into the current run directory under `experiments/`
- the saved files are `best_model_*`, which can be used later for same-checkpoint comparison and visualization

Recommended commands on the remote machine:

Foreground:

```powershell
python scripts\train_darcy_from_json.py --config scripts/configs/darcy_fno_baseline.json --device 0 --seed 0
```

Background:

```powershell
python scripts\launch_darcy.py --config-path scripts/configs/darcy_fno_baseline.json --device 0 --seed 0
```

For the hybrid gated `l1` run:

```powershell
python scripts\launch_darcy.py --config-path scripts/configs/darcy_gatedhybrid_l1.json --device 0 --seed 0
```

For the matched-parameter hybrid run with best-checkpoint saving:

```powershell
python scripts\launch_darcy.py --config-path scripts/configs/darcy_gatedhybrid_l1_matched.json --device 0 --seed 0 --ckpt-dir
```


## 8. Current 421 Log Results

The `421` validation runs launched from the remote local workspace have now completed.

Important recording note:

- the conclusions below are based on logged best evaluations
- several runs still do not have a formal `metrics.json`
- for the current discussion, `best` from the log is treated as the reported result

### 8.1 FNO Baseline on `421`

- Config: `scripts/configs/darcy_fno_baseline.json`
- Run directory: [0405-54732-darcy_fno_baseline](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-54732-darcy_fno_baseline)
- Logs:
  - [out.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-54732-darcy_fno_baseline\out.log)
  - [err.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-54732-darcy_fno_baseline\err.log)
- `n_params = 671113`

From the log:

- best logged `421_h1 = 0.0111` at epoch `242`
- best logged `421_l2 = 0.0026` at epoch `290`
- average epoch time is approximately `15.75s`

### 8.2 Hybrid Gated `l1` on `421`, Initial Reference Run

- Config: `scripts/configs/darcy_gatedhybrid_l1.json`
- Run directory: [0405-52328-darcy_hybrid_128_gated_l1](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-52328-darcy_hybrid_128_gated_l1)
- Logs:
  - [out.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-52328-darcy_hybrid_128_gated_l1\out.log)
  - [err.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-52328-darcy_hybrid_128_gated_l1\err.log)
- Effective setting:
  - `train_resolution = 421`
  - `test_resolutions = 421`
  - data root comes from parser default `D:/4/data/PDE/darcy`
  - `so2_layers = 1`
  - `m_max = 12`
  - `n_radial = 8`
  - `gate_init = 0.0`
- `n_params = 736862`

From the log:

- best logged `421_h1 = 0.0109` at epoch `264`
- best logged `421_l2 = 0.0023` at epoch `297`
- average epoch time is approximately `18.48s`

Relative to the `421` FNO baseline best result:

- `H1` improves by about `1.8%`
- `L2` improves by about `11.5%`

### 8.3 Hybrid Gated `l1` on `421`, `seed = 0`

- Config: `scripts/configs/darcy_gatedhybrid_l1.json`
- Run directory: [0405-43400-darcy_gatedhybrid_l1-s0](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-43400-darcy_gatedhybrid_l1-s0)
- Logs:
  - [out.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-43400-darcy_gatedhybrid_l1-s0\out.log)
  - [err.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-43400-darcy_gatedhybrid_l1-s0\err.log)
- `seed = 0`
- `n_params = 736862`

From the log:

- best logged `421_h1 = 0.0106` at epoch `296`
- best logged `421_l2 = 0.0023` at epoch `245`
- average epoch time is approximately `17.88s`

Relative to the `421` FNO baseline best result:

- `H1` improves by about `4.5%`
- `L2` improves by about `11.5%`

### 8.4 Hybrid Gated `l1` on `421`, `seed = 42`

- Config: `scripts/configs/darcy_gatedhybrid_l1.json`
- Run directory: [0405-40804-darcy_gatedhybrid_l1](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-40804-darcy_gatedhybrid_l1)
- Logs:
  - [out.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-40804-darcy_gatedhybrid_l1\out.log)
  - [err.log](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0405-40804-darcy_gatedhybrid_l1\err.log)
- `seed = 42`
- `n_params = 736862`

From the log:

- best logged `421_h1 = 0.0104` at epoch `295`
- best logged `421_l2 = 0.0020` at epoch `284`
- average epoch time is approximately `18.52s`

Relative to the `421` FNO baseline best result:

- `H1` improves by about `6.3%`
- `L2` improves by about `23.1%`

### 8.5 Matched Hybrid on `421`, `seed = 0`

- Baseline config: `scripts/configs/darcy_fno_baseline.json`
- Baseline run directory: [0411-32720-darcy_fno_baseline-s0](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0411-32720-darcy_fno_baseline-s0)
- Hybrid config: `scripts/configs/darcy_gatedhybrid_l1_matched.json`
- Hybrid run directory: [0410-10528-darcy_gatedhybrid_l1_matched-s0](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0410-10528-darcy_gatedhybrid_l1_matched-s0)
- Parameter counts:
  - baseline `n_params = 671113`
  - matched hybrid `n_params = 676883`

From the logs:

- baseline best logged `421_h1 = 0.0106` at epoch `289`
- baseline best logged `421_l2 = 0.0026` at epoch `296`
- matched hybrid best logged `421_h1 = 0.0107` at epoch `277`
- matched hybrid best logged `421_l2 = 0.0020` at epoch `277`

Relative to the same-seed `s0` baseline:

- `L2` improves by about `23.1%`
- `H1` is essentially flat but slightly worse by about `0.9%`
- parameter count increases by only about `0.86%`

Interpretation:

- the matched hybrid keeps the strong `L2` gain even when compared against a same-seed baseline
- the improvement is therefore not just a loose comparison against an older reference run
- however, the current gain is more clearly an `L2` gain than an `H1` gain

### 8.6 Best-Checkpoint Visualization and Gate Diagnostics

Using the saved best checkpoints from the same-seed `s0` runs, a direct prediction comparison was generated:

- summary: [summary.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0410-10528-darcy_gatedhybrid_l1_matched-s0\comparison_vs_0411-32720\summary.json)
- sample `0`: [sample0_idx0.png](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0410-10528-darcy_gatedhybrid_l1_matched-s0\comparison_vs_0411-32720\sample0_idx0.png)
- largest hybrid gain: [best_hybrid_gain_idx23.png](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0410-10528-darcy_gatedhybrid_l1_matched-s0\comparison_vs_0411-32720\best_hybrid_gain_idx23.png)
- largest hybrid regression: [worst_hybrid_gain_idx63.png](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0410-10528-darcy_gatedhybrid_l1_matched-s0\comparison_vs_0411-32720\worst_hybrid_gain_idx63.png)

From the checkpoint comparison:

- baseline mean relative `L2 = 0.0025853`
- matched hybrid mean relative `L2 = 0.0020265`
- mean relative `L2` improves by about `21.6%`
- baseline best per-sample relative `L2 = 0.0009860`
- matched hybrid best per-sample relative `L2 = 0.0008034`

Current learned gate value from the saved best hybrid checkpoint:

- `so2_gates[0] = -0.139675`

Diagnostic interpretation:

- the gate is no longer near zero, so the SO(2) branch is actively used
- the learned gate is negative, meaning the useful correction direction is opposite to the raw SO(2) residual as parameterized
- the hybrid helps many samples strongly, but there are still individual regressions
- the current mechanism should therefore be viewed as a useful but not uniformly safe correction branch

### 8.7 Best Current 421 Summary

Using logged `best` values as the result:

- `FNO baseline` best result is `421_h1 = 0.0111`, `421_l2 = 0.0026`
- `Hybrid gated l1` has now beaten that result in multiple runs
- the stronger same-seed evidence now comes from the matched `s0` comparison
- current best observed hybrid `L2` remains `421_l2 = 0.0020`
- current best observed `H1` is still from the earlier `seed = 42` run:
  - `421_h1 = 0.0104`

Current interpretation:

- the shallow gated SO(2) correction is not merely marginally useful on `421`
- under best-checkpoint comparison, it can provide a clearly better `L2` result than the FNO baseline
- the matched `s0` experiment shows that this gain survives a same-seed comparison with nearly matched parameter count
- the remaining open question is whether `H1` also improves consistently, or whether the present architecture is mainly an `L2` improvement
- the current `421` evidence still supports keeping `so2_layers = 1` and focusing next on seed validation and conservative mode tuning

### 8.8 Optuna Candidate on `421`, `seed = 0`

An Optuna-selected candidate was also trained and compared against both the current matched hybrid and the baseline:

- Optuna config: `scripts/configs/darcy_gatedhybrid_l1_optuna_candidate.json`
- Optuna run directory: [0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0)
- Current matched reference: [0414-4172-darcy_gatedhybrid_l1_matched-s0](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0414-4172-darcy_gatedhybrid_l1_matched-s0)
- Baseline reference: [0412-12232-darcy_fno_baseline-s0](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0412-12232-darcy_fno_baseline-s0)

Configuration and parameter differences:

- matched hybrid: `hidden_channels = 23`, `m_max = 12`, `n_radial = 8`, `gate_init = 0.0`
- optuna candidate: `hidden_channels = 23`, `m_max = 8`, `n_radial = 6`, `gate_init = -0.2`
- parameter counts:
  - baseline `n_params = 671113`
  - matched hybrid `n_params = 676883`
  - optuna candidate `n_params = 649375`

Relative parameter change:

- optuna candidate vs matched hybrid: `-27508` parameters, about `-4.1%`
- optuna candidate vs baseline: `-21738` parameters, about `-3.2%`

From the training logs:

- optuna candidate best logged `421_h1 = 0.0106` at epoch `280`
- optuna candidate best logged `421_l2 = 0.0021` at epoch `275`
- current matched hybrid best logged `421_h1 = 0.0108` at epoch `270`
- current matched hybrid best logged `421_l2 = 0.0020` at epoch `296`

Checkpoint-level comparisons using saved best weights:

- versus the current matched hybrid:
  - summary: [summary.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0\comparison_vs_0414-4172\summary.json)
  - output directory: [comparison_vs_0414-4172](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0\comparison_vs_0414-4172)
  - matched hybrid mean relative `L2 = 0.0020461`
  - optuna candidate mean relative `L2 = 0.0021038`
  - optuna candidate is worse than the current matched hybrid by about `2.8%` on mean relative `L2`
- versus the baseline:
  - summary: [summary.json](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0\comparison_vs_0412-12232\summary.json)
  - output directory: [comparison_vs_0412-12232](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0\comparison_vs_0412-12232)
  - baseline mean relative `L2 = 0.0025748`
  - optuna candidate mean relative `L2 = 0.0021038`
  - optuna candidate improves over baseline by about `18.3%` on mean relative `L2`

Learned gate values:

- current matched hybrid: `so2_gates[0] = -0.109059`
- optuna candidate: `so2_gates[0] = -0.290342`

Summary plots:

- three-way summary with metrics and parameter counts: [comparison_summary_s0_with_params.png](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0\comparison_summary_s0_with_params.png)
- earlier summary plot: [comparison_summary_s0.png](C:\Users\nishe\.codex\worktrees\9325\neuraloperator\experiments\0418-7356-darcy_gatedhybrid_l1_matched_optuna_candidate-s0\comparison_summary_s0.png)

Interpretation:

- the Optuna candidate is a real improvement over the FNO baseline
- however, it does not beat the current matched hybrid on the main checkpoint-level `L2` comparison
- its main advantage is efficiency: it uses fewer parameters while retaining most of the matched hybrid's gain
- the much more negative learned gate suggests a more aggressive use of the SO(2) branch, which likely explains why it helps strongly on some samples but over-corrects on others
- the current best practical choice remains the matched hybrid if absolute `L2` is the goal
- the Optuna candidate is a reasonable smaller model if a mild parameter reduction is worth a small loss in `L2`


## 9. Recommended Next Step

The next most reasonable step is:

1. keep `so2_layers = 1`
2. keep the gated residual structure unchanged
3. use the matched config to run a clean multi-seed comparison on `421`
4. only after multi-seed validation, scan a small set of conservative SO(2) mode settings

Recommended seed-validation protocol:

- run both `darcy_fno_baseline` and `darcy_gatedhybrid_l1_matched` with seeds such as `0, 1, 2, 42`
- ensure every run saves `metrics.json` and a best checkpoint
- compare mean and standard deviation for both `H1` and `L2`
- also record checkpoint-level diagnostics such as mean relative `L2` and learned `so2_gates`

Suggested launch examples:

```powershell
python scripts\launch_darcy.py --config-path scripts/configs/darcy_fno_baseline.json --device 0 --seed 0
python scripts\launch_darcy.py --config-path scripts/configs/darcy_fno_baseline.json --device 0 --seed 1
python scripts\launch_darcy.py --config-path scripts/configs/darcy_fno_baseline.json --device 0 --seed 2
python scripts\launch_darcy.py --config-path scripts/configs/darcy_fno_baseline.json --device 0 --seed 42

python scripts\launch_darcy.py --config-path scripts/configs/darcy_gatedhybrid_l1_matched.json --device 0 --seed 0 --ckpt-dir
python scripts\launch_darcy.py --config-path scripts/configs/darcy_gatedhybrid_l1_matched.json --device 0 --seed 1 --ckpt-dir
python scripts\launch_darcy.py --config-path scripts/configs/darcy_gatedhybrid_l1_matched.json --device 0 --seed 2 --ckpt-dir
python scripts\launch_darcy.py --config-path scripts/configs/darcy_gatedhybrid_l1_matched.json --device 0 --seed 42 --ckpt-dir
```

Suggested candidates:

- `(m_max, n_radial) = (8, 8)`
- `(m_max, n_radial) = (12, 8)`
- `(m_max, n_radial) = (12, 12)`

The immediate goal is first to answer:

> Does the matched `421` hybrid gain remain after seed variation, especially on `L2`, while avoiding a real `H1` regression?

After that, the mode scan should answer:

> Is the remaining gap controlled mainly by SO(2) mode selection rather than by the hybrid structure itself?

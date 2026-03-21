# SO(2) Equivariant Neural Operator on Rectangular Grids

## Goal
Build and evaluate an approximately SO(2)-equivariant neural operator on rectangular grids, then determine whether the equivariant structure improves generalization enough to justify its extra complexity relative to standard FNO.

## Current Design
- Angular basis: `e^{i m theta}`.
- Radial basis: Fourier-Bessel by default.
- Projection/reconstruction: discrete summation on the rectangular grid.
- Linear operator: block diagonal in `m`; no cross-`m` mixing.
- Nonlinearity: spatial pointwise nonlinearity after reconstruction.
- Equivariance is approximate because the domain is rectangular and sampling is discrete.

## Implementation Status
- Core SO(2) layer is implemented in `neuralop/layers/so2_equivariant.py`.
- Pure SO2 model wrapper is implemented in `neuralop/models/so2fno.py`.
- Layer-wise mixed model is implemented in `neuralop/models/hybrid_fno.py`.
- Unified Darcy baseline CLI is implemented in `scripts/run_darcy_baseline.py`.
- Model and hyperparameter presets for the three baseline families live in:
  - `scripts/configs/darcy_fno_baseline.json`
  - `scripts/configs/darcy_so2fno_baseline.json`
  - `scripts/configs/darcy_hybrid_baseline.json`
- Shared baseline runner and logging path are implemented in `scripts/darcy_baseline_common.py`.
- Rotation generalization experiment is implemented in `scripts/rotation_generalization_darcy.py`.
- Result aggregation is implemented in `scripts/summarize_experiments.py`.
- Slurm monitoring and run-directory policy are documented in:
  - `scripts/monitor_slurm_jobs.sh`
  - `SLURM_JOB_POLICY.md`

## Earlier Small-Scale Evidence
Before the formal 421 baseline was ready, the most informative completed comparison was a small Darcy setting:
- Data: `data/PDE/darcy_train_16.pt`, `darcy_test_16.pt`, `darcy_test_32.pt`
- Train/test setup: `n_train=100`, `n_tests=[100, 50]`, `train_resolution=16`, `test_resolutions=[16, 32]`
- Training: 20 epochs, `AdamW(lr=8e-3, weight_decay=1e-4)`, cosine schedule, seed 0
- SO2 schedule: increase `m_max`, keep `n_radial=8`
- FNO schedule: increase square Fourier modes uniformly

Results:
- SO2FNO: `16_h1=0.5406`, `16_l2=0.3098`, `32_h1=0.6702`, `32_l2=0.3091`
- FNO: `16_h1=0.4215`, `16_l2=0.3125`, `32_h1=0.5348`, `32_l2=0.3168`
- HybridFNO: `16_h1=0.5183`, `16_l2=0.2960`, `32_h1=0.6573`, `32_l2=0.2928`

Current interpretation:
- Pure FNO is still best on `H1`.
- HybridFNO currently gives the best `L2`, but not the best `H1`.
- Small-grid Darcy is enough for debugging and trend detection, but not enough to justify a model claim.

## Formal Darcy 421 Baseline: Completed Results
The first matched `421 -> 421` baseline has now been completed for all three models.

Baseline setting in words:
- all three models are trained directly on Darcy at resolution `421` and evaluated on the same resolution,
- the training set contains `1000` samples and the test set contains `200` samples,
- training uses batch size `64`, test batch size `128`, and runs for `100` epochs in the first formal comparison,
- optimization uses `AdamW` with learning rate `1e-3`, no weight decay, and a step schedule with decay factor `0.5` every `100` epochs,
- outputs are written to structured run directories under `experiments/`, with checkpoint, metrics JSON, timing, device information, and launch configuration.

Completed run directories:
- `0314-73404-fno-darcy-baseline`
- `0314-73405-hybrid-fno-darcy-baseline`
- `0314-73399-so2fno-darcy-baseline`

Final metrics:
- `FNO`: `421_rel_l2=0.000222`, `421_h1=0.141489`, params `701,793`, total time `2314s`
- `HybridFNO`: `421_rel_l2=0.000134`, `421_h1=0.159066`, params `2,717,025`, total time `2369s`
- `SO2FNO`: `421_rel_l2=0.000611`, `421_h1=0.338945`, params `4,732,257`, total time `2451s`

Interpretation:
- `FNO` remains the best model on `H1`.
- `HybridFNO` is best on relative `L2`.
- pure `SO2FNO` is clearly behind on both accuracy metrics in this first formal baseline.
- `SO2FNO` also uses the most parameters and is the slowest of the three.

Current conclusion:
- the current evidence does not support pure `SO2FNO` as the strongest mainline model for standard Darcy prediction,
- while `HybridFNO` remains the most plausible compromise if the SO(2) structure is to be retained.
- for standard Darcy evaluation, `H1` is currently the most informative primary metric because it still separates the models clearly.
- relative `L2` should be kept, but only as a secondary sanity-check metric; in the current regime it is already very small and has limited discriminative value.

## Important Repo Notes
- `models/`, `data/`, and `experiments/` are symlinks to `..`.
- Save paths should therefore be treated as shared external locations, not purely local directories.
- `models_local/` exists in this repo and can be used for workspace-local temporary outputs if needed.

## Decision on Baselines
The hybrid baseline preset should not replace the pure SO2 baseline preset for reporting.

Reason:
- HybridFNO is a different model class. Its results cannot isolate the effect of pure SO(2) equivariance.
- A clean comparison needs three separate baselines: `FNO`, `SO2FNO`, and `HybridFNO`.
- The hybrid script can be reused as implementation infrastructure if it is generalized into a unified CLI, but it should not be the only SO2 entry point.

Practical note:
- If `so2_layers == n_layers`, `HybridFNO` is close to a pure-SO2 configuration in architecture, but it is still the wrong experiment interface for baseline reporting because the script semantics and hyperparameters remain hybrid-oriented.

## What Not to Prioritize Now
The following directions are explicitly deprioritized until the core comparison protocol is stable:
- New basis families such as Zernike, Laguerre-Gaussian, or RBF
- Boundary-condition sensitivity studies
- Coefficient-space gated nonlinearities
- PINO-style PDE-loss experiments
- Broad optimizer hunting beyond a small stability sweep

These are not forbidden forever. They are just lower value than establishing whether SO2 helps under a fair and reproducible benchmark.

## Main Bottleneck
The main bottleneck is no longer basic experiment infrastructure.

The following pieces are now in place:
- a shared Darcy baseline runner,
- separate baseline CLIs for `FNO`, `SO2FNO`, and `HybridFNO`,
- structured saving under `experiments/`,
- metrics JSON, checkpoint, timing, device information, and launch configuration recording.

What remains missing is stronger evidence:
- longer-horizon baseline reproduction for direct sanity checking,
- more conclusive rotation-generalization experiments,
- targeted ablations for why pure `SO2FNO` still underperforms on `H1`,
- and minimal regression tests around the SO2 path.

## Why Rotation Generalization Matters
The most important claim behind the SO(2) design is not just that the layer is structured differently from FNO, but that the structure improves behavior under rotated inputs.

This needs to be validated at two different levels:
- prediction generalization under unseen rotations,
- and equivariance consistency under rotated inputs.

These are related, but they are not the same test.

### Prediction Generalization
Prediction generalization asks:

If the model is trained on only part of the rotation distribution, does it still predict accurately on rotations it did not see during training?

Planned protocol:
- train on a restricted rotation set, e.g. only `0°`,
- evaluate separately on `0°`, `90°`, `180°`, `270°`,
- report `rel_l2` and `H1` for each rotation.

Why this matters:
- a standard FNO may fit the canonical orientation well but degrade on unseen orientations,
- an SO(2)-biased model should ideally degrade less,
- this directly tests whether the equivariant inductive bias improves out-of-distribution generalization.

How to interpret results:
- compare absolute errors on each rotation,
- compare the gap between seen and unseen rotations,
- compare how much performance drops when moving from `rot0` to `rot1/rot2/rot3`.

The most useful derived summary is:
- seen-rotation error,
- unseen-rotation mean error,
- and unseen-minus-seen generalization gap.

### Equivariance Validation
Equivariance validation asks:

Does the model behave consistently under input rotation, i.e. is `f(Rx)` close to `R f(x)`?

Planned metric:
- `||R f(x) - f(Rx)|| / ||f(Rx)||`

Why this matters:
- low equivariance error shows that the implementation preserves the intended symmetry well,
- but low equivariance error alone is not enough, because a model can be symmetry-consistent and still predict badly.

Therefore both tests are required:
- prediction generalization tells us whether the model solves the task well on unseen rotations,
- equivariance validation tells us whether the model actually behaves like a rotation-equivariant operator.

### Why This Is Still Necessary Even for an Equivariant Model
If the model, data, domain, and discretization were all exactly SO(2)-equivariant, rotation generalization would be almost guaranteed by construction.

That is not the current setting:
- the domain is rectangular rather than rotationally symmetric,
- the basis is sampled on a discrete grid,
- orthogonality is only approximate,
- the implemented SO(2) behavior is approximate rather than mathematically exact.

So the experiment is still necessary.

It answers the real engineering question:
- whether approximate SO(2) structure produces measurable gains on the actual task,
- and whether those gains appear in prediction quality, not only in formal symmetry metrics.

## Next Experiment Plan

### Priority 0: Unify the experiment interface
Build one reproducible experiment entry point, or at minimum align the existing baseline scripts so they all:
- accept the same dataset, training, logging, and save arguments,
- save `config + metrics.json + checkpoint + timing + device info`,
- write outputs into a run directory under `experiments/`,
- support `FNO`, `SO2FNO`, and `HybridFNO` without changing evaluation logic.

This is the first step because every later conclusion depends on it.

### Priority 1: Full Darcy 421 baseline
Run the first serious comparison on Darcy 421 with matched training protocol:
- Models: `FNO`, `SO2FNO`, `HybridFNO`
- Primary setting: train at 421, test at 421
- Sample-efficiency sweep: `n_train in {100, 500, 1000}`
- Fixed seeds: at least 3 seeds if compute allows; otherwise start with seed 0 and expand later
- Primary metrics: relative `L2`, `H1`, parameter count, wall-clock time, peak memory

Goal:
- determine whether SO2 or Hybrid gives a repeatable gain under a realistic training setup,
- and whether any gain survives beyond the tiny `16 -> 32` debugging regime.

### Priority 2: Rotation generalization experiment
This is the experiment most likely to justify the SO2 design.

Protocol:
- train on a restricted set of rotations or on canonical orientation only,
- test on unseen rotations,
- compare `FNO`, `SO2FNO`, and `HybridFNO`,
- report both prediction error and equivariance error.

Suggested metrics:
- prediction `L2`
- prediction `H1`
- equivariance error `||R f(x) - f(Rx)|| / ||f(Rx)||`

If SO2 does not improve this experiment, the motivation for the model becomes much weaker.

First pilot configuration:
- models: `FNO`, `SO2FNO`, `HybridFNO`
- train rotations: `0°` only
- eval rotations: `0°`, `90°`, `180°`, `270°`
- first scale: Darcy `16 -> 16`
- first purpose: verify signal before scaling to more expensive settings

If the pilot shows a clear trend, the next extension should be:
- same protocol at larger sample counts,
- then larger resolution,
- then possibly continuous-angle evaluation with interpolation.

### First Rotation Pilot: Result and Interpretation
Status:
- completed for `FNO`, `SO2FNO`, `HybridFNO`
- protocol: train on `0°` only, evaluate on `0°`, `90°`, `180°`, `270°`
- scale: Darcy `16 -> 16`, `n_train=100`, `n_test=100`, 20 epochs

Condensed result:
- all three models degrade on unseen rotations,
- `SO2FNO` has the lowest equivariance error,
- `SO2FNO` also has the smallest `H1` degradation from seen to unseen rotations,
- but the predictive advantage over `FNO` is still small in this pilot,
- `HybridFNO` does not show a clear advantage in this first rotation test.

Representative final summary:
- `FNO`: `rot0_rel_l2=0.00730`, unseen mean `rel_l2=0.01229`, `rel_l2_gap=0.00499`, `rot0_h1=0.3683`, unseen mean `h1=0.6210`, `h1_gap=0.2527`, `eq_mean=0.2868`
- `HybridFNO`: `rot0_rel_l2=0.00720`, unseen mean `rel_l2=0.01270`, `rel_l2_gap=0.00549`, `rot0_h1=0.3568`, unseen mean `h1=0.6278`, `h1_gap=0.2710`, `eq_mean=0.2854`
- `SO2FNO`: `rot0_rel_l2=0.00716`, unseen mean `rel_l2=0.01221`, `rel_l2_gap=0.00505`, `rot0_h1=0.3810`, unseen mean `h1=0.6242`, `h1_gap=0.2431`, `eq_mean=0.2766`

Interpretation:
- this pilot provides a weak but real positive signal for the SO(2) direction,
- the SO(2) model is more symmetry-consistent and slightly more stable under rotation shift,
- but it does not yet dominate `FNO` in predictive metrics strongly enough to claim a clear win,
- therefore the correct next step is not to stop, but to repeat this experiment at a stronger setting rather than over-interpreting the small pilot.

Current takeaway:
- SO(2) structure appears to improve equivariance quality,
- possible generalization benefit exists,
- stronger evidence still requires larger or more realistic experiments.

## Longer-Horizon FNO Check: Completed
A longer FNO-only run has been completed to check whether the direct `421 -> 421` baseline is stable under a longer training horizon.

Run directory:
- `0314-73409-fno-darcy-baseline-500ep-ntest200-bs64`

Configuration:
- train resolution `421`, test resolution `421`
- `n_train=1000`, `n_test=200`
- batch size `64`, test batch size `128`
- `500` epochs
- same optimizer family and general baseline pipeline as the shorter FNO run

Final result:
- `FNO`: `421_rel_l2=5.70e-05`, `421_h1=0.09908`

Interpretation:
- extending FNO training further improves both `rel_l2` and `H1`,
- this confirms that the direct `421 -> 421` baseline is stable under longer training,
- but the resulting `rel_l2` is now so small that it becomes hard to use as a main comparison signal,
- this reinforces the decision to treat `H1` as the main baseline metric and `rel_l2` as auxiliary.

Practical conclusion:
- there is little value in spending more time aligning the project to older FNO code or older paper implementations,
- the current codebase should be treated as its own experimental platform,
- and the next experiments should be optimized for discriminative metrics rather than historical reproduction.

## Equal-Parameter 16x16 / 500 Epoch Darcy Baseline: Completed
A new baseline round has been completed after two implementation changes:
- the SO2 angular-mode definition was aligned to the FNO-style `n_modes` semantics,
- and the SO2 path was switched to diagonal radial mixing so that parameter counts can be matched exactly at `16 x 16`.

Matched setting:
- train resolution `421`, test resolution `421`
- `n_train=1000`, `n_test=200`
- batch size `64`, test batch size `128`
- `500` epochs
- `AdamW(lr=1e-3, weight_decay=1e-4)`
- step schedule with `lr_step=100`, `lr_gamma=0.5`
- all three models have exactly `1,193,313` parameters

Completed run directories:
- `0320-73500-fno-darcy-baseline`
- `0320-73501-so2fno-darcy-baseline`
- `0320-73502-hybrid-fno-darcy-baseline`

Final metrics:
- `FNO`: `421_h1=0.03062`, `421_rel_l2=2.09e-4`, time `9761s`
- `SO2FNO`: `421_h1=0.24637`, `421_rel_l2=8.97e-4`, time `13019s`
- `HybridFNO`: `421_h1=0.26809`, `421_rel_l2=5.09e-4`, time `11388s`

Best observed metrics during training:
- `FNO`: best `421_h1=0.02724`, best `421_rel_l2=1.83e-4`
- `SO2FNO`: best `421_h1=0.23261`, best `421_rel_l2=8.77e-4`
- `HybridFNO`: best `421_h1=0.16339`, best `421_rel_l2=5.08e-4`

Interpretation:
- under a strictly matched parameter budget, `FNO` is still clearly the strongest model on both `H1` and relative `L2`,
- `SO2FNO` is better than `HybridFNO` on final `H1`, but `HybridFNO` is substantially better than `SO2FNO` on relative `L2`,
- `FNO` is also the fastest of the three despite matching parameter count,
- `SO2FNO` is now much closer to `FNO` than the earlier under-budget `8 x 8` diagonal run, but it still does not challenge the mainline baseline,
- diagonal radial mixing does not provide evidence of a win over FNO, and it appears especially unfavorable for `HybridFNO` on `H1`.

Updated conclusion from the equal-parameter study:
- the mainline Darcy result remains in favor of standard `FNO`,
- the current SO(2) implementation does not justify replacing `FNO` for standard `421 -> 421` prediction,
- if SO(2) structure is kept, its best remaining justification is still rotation behavior rather than direct in-distribution accuracy.

### Priority 3: Targeted ablations for the current weakness
Current weakness is clear: SO2 variants are not beating FNO on `H1`.

Only run ablations that directly address that:
- `m_max` vs `n_radial` tradeoff under fixed budget
- `orthonormalize`: off vs `qr` vs `svd`
- `so2_layers`: `1, 2, 3, 4` in `HybridFNO`
- diagonal vs full radial mixing under a matched protocol
- mild optimizer stability sweep: learning rate and weight decay only

Do not open many branches at once. Run these after Priority 1 has a stable baseline.

### Priority 4: Throughput and GPU verification
Efficiency claims should be made only after measurement is fixed.

Required additions:
- average batch time
- average epoch time
- data loading time if possible
- GPU memory usage
- mid-training `nvidia-smi` snapshot
- explicit print or log of model device and batch device

This is especially important because short runs are dominated by startup overhead and current GPU-utilization readings are not yet trustworthy.

### Priority 5: Minimal regression tests
Add the smallest test set needed to protect the SO2 path:
- projection-reconstruction numerical sanity
- orthonormalization Gram error sanity
- `rot90` equivariance sanity
- `n_modes` / schedule setter behavior for `SO2FNO` and `HybridFNO`

Without these tests, later tuning will be hard to trust.

## Immediate Action Items
1. Extend rotation generalization from `train rotations = [0]` to at least `train rotations = [0, 2]`.
2. Run targeted `HybridFNO` ablations over `so2_layers = 1, 2, 3, 4`.
3. Add stronger summary metrics for evaluation, such as per-sample distribution statistics and rotation-gap summaries.
4. Add minimal regression tests for projection-reconstruction, orthogonality sanity, and `rot90` equivariance.

## Default Geometry Choices
- `cx = (W - 1) / 2`
- `cy = (H - 1) / 2`
- `R = min(H, W) / 2`
- `delta_area = 1`
- default nonlinearity is spatial pointwise
- orthonormalization default is `False`

## Summary
The project already has enough implementation to answer the main in-distribution question, and the current answer is that `FNO` remains the strongest baseline on Darcy `421 -> 421`, including under the newer equal-parameter `16 x 16 / 500 epoch` comparison. The next phase should therefore focus less on generic architecture branching and more on the narrow remaining question: whether SO(2) structure yields a meaningful benefit in rotation behavior or in a very targeted ablation that directly explains the current `H1` gap. Until that is established, new bases, PINO losses, and broad architectural exploration are not a good use of time.

# SO(2) Equivariant Neural Operator (Rectangular Domain, Approximate)

**Goal**
Build a function-to-function G-equivariant neural operator with G = SO(2), implemented on a rectangular grid. Equivariance is approximate due to discretization and rectangular truncation, but the design enforces the SO(2) structure by construction.

**Core Idea (High-Level)**
- Use angular Fourier basis `e^{i m theta}` as SO(2) irreducible representations.
- Use analytic radial basis (default: Fourier-Bessel) and construct basis functions directly on the rectangular grid.
- Project the input function onto these bases using discrete summation (grid-based quadrature).
- Apply linear transforms **within each m only** (no cross-m mixing) to preserve equivariance.
- Use pointwise nonlinearity in spatial domain (equivariance-safe).
- Reconstruct back to the rectangular grid with the same bases.

**Equivariance Rules**
- Pointwise nonlinearity preserves equivariance (see 2-27 image).
- Projection and group action commute; basis-domain transforms preserve equivariance (see 3-1 image).
- Any cross-m mixing breaks SO(2) equivariance.

**Domain & Boundary**
- Domain is a full rectangle (no inscribed-circle cropping).
- Boundary condition is unknown but consistent within the dataset.
- Equivariance is approximate due to rectangular truncation and discretization.

**Basis Choice**
- Angular: `e^{i m theta}`.
- Radial (default): Fourier-Bessel `J_m(alpha_{m,l} * r / R)`.
- Alternatives (future): Zernike / Laguerre-Gaussian / RBF.

**Approximate Equivariance Sources**
- Rectangular truncation breaks continuous orthogonality.
- Discrete sampling turns integrals into sums.

**Optional: Discrete Orthonormalization (Switchable)**
- Orthonormalize bases under discrete inner product to improve projection-reconstruction stability.
- Default QR; Cholesky is faster but more fragile; SVD fallback for robustness.

**Module Map (Conceptual)**
- `BasisBuilder`: construct `phi_{m,l}(x,y)` on the rectangular grid.
- `Projector`: compute coefficients `c_{m,l}` by discrete summation.
- `CoeffOperator`: per-m linear transform (block diagonal, no cross-m mixing; channel mixing allowed like FNO).
- `Nonlinearity`: spatial pointwise (default) or coefficient-gated.
- `Reconstructor`: reconstruct output from coefficients.
- `Ortho(Optional)`: discrete orthonormalization pre-process.

**Experiments (Planned)**
- Equivariance test: random rotations, compare `f(Rx)` vs `R f(x)` (L2 / relative / spectral consistency).
- Baseline: FNO vs SO(2)-eq NO (rotation generalization, sample efficiency).
- Nonlinearity: spatial pointwise vs coefficient-gated.
- Boundary condition sensitivity: Dirichlet/Neumann assumption stability.
- Efficiency: speed / memory / params vs FNO.
- PINO: `L_data` vs `L_data + L_pde` stability.

**Experiments (Completed)**
- `scripts/so2fno_demo.py`: SO2FNO rotation equivariance sanity check.
- `scripts/so2fno_darcy_train_infer.py`: single-model train + infer (Darcy).
- `scripts/so2fno_vs_fno_darcy.py`: initial SO2FNO vs FNO comparison.
- `scripts/so2fno_vs_fno_darcy_schedule.py`: low-frequency schedules + orthonormalize toggle.
- `scripts/hybrid_fno_demo.py`: HybridFNO forward sanity.
- `scripts/hybrid_fno_vs_fno_so2_best.py`: best-schedule comparison (SO2FNO/FNO/HybridFNO).

**Experiments (Best Result Summary / Repro)**
- Dataset: `data/PDE/darcy_train_16.pt`, tests `darcy_test_{16,32}.pt`.
- Environment: conda env `neural`, CPU (CUDA driver warning), `num_workers=0`.
- Data loader: `n_train=100`, `n_tests=[100, 50]`, `batch_size=16`, `test_batch_sizes=[32, 32]`, `train_resolution=16`, `test_resolutions=[16, 32]`, `encode_input=False`, `encode_output=True`.
- Training: 20 epochs, `AdamW(lr=8e-3, weight_decay=1e-4)`, cosine LR schedule, seed=0, losses `H1` and `L2`.
- SO2 schedule (m-only, fixed radial): `(2,8)x3, (3,8)x3, (4,8)x3, (5,8)x3, (6,8)x3, (7,8)x3, (8,8)x2`.
- FNO schedule (uniform): `(2,2)x3, (3,3)x3, (4,4)x3, (5,5)x3, (6,6)x3, (7,7)x3, (8,8)x2`.
- SO2FNO config: `hidden_channels=32`, `n_layers=4`, `m_max=2`, `n_radial=8`, `max_n_modes=(8,8)`, `orthonormalize=True`.
- FNO config: `hidden_channels=32`, `n_layers=4`, `n_modes=(2,2)`, `max_n_modes=(8,8)`.
- HybridFNO config: `hidden_channels=32`, `n_layers=4`, `so2_layers=2`, `so2_m_max=2`, `so2_n_radial=8`, `so2_max_n_modes=(8,8)`, `so2_orthonormalize=True`, FNO `n_modes=(2,2)`.
Results (lower is better):
- SO2FNO: `16_h1=0.5406`, `16_l2=0.3098`, `32_h1=0.6702`, `32_l2=0.3091`.
- FNO: `16_h1=0.4215`, `16_l2=0.3125`, `32_h1=0.5348`, `32_l2=0.3168`.
- HybridFNO: `16_h1=0.5183`, `16_l2=0.2960`, `32_h1=0.6573`, `32_l2=0.2928`.
- Note: HybridFNO improves L2 vs both baselines, but H1 remains worse than pure FNO.


**Progress Summary (as of 2026-03-14)**
- Implemented SO2-equivariant layer + SO2FNO and HybridFNO models.
- Added baseline training scripts: `scripts/fno_darcy_baseline.py` and `scripts/hybrid_fno_darcy_baseline.py` with optional wandb logging and step-level loss tracking.
- Added sbatch scripts: `scripts/fno_darcy_baseline.sbatch`, `scripts/hybrid_fno_darcy_baseline.sbatch`, with run-dir creation for reproducibility.
- Added model checkpoint saving and device/GPU utilization prints (via `nvidia-smi`).
- Verified Darcy 421 dataset size: train=4000, test=1000 (in `data/PDE`).
- Local CPU sanity run succeeded; GPU utilization on cluster still needs verification.

**Open Issues / Difficulties**
- GPU utilization often shows 0; need to confirm model/batches are on CUDA and that GPU is actually doing work.
- `models/` is a symlink in some environments; save failures can occur. Prefer saving under run directory or a workspace-local path.
- W&B real-time curves require online mode and API key; otherwise logs stay local/offline.
- Short runs (e.g., 2 epochs) are dominated by startup overhead; speed comparisons may be misleading.

**Next Directions**
- Verify GPU usage on A800: print device of model/batch and run a mid-training `nvidia-smi` snapshot.
- Add per-batch timing (or average time per epoch) and tune `num_workers`/`pin_memory` to keep GPU busy.
- Run full baseline (n_train=1000, n_test=200, res=421) and record metrics for comparison.
- Decide on long-run comparison protocol (same resolution vs cross-resolution) and log results to doc.

**Potential Improvement Branches**
- Radial-only schedule: fix m_max=8, increase n_radial (test H1 sensitivity).
- Orthonormalization method: compare QR vs SVD (stability vs speed).
- Hybrid depth: vary so2_layers (1/3/4) to trade equivariance vs capacity.
- Basis center vs padding: validate `(W-1)/2` vs alternative center for non-square grids.
- Radial diagonal constraint: restrict LxL to diagonal for stability.
- Tune optimizer (lr/weight_decay) or add warmup for more stable H1.
- Add explicit reproducibility script with CLI args for schedules.

**Defaults (if not specified)**
- `cx = (W-1)/2`, `cy = (H-1)/2` (grid center).
- `R = min(H, W) / 2`.
- `m_max = 16`.
- `deltaA = 1` (uniform grid weight; can be scaled if physical units are used).
- Complex dtype for coefficients and bases.
- Default nonlinearity is spatial pointwise.
- Orthonormalization default: `False`.

**TODO List**
- [DONE] Define coordinate origin `c=(cx,cy)` and default `R`.
- [DONE] Implement Fourier-Bessel radial basis and precompute `alpha_{m,l}`.
- [DONE] Build basis matrix `Phi` on rectangular grid; support complex dtype and conjugate symmetry.
- [DONE] Add discrete orthonormalization switch (QR default, SVD fallback).
- [DONE] Implement projector/reconstructor (sum-based quadrature).
- [DONE] Implement block-diagonal (per-m) linear transforms with channel mixing.
- [DONE] Use spatial pointwise nonlinearity as default.
- [DONE] Plug SO(2) block into FNO (replace SpectralConv; keep lifting/projection/skip).
- [DONE] Allow `m_max` and radial basis count `L` as constructor params.
- [DONE] Support max_n_modes and low-frequency training schedules.
- [DONE] Add HybridFNO (layer-wise SO2/FNO mix).
- [DONE] Record best run config and results for reproduction.
- [DONE] Add FNO baseline training script aligned with paper settings (batch_norm, rel L2, wandb optional).
- [DONE] Add HybridFNO baseline training script aligned with same settings.
- [DONE] Add sbatch scripts for FNO/HybridFNO baselines with run-dir creation.
- [DONE] Add model checkpoint saving for baselines.
- [DONE] Add device/GPU utilization prints in baselines.
- [DONE] Add step-level wandb logging for training loss.
- [TODO] Add stability/regression tests (numerical errors, convergence, perf/memory).
- [TODO] Produce a single CLI script for reproducing all runs end-to-end.
- [TODO] Add per-batch timing to compare CPU/GPU throughput.
- [TODO] Confirm GPU utilization on cluster with mid-training nvidia-smi + device checks.
- [TODO] Save eval metrics JSON into run directory for reproducibility.

**Orthonormalization Error Metrics (Quantitative)**
- Discrete Gram: `G = Phi^H W Phi`, measure `||G - I||_F` or `max|G - I|`.
- Basis deviation: `err_k = ||phi_k - Phi_tilde Phi_tilde^H W phi_k|| / ||phi_k||`, track mean/max.
- Random reconstruction: compare `||x - x̂|| / ||x||` (before vs after ortho).
- Rule of thumb: `1e-3 ~ 1e-2` indicates small shape change.

**Pseudocode (High-Level)**
```text
Input: x (function sampled on rectangular grid)
Precompute: angular Fourier + radial basis => Phi
Optional: orthonormalize to Phi_tilde

# Project
c = Project(x, Phi or Phi_tilde)

# Equivariant linear transform (per m)
for each m:
    c_m = A_m(c_m)  # no cross-m mixing, no cross-channel mixing

# Nonlinearity
if spatial_nonlin:
    x_tmp = Reconstruct(c, Phi or Phi_tilde)
    x_tmp = sigma(x_tmp)
    c = Project(x_tmp, Phi or Phi_tilde)
else:
    c = gated_nonlin(c)

# Reconstruct
x_out = Reconstruct(c, Phi or Phi_tilde)

Output: x_out
```

**Pseudocode (Detailed)**
```python
  # ------------------------------------------
  # Precompute basis (once)
  # ------------------------------------------
  def build_basis(H, W, m_max=16, L=K, R=None, orth=True, method="qr"):
      if R is None:
          R = min(H, W) / 2.0
      # grid in physical coords
      xs = linspace(-W/2, W/2, W)
      ys = linspace(-H/2, H/2, H)
      X, Y = meshgrid(xs, ys)  # (H,W)

      r = sqrt(X**2 + Y**2)
      theta = atan2(Y, X)

      # precompute Bessel zeros alpha_{m,ℓ}
      alpha = besselj_zeros(m_max, L)  # shape: (m_max+1, L)

      # build basis matrix Φ: shape (Npix, Ktotal)
      basis = []
      for m in range(-m_max, m_max+1):
          abs_m = abs(m)
          for l in range(L):
              radial = jv(abs_m, alpha[abs_m, l] * r / R)
              angular = exp(1j * m * theta)
              phi = angular * radial  # (H,W)
              basis.append(phi.reshape(-1))  # vector length Npix

      Φ = stack(basis, axis=1)  # (Npix, Ktotal)
      W = (dx * dy) * I         # uniform weights

      if orth:
          # QR (weighted)
          A = sqrt(W) @ Φ
          Q, R = qr(A)                   # Q: (Npix,K), R: (K,K)
          Φ_tilde = inv(sqrt(W)) @ Q
          return Φ_tilde
      else:
          return Φ


  # ------------------------------------------
  # Forward operator block
  # ------------------------------------------
  def so2_operator_forward(x, Φ, A_m, m_max, L, orth=True):
      # x: (B, C, H, W) real
      B, C, H, W = x.shape
      Npix = H*W
      Ktotal = (2*m_max+1)*L

      # project to coefficients
      # c: (B,C,Ktotal) complex
      c = einsum("bcn, nk -> bck", x_flat, Φ.conj())

      # reshape by m
      c = c.reshape(B, C, 2*m_max+1, L)
      # A_m: (2*m_max+1, L, L) or low-rank
      c_out = []
      for mi in range(2*m_max+1):
          # (B,C,L) -> (B,C,L)
          c_out.append(einsum("bcl, ll2 -> bcl2", c[:,:,mi,:], A_m[mi]))
      c_out = stack(c_out, axis=2)  # (B,C,2m+1,L)

      # optional nonlinearity
      # either in coeff space or back to spatial
      # coeff gated nonlinearity:
      # c_out = c_out * act(abs(c_out)) / (abs(c_out)+eps)

      # reconstruct
      c_out = c_out.reshape(B, C, Ktotal)
      x_rec = einsum("bck, nk -> bcn", c_out, Φ)  # (B,C,Npix)
      x_rec = x_rec.reshape(B, C, H, W)

      # pointwise nonlinearity (if chosen in spatial)
      return x_rec

  ———
```

**Note References (Images)**
- 2-27: pointwise nonlinearity preserves equivariance.
![[Pasted image 20260207222153.png]]
- 3-1: projection commutes with group action; basis-domain transform is equivariant.
![[Pasted image 20260301171257.png]]

**Implementation Notes**
- Complex dtype is intended and should match FNO's complex handling.
- Default nonlinearity is spatial pointwise (equivariance-safe).

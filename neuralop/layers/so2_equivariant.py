import math
from typing import Optional, Tuple, Union, List

import torch
from torch import nn

from ..utils import validate_scaling_factor
from .base_spectral_conv import BaseSpectralConv

Number = Union[int, float]


def _torch_special_has(name: str) -> bool:
    return hasattr(torch.special, name)


def _bessel_jv(m: int, x: torch.Tensor) -> torch.Tensor:
    """Compute J_m(x) for integer m with multiple fallbacks."""
    if _torch_special_has("jv"):
        order = torch.tensor(m, device=x.device, dtype=x.dtype)
        return torch.special.jv(order, x)

    if _torch_special_has("bessel_jn"):
        try:
            return torch.special.bessel_jn(x, m)
        except TypeError:
            return torch.special.bessel_jn(m, x)

    # Recurrence using J0, J1 if available
    if _torch_special_has("bessel_j0") and _torch_special_has("bessel_j1"):
        if m == 0:
            return torch.special.bessel_j0(x)
        if m == 1:
            return torch.special.bessel_j1(x)

        j_minus = torch.special.bessel_j0(x)
        j = torch.special.bessel_j1(x)
        # Avoid division by zero at x=0
        x_safe = torch.where(x == 0, torch.ones_like(x), x)
        for k in range(1, m):
            j_plus = (2.0 * k / x_safe) * j - j_minus
            j_minus, j = j, j_plus
        j = torch.where(x == 0, torch.zeros_like(j), j)
        return j

    # SciPy fallback (CPU only)
    try:
        import numpy as np
        from scipy import special as sp

        x_np = x.detach().cpu().numpy()
        out = sp.jv(m, x_np)
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)
    except Exception as exc:
        raise RuntimeError(
            "No available Bessel J_v implementation. "
            "Install SciPy or use a PyTorch build that includes torch.special.jv/bessel_jn."
        ) from exc


def _bessel_jv_prime(m: int, x: torch.Tensor) -> torch.Tensor:
    if m == 0:
        return -_bessel_jv(1, x)
    return 0.5 * (_bessel_jv(m - 1, x) - _bessel_jv(m + 1, x))


def _bessel_j_zeros_newton(m: int, L: int, dtype, device, max_iter=30, tol=1e-12) -> torch.Tensor:
    zeros = torch.empty(L, dtype=dtype, device=device)
    for l in range(L):
        # asymptotic initial guess
        x = torch.tensor((l + 1 + m / 2.0 - 0.25) * math.pi, dtype=dtype, device=device)
        for _ in range(max_iter):
            j = _bessel_jv(m, x)
            jp = _bessel_jv_prime(m, x)
            dx = j / (jp + 1e-20)
            x_new = x - dx
            if torch.max(torch.abs(x_new - x)).item() < tol:
                x = x_new
                break
            x = x_new
        zeros[l] = x
    return zeros


def besselj_zeros(m_max: int, L: int, dtype=torch.float64, device=None) -> torch.Tensor:
    """Compute first L zeros of J_m for m=0..m_max."""
    try:
        import numpy as np
        from scipy import special as sp

        arr = np.zeros((m_max + 1, L), dtype=np.float64)
        for m in range(m_max + 1):
            arr[m, :] = sp.jn_zeros(m, L)
        return torch.from_numpy(arr).to(device=device, dtype=dtype)
    except Exception:
        device = device if device is not None else torch.device("cpu")
        zeros = torch.empty((m_max + 1, L), dtype=dtype, device=device)
        for m in range(m_max + 1):
            zeros[m] = _bessel_j_zeros_newton(m, L, dtype=dtype, device=device)
        return zeros


def _safe_meshgrid(ys: torch.Tensor, xs: torch.Tensor):
    try:
        return torch.meshgrid(ys, xs, indexing="ij")
    except TypeError:
        return torch.meshgrid(ys, xs)


def _centered_mode_values(total_modes: int, device=None) -> torch.Tensor:
    total_modes = int(total_modes)
    if total_modes < 1:
        raise ValueError("angular mode count must be >= 1")
    negative_freqs = total_modes // 2
    positive_freqs = total_modes - negative_freqs
    return torch.arange(-negative_freqs, positive_freqs, device=device)


def _max_abs_mode(total_modes: int) -> int:
    total_modes = int(total_modes)
    if total_modes < 1:
        raise ValueError("angular mode count must be >= 1")
    return total_modes // 2


def _orthonormalize(Phi: torch.Tensor, delta_area: float, method: str) -> torch.Tensor:
    """Orthonormalize columns of Phi with respect to W=delta_area * I."""
    if method not in {"qr", "cholesky", "svd"}:
        raise ValueError(f"orth_method must be one of {{'qr','cholesky','svd'}}, got {method}")

    if delta_area <= 0:
        raise ValueError("delta_area must be > 0")

    scale = math.sqrt(delta_area)
    if method == "qr":
        A = Phi * scale
        try:
            Q, _ = torch.linalg.qr(A, mode="reduced")
            return Q / scale
        except RuntimeError:
            # Fallback to SVD if QR is unstable
            method = "svd"

    if method == "cholesky":
        # G = Phi^H W Phi
        G = (Phi.conj().T @ Phi) * delta_area
        try:
            L = torch.linalg.cholesky(G)
            inv_L = torch.linalg.inv(L)
            return Phi @ inv_L
        except RuntimeError:
            method = "svd"

    # SVD fallback
    A = Phi * scale
    U, _, _ = torch.linalg.svd(A, full_matrices=False)
    return U / scale


class SO2EquivariantConv(BaseSpectralConv):
    """SO(2)-equivariant operator on a rectangular grid using Fourier-Bessel bases.

    This module projects the input onto angular Fourier bases and radial Fourier-Bessel
    functions, applies per-m linear transforms (no cross-m mixing), and reconstructs
    back to the spatial grid. Equivariance is approximate due to rectangular truncation
    and discretization.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_modes: Union[int, Tuple[int, int], List[int]],
        complex_data: bool = False,
        max_n_modes=None,
        bias: bool = True,
        separable: bool = False,
        resolution_scaling_factor: Optional[Union[Number, List[Number]]] = None,
        fno_block_precision: str = "full",
        rank: float = 1.0,
        factorization=None,
        implementation: str = "reconstructed",
        fixed_rank_modes: bool = False,
        decomposition_kwargs: Optional[dict] = None,
        init_std: Union[str, float] = "auto",
        fft_norm: str = "forward",
        device=None,
        dtype: torch.dtype = torch.cfloat,
        # SO(2)-specific
        m_max: Optional[int] = None,
        n_radial: Optional[int] = None,
        R: Optional[float] = None,
        center: Optional[Tuple[float, float]] = None,
        delta_area: float = 1.0,
        orthonormalize: bool = False,
        orth_method: str = "qr",
        enforce_conjugate_symmetry: Optional[bool] = None,
        basis_dtype: Optional[torch.dtype] = None,
        radial_mixing: str = "full",
    ):
        super().__init__(device=device, dtype=dtype)

        if separable:
            raise ValueError("SO2EquivariantConv does not support separable=True")

        if decomposition_kwargs is None:
            decomposition_kwargs = {}

        self.in_channels = in_channels
        self.out_channels = out_channels

        # resolve angular mode count and n_radial from n_modes if not explicitly set
        if m_max is None or n_radial is None:
            if isinstance(n_modes, int):
                raise ValueError(
                    "SO2EquivariantConv expects n_modes=(angular_modes, n_radial) "
                    "or explicit m_max/n_radial"
                )
            n_modes = list(n_modes)
            if len(n_modes) != 2:
                raise ValueError(
                    "SO2EquivariantConv expects n_modes to have length 2: (angular_modes, n_radial)"
                )
            m_max = int(n_modes[0])
            n_radial = int(n_modes[1])

        # resolve max_n_modes
        if max_n_modes is None:
            max_m_max = int(m_max)
            max_n_radial = int(n_radial)
        else:
            if isinstance(max_n_modes, int):
                max_m_max = int(max_n_modes)
                max_n_radial = int(max_n_modes)
            else:
                max_n_modes = list(max_n_modes)
                if len(max_n_modes) != 2:
                    raise ValueError("SO2EquivariantConv expects max_n_modes to have length 2")
                max_m_max = int(max_n_modes[0])
                max_n_radial = int(max_n_modes[1])

        self.max_m_max = max_m_max
        self.max_n_radial = max_n_radial
        self.max_abs_m = _max_abs_mode(self.max_m_max)

        self.m_max = int(m_max)
        self.n_radial = int(n_radial)
        if self.m_max > self.max_m_max or self.n_radial > self.max_n_radial:
            raise ValueError("n_modes must be <= max_n_modes")
        self._n_modes = [self.m_max, self.n_radial]

        self.complex_data = complex_data
        self.enforce_conjugate_symmetry = (
            (not complex_data) if enforce_conjugate_symmetry is None else enforce_conjugate_symmetry
        )

        self.center = center
        self.R = R
        self.delta_area = float(delta_area)
        self.orthonormalize = orthonormalize
        self.orth_method = orth_method
        self.radial_mixing = str(radial_mixing).lower()
        if self.radial_mixing not in {"full", "diagonal"}:
            raise ValueError(
                f"radial_mixing must be one of ['full', 'diagonal'], got {radial_mixing!r}"
            )
        if basis_dtype is not None and not torch.is_complex(torch.empty((), dtype=basis_dtype)):
            raise ValueError("basis_dtype must be a complex dtype (torch.cfloat or torch.cdouble)")
        self.basis_dtype = basis_dtype

        self.resolution_scaling_factor: Union[
            None, List[float]
        ] = validate_scaling_factor(resolution_scaling_factor, 2)

        self.max_n_modes = [self.max_m_max, self.max_n_radial]

        # Precompute Bessel zeros on CPU (float64 for stability)
        alpha = besselj_zeros(
            self.max_abs_m, self.max_n_radial, dtype=torch.float64, device=torch.device("cpu")
        )
        self.register_buffer("alpha", alpha, persistent=False)

        if init_std == "auto":
            init_std = (2.0 / (in_channels + out_channels)) ** 0.5
        else:
            init_std = float(init_std)

        mode_dim = self.max_abs_m + 1 if self.enforce_conjugate_symmetry else 2 * self.max_abs_m + 1
        if self.radial_mixing == "full":
            weight_shape = (
                in_channels,
                out_channels,
                mode_dim,
                self.max_n_radial,
                self.max_n_radial,
            )
        else:
            weight_shape = (
                in_channels,
                out_channels,
                mode_dim,
                self.max_n_radial,
            )

        self.weight = nn.Parameter(torch.zeros(weight_shape, dtype=torch.cfloat))
        self.weight.data.normal_(0.0, init_std)

        if bias:
            bias_dtype = torch.cfloat if self.complex_data else torch.float32
            self.bias = nn.Parameter(init_std * torch.randn(out_channels, 1, 1, dtype=bias_dtype))
        else:
            self.bias = None

        self._basis_cache = {}

    @property
    def n_modes(self):
        return self._n_modes

    @n_modes.setter
    def n_modes(self, n_modes):
        if isinstance(n_modes, int):
            raise ValueError("SO2EquivariantConv expects n_modes=(angular_modes, n_radial)")
        n_modes = list(n_modes)
        if len(n_modes) != 2:
            raise ValueError("SO2EquivariantConv expects n_modes to have length 2")
        m_max = int(n_modes[0])
        n_radial = int(n_modes[1])
        if m_max > self.max_m_max or n_radial > self.max_n_radial:
            raise ValueError("n_modes must be <= max_n_modes")
        self.m_max = m_max
        self.n_radial = n_radial
        self._n_modes = n_modes

    def _resolve_geometry(self, H: int, W: int) -> Tuple[float, float, float]:
        if self.center is None:
            cx = (W - 1) / 2.0
            cy = (H - 1) / 2.0
        else:
            cx, cy = self.center
        if self.R is None:
            R = min(H, W) / 2.0
        else:
            R = float(self.R)
        return R, cx, cy

    def _current_m_values(self, device=None) -> torch.Tensor:
        return _centered_mode_values(self.m_max, device=device)

    def _current_max_abs_m(self) -> int:
        return _max_abs_mode(self.m_max)

    def _basis_key(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> Tuple:
        R, cx, cy = self._resolve_geometry(H, W)
        return (
            H,
            W,
            str(device),
            dtype,
            int(self.m_max),
            int(self.n_radial),
            float(R),
            float(cx),
            float(cy),
            bool(self.orthonormalize),
            str(self.orth_method),
            float(self.delta_area),
        )

    def _build_basis(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        R, cx, cy = self._resolve_geometry(H, W)

        if dtype in (torch.cfloat, torch.float32):
            real_dtype = torch.float32
        elif dtype in (torch.cdouble, torch.float64):
            real_dtype = torch.float64
        else:
            real_dtype = torch.float32

        xs = torch.arange(W, device=device, dtype=real_dtype) - cx
        ys = torch.arange(H, device=device, dtype=real_dtype) - cy
        Y, X = _safe_meshgrid(ys, xs)
        r = torch.sqrt(X ** 2 + Y ** 2)
        theta = torch.atan2(Y, X)

        current_max_abs_m = self._current_max_abs_m()
        alphas = self.alpha[: current_max_abs_m + 1, : self.n_radial].to(
            device=device, dtype=real_dtype
        )

        basis_blocks = []
        for m in self._current_m_values(device=device).tolist():
            abs_m = abs(int(m))
            # arg shape: (L, H, W)
            arg = alphas[abs_m].view(self.n_radial, 1, 1) * r / R
            radial = _bessel_jv(abs_m, arg)
            angular = torch.exp(1j * float(m) * theta)
            phi = radial * angular  # (L, H, W)
            basis_blocks.append(phi.reshape(self.n_radial, -1).transpose(0, 1))

        Phi = torch.cat(basis_blocks, dim=1).to(dtype)

        if self.orthonormalize:
            Phi = _orthonormalize(Phi, self.delta_area, self.orth_method)

        return Phi

    def _get_basis(self, H: int, W: int, device: torch.device, dtype: torch.dtype):
        key = self._basis_key(H, W, device, dtype)
        cached = self._basis_cache.get(key)
        if cached is None:
            Phi = self._build_basis(H, W, device, dtype)
            self._basis_cache[key] = (Phi, Phi.conj())
            return Phi, Phi.conj()
        return cached

    def _project(self, x_flat: torch.Tensor, Phi_conj: torch.Tensor) -> torch.Tensor:
        c = torch.einsum("bcn,nk->bck", x_flat, Phi_conj)
        if self.delta_area != 1.0:
            c = c * self.delta_area
        return c

    def _apply_weights(self, c: torch.Tensor) -> torch.Tensor:
        # c: (B, Cin, M, L)
        m_values = self._current_m_values(device=c.device)
        m_count = int(m_values.numel())
        current_max_abs_m = self._current_max_abs_m()
        if self.enforce_conjugate_symmetry:
            abs_idx = torch.abs(m_values)
            if self.radial_mixing == "full":
                weight_full = self.weight[:, :, : current_max_abs_m + 1, : self.n_radial, : self.n_radial]
            else:
                weight_full = self.weight[:, :, : current_max_abs_m + 1, : self.n_radial]
            weight_full = weight_full[:, :, abs_idx]
            neg_mask = (m_values < 0)
            expand_shape = (1, 1, -1) + (1,) * (weight_full.ndim - 3)
            weight_full = torch.where(neg_mask.view(*expand_shape), weight_full.conj(), weight_full)
        else:
            negative_freqs = self.m_max // 2
            start = self.max_abs_m - negative_freqs
            end = start + m_count
            if self.radial_mixing == "full":
                weight_full = self.weight[:, :, start:end, : self.n_radial, : self.n_radial]
            else:
                weight_full = self.weight[:, :, start:end, : self.n_radial]
        if self.radial_mixing == "full":
            return torch.einsum("biml,iomlk->bomk", c, weight_full)
        return torch.einsum("biml,ioml->boml", c, weight_full)

    def _reconstruct(self, c: torch.Tensor, Phi: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, C, M, L = c.shape
        c_flat = c.reshape(B, C, M * L)
        x_flat = torch.einsum("bck,nk->bcn", c_flat, Phi)
        return x_flat.reshape(B, C, H, W)

    def _resolve_output_shape(self, in_shape, output_shape):
        if self.resolution_scaling_factor is not None and output_shape is None:
            return tuple(
                [round(s * r) for (s, r) in zip(in_shape, self.resolution_scaling_factor)]
            )
        if output_shape is not None:
            return tuple(output_shape)
        return tuple(in_shape)

    def transform(self, x: torch.Tensor, output_shape: Optional[Tuple[int, int]] = None):
        in_shape = x.shape[2:]
        out_shape = self._resolve_output_shape(in_shape, output_shape)
        if in_shape == out_shape:
            return x

        device = x.device
        if self.basis_dtype is not None:
            basis_dtype = self.basis_dtype
        elif torch.is_complex(x):
            basis_dtype = x.dtype
        else:
            basis_dtype = torch.cfloat
        Phi_in, Phi_in_conj = self._get_basis(in_shape[0], in_shape[1], device, basis_dtype)
        Phi_out, _ = self._get_basis(out_shape[0], out_shape[1], device, basis_dtype)

        x_complex = x if torch.is_complex(x) else x.to(basis_dtype)
        x_flat = x_complex.reshape(x.shape[0], x.shape[1], -1)
        c = self._project(x_flat, Phi_in_conj)
        m_count = self.m_max
        c = c.reshape(x.shape[0], x.shape[1], m_count, self.n_radial)
        x_out = self._reconstruct(c, Phi_out, out_shape[0], out_shape[1])

        if not self.complex_data:
            x_out = x_out.real
        return x_out

    def forward(self, x: torch.Tensor, output_shape: Optional[Tuple[int, int]] = None):
        B, C, H, W = x.shape
        out_shape = self._resolve_output_shape((H, W), output_shape)

        device = x.device
        if self.basis_dtype is not None:
            basis_dtype = self.basis_dtype
        elif torch.is_complex(x):
            basis_dtype = x.dtype
        else:
            basis_dtype = torch.cfloat
        Phi_in, Phi_in_conj = self._get_basis(H, W, device, basis_dtype)
        Phi_out = Phi_in if out_shape == (H, W) else self._get_basis(out_shape[0], out_shape[1], device, basis_dtype)[0]

        x_complex = x if torch.is_complex(x) else x.to(basis_dtype)
        x_flat = x_complex.reshape(B, C, -1)
        c = self._project(x_flat, Phi_in_conj)
        m_count = self.m_max
        c = c.reshape(B, C, m_count, self.n_radial)

        c_out = self._apply_weights(c)
        x_out = self._reconstruct(c_out, Phi_out, out_shape[0], out_shape[1])

        if self.bias is not None:
            x_out = x_out + self.bias

        if not self.complex_data:
            x_out = x_out.real
        return x_out

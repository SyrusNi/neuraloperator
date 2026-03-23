import math
from typing import List, Optional, Tuple, Union

import torch
from torch import nn

from ..utils import validate_scaling_factor
from .base_spectral_conv import BaseSpectralConv
from .resample import resample
from .so2_equivariant import (
    _bessel_jv,
    _centered_mode_values,
    _max_abs_mode,
    _orthonormalize,
    _safe_meshgrid,
    besselj_zeros,
)

Number = Union[int, float]


class SO2TemporalConv(BaseSpectralConv):
    """Space-SO(2) / time-Fourier spectral operator for ns3d-style tensors.

    The spatial plane `(x, y)` is expanded in a Fourier-Bessel basis while the
    temporal axis keeps the standard real FFT reduction. Real-valued redundancy is
    therefore reduced only on the temporal dimension.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_modes,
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
        m_max: Optional[int] = None,
        n_radial: Optional[int] = None,
        time_n_modes: Optional[int] = None,
        R: Optional[float] = None,
        center: Optional[Tuple[float, float]] = None,
        delta_area: float = 1.0,
        orthonormalize: bool = False,
        orth_method: str = "qr",
        basis_dtype: Optional[torch.dtype] = None,
        radial_mixing: str = "full",
        enforce_conjugate_symmetry: bool = False,
    ):
        super().__init__(device=device, dtype=dtype)

        if decomposition_kwargs is None:
            decomposition_kwargs = {}
        if decomposition_kwargs:
            raise ValueError("SO2TemporalConv does not support decomposition_kwargs")
        if separable:
            raise ValueError("SO2TemporalConv does not support separable=True")
        if factorization is not None:
            raise ValueError("SO2TemporalConv does not support factorization")
        if complex_data:
            raise ValueError("SO2TemporalConv currently supports real-valued inputs only")
        if enforce_conjugate_symmetry:
            raise ValueError(
                "SO2TemporalConv keeps the full spatial SO(2) mode band; real-valued reduction is only applied on time"
            )
        if fno_block_precision not in {"full", "half", "mixed"}:
            raise ValueError(f"Unsupported fno_block_precision={fno_block_precision!r}")
        if rank != 1.0 or fixed_rank_modes:
            raise ValueError("SO2TemporalConv does not support rank/fixed_rank_modes overrides")
        if implementation not in {"reconstructed", "factorized"}:
            raise ValueError(f"Unsupported implementation={implementation!r}")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.complex_data = False
        self.fft_norm = fft_norm
        self.fno_block_precision = fno_block_precision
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
            raise ValueError("basis_dtype must be a complex dtype")
        self.basis_dtype = basis_dtype
        self.order = 3

        self.resolution_scaling_factor = validate_scaling_factor(resolution_scaling_factor, 3)
        self._basis_cache = {}

        resolved_modes = self._resolve_modes(n_modes, m_max, n_radial, time_n_modes)
        resolved_max_modes = self._resolve_max_modes(max_n_modes, resolved_modes)
        self.max_m_max = resolved_max_modes[0]
        self.max_n_radial = resolved_max_modes[1]
        self.max_time_n_modes = resolved_max_modes[2]
        self.max_time_n_modes_reduced = self._reduce_time_modes(self.max_time_n_modes)
        self.alpha = besselj_zeros(
            _max_abs_mode(self.max_m_max),
            self.max_n_radial,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        self.register_buffer("alpha_buffer", self.alpha, persistent=False)
        del self.alpha

        self._set_current_modes(resolved_modes)
        self.max_n_modes = [self.max_m_max, self.max_n_radial, self.max_time_n_modes]

        if init_std == "auto":
            init_std = (2.0 / (self.in_channels + self.out_channels)) ** 0.5
        else:
            init_std = float(init_std)

        if self.radial_mixing == "full":
            weight_shape = (
                self.in_channels,
                self.out_channels,
                self.max_m_max,
                self.max_n_radial,
                self.max_n_radial,
                self.max_time_n_modes_reduced,
            )
        else:
            weight_shape = (
                self.in_channels,
                self.out_channels,
                self.max_m_max,
                self.max_n_radial,
                self.max_time_n_modes_reduced,
            )
        self.weight = nn.Parameter(torch.empty(weight_shape, dtype=torch.cfloat))
        self.weight.data.normal_(0.0, init_std)

        if bias:
            self.bias = nn.Parameter(
                init_std * torch.randn(self.out_channels, 1, 1, 1, dtype=torch.float32)
            )
        else:
            self.bias = None

    def _resolve_modes(self, n_modes, m_max, n_radial, time_n_modes):
        if n_modes is None:
            if None in (m_max, n_radial, time_n_modes):
                raise ValueError(
                    "Expected n_modes=(m_max, n_radial, time_n_modes) or explicit mode arguments"
                )
            return [int(m_max), int(n_radial), int(time_n_modes)]

        if isinstance(n_modes, int):
            raise ValueError("SO2TemporalConv expects n_modes=(m_max, n_radial, time_n_modes)")
        n_modes = list(n_modes)
        if len(n_modes) != 3:
            raise ValueError("SO2TemporalConv expects n_modes to have length 3")
        resolved = [int(v) for v in n_modes]
        if m_max is not None:
            resolved[0] = int(m_max)
        if n_radial is not None:
            resolved[1] = int(n_radial)
        if time_n_modes is not None:
            resolved[2] = int(time_n_modes)
        return resolved

    def _resolve_max_modes(self, max_n_modes, resolved_modes):
        if max_n_modes is None:
            return list(resolved_modes)
        if isinstance(max_n_modes, int):
            return [int(max_n_modes), int(max_n_modes), int(max_n_modes)]
        max_n_modes = list(max_n_modes)
        if len(max_n_modes) != 3:
            raise ValueError("SO2TemporalConv expects max_n_modes to have length 3")
        return [int(v) for v in max_n_modes]

    def _reduce_time_modes(self, time_modes: int) -> int:
        if time_modes < 1:
            raise ValueError("time_n_modes must be >= 1")
        return time_modes // 2 + 1

    def _set_current_modes(self, resolved_modes):
        m_max, n_radial, time_n_modes = [int(v) for v in resolved_modes]
        if m_max > self.max_m_max or n_radial > self.max_n_radial or time_n_modes > self.max_time_n_modes:
            raise ValueError("n_modes must be <= max_n_modes")
        self.m_max = m_max
        self.n_radial = n_radial
        self.time_n_modes = time_n_modes
        self.time_n_modes_reduced = self._reduce_time_modes(time_n_modes)
        self._n_modes = [self.m_max, self.n_radial, self.time_n_modes_reduced]

    @property
    def n_modes(self):
        return self._n_modes

    @n_modes.setter
    def n_modes(self, n_modes):
        self._set_current_modes(self._resolve_modes(n_modes, None, None, None))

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

        alpha = self.alpha_buffer[: _max_abs_mode(self.m_max) + 1, : self.n_radial].to(
            device=device,
            dtype=real_dtype,
        )

        basis_blocks = []
        for m in self._current_m_values(device=device).tolist():
            abs_m = abs(int(m))
            arg = alpha[abs_m].view(self.n_radial, 1, 1) * r / R
            radial = _bessel_jv(abs_m, arg)
            angular = torch.exp(1j * float(m) * theta)
            phi = radial * angular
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
            cached = (Phi, Phi.conj())
            self._basis_cache[key] = cached
        return cached

    def _project(self, x_flat: torch.Tensor, Phi_conj: torch.Tensor) -> torch.Tensor:
        c = torch.einsum("bcn,nk->bck", x_flat, Phi_conj)
        if self.delta_area != 1.0:
            c = c * self.delta_area
        return c

    def _reconstruct(self, c: torch.Tensor, Phi: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, C, M, L = c.shape
        c_flat = c.reshape(B, C, M * L)
        x_flat = torch.einsum("bck,nk->bcn", c_flat, Phi)
        return x_flat.reshape(B, C, H, W)

    def _resolve_output_shape(self, in_shape, output_shape):
        if self.resolution_scaling_factor is not None and output_shape is None:
            return tuple(round(s * r) for s, r in zip(in_shape, self.resolution_scaling_factor))
        if output_shape is not None:
            return tuple(output_shape)
        return tuple(in_shape)

    def transform(self, x, output_shape=None):
        in_shape = tuple(x.shape[2:])
        out_shape = self._resolve_output_shape(in_shape, output_shape)
        if in_shape == out_shape:
            return x
        return resample(x, 1.0, list(range(2, x.ndim)), output_shape=out_shape)

    def _temporal_fft(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype in {torch.float16, torch.bfloat16}:
            x = x.float()
        return torch.fft.rfft(x, dim=-1, norm=self.fft_norm)

    def _weight_slice(self, kept_time_modes: int):
        max_negative = self.max_m_max // 2
        negative_freqs = self.m_max // 2
        start = max_negative - negative_freqs
        end = start + self.m_max
        if self.radial_mixing == "full":
            return self.weight[:, :, start:end, : self.n_radial, : self.n_radial, :kept_time_modes]
        return self.weight[:, :, start:end, : self.n_radial, :kept_time_modes]

    def _apply_weights(self, coeffs: torch.Tensor, kept_time_modes: int) -> torch.Tensor:
        weight = self._weight_slice(kept_time_modes)
        if self.radial_mixing == "full":
            return torch.einsum("bimlk,iomnlk->bomnk", coeffs, weight)
        return torch.einsum("bimlk,iomlk->bomlk", coeffs, weight)

    def forward(self, x: torch.Tensor, output_shape: Optional[Tuple[int, int, int]] = None):
        batch_size, channels, height, width, time_steps = x.shape
        out_height, out_width, out_time = self._resolve_output_shape(
            (height, width, time_steps), output_shape
        )

        x_ft = self._temporal_fft(x)
        kept_time_modes = min(self.time_n_modes_reduced, x_ft.shape[-1], out_time // 2 + 1)
        out_fft = torch.zeros(
            batch_size,
            self.out_channels,
            out_height,
            out_width,
            out_time // 2 + 1,
            dtype=x_ft.dtype,
            device=x.device,
        )
        if kept_time_modes == 0:
            x_out = torch.fft.irfft(out_fft, n=out_time, dim=-1, norm=self.fft_norm)
            if self.bias is not None:
                x_out = x_out + self.bias
            return x_out

        if self.basis_dtype is not None:
            basis_dtype = self.basis_dtype
        else:
            basis_dtype = x_ft.dtype
        Phi_in, Phi_in_conj = self._get_basis(height, width, x.device, basis_dtype)
        if (out_height, out_width) == (height, width):
            Phi_out = Phi_in
        else:
            Phi_out, _ = self._get_basis(out_height, out_width, x.device, basis_dtype)

        x_kept = x_ft[..., :kept_time_modes]
        x_slices = x_kept.permute(0, 4, 1, 2, 3).reshape(
            batch_size * kept_time_modes,
            channels,
            height,
            width,
        )
        x_flat = x_slices.reshape(batch_size * kept_time_modes, channels, -1)
        coeffs = self._project(x_flat.to(basis_dtype), Phi_in_conj)
        coeffs = coeffs.reshape(batch_size, kept_time_modes, channels, self.m_max, self.n_radial)
        coeffs = coeffs.permute(0, 2, 3, 4, 1).contiguous()

        coeffs_out = self._apply_weights(coeffs, kept_time_modes)
        coeffs_out = coeffs_out.permute(0, 4, 1, 2, 3).reshape(
            batch_size * kept_time_modes,
            self.out_channels,
            self.m_max,
            self.n_radial,
        )
        x_recon = self._reconstruct(coeffs_out, Phi_out, out_height, out_width)
        x_recon = x_recon.reshape(batch_size, kept_time_modes, self.out_channels, out_height, out_width)
        x_recon = x_recon.permute(0, 2, 3, 4, 1).contiguous()
        out_fft[..., :kept_time_modes] = x_recon

        x_out = torch.fft.irfft(out_fft, n=out_time, dim=-1, norm=self.fft_norm)
        if self.bias is not None:
            x_out = x_out + self.bias
        return x_out

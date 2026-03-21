"""
SO2FNO - SO(2) Equivariant Neural Operator
Replaces the default SpectralConv with an SO(2)-equivariant operator
based on Fourier-Bessel bases on a rectangular grid.
"""
from functools import partial

from ..layers.so2_equivariant import SO2EquivariantConv
from .fno import FNO


class SO2FNO(FNO):
    """SO(2)-equivariant FNO.

    This class mirrors FNO but swaps the spectral convolution for an SO(2)-equivariant
    operator using Fourier-Bessel bases. The key SO(2)-specific parameters are:

    Parameters
    ----------
    m_max : int, default 16
        Number of angular modes kept in the centered angular band. This follows
        FNO-style n_modes semantics rather than using max |m| directly.
    n_radial : int, default 16
        Number of radial basis functions per angular frequency.
    orthonormalize : bool, default False
        Whether to orthonormalize bases under the discrete inner product.
    orth_method : {'qr', 'cholesky', 'svd'}, default 'qr'
        Orthonormalization method (SVD fallback is used automatically on failure).
    delta_area : float, default 1.0
        Uniform grid weight for the discrete inner product.
    center : (float, float) or None
        Grid center (cx, cy). Default uses (W/2, H/2).
    R : float or None
        Radial normalization factor. Default uses min(H, W)/2.
    enforce_conjugate_symmetry : bool or None
        If None, uses conjugate symmetry when complex_data is False.
    basis_dtype : torch.dtype or None
        Complex dtype for basis construction (torch.cfloat or torch.cdouble).

    All other parameters are inherited from FNO.
    """

    def __init__(
        self,
        *args,
        m_max: int = 16,
        n_radial: int = 16,
        orthonormalize: bool = False,
        orth_method: str = "qr",
        radial_mixing: str = "full",
        delta_area: float = 1.0,
        center=None,
        R=None,
        enforce_conjugate_symmetry=None,
        basis_dtype=None,
        **kwargs,
    ):
        conv_module = partial(
            SO2EquivariantConv,
            m_max=m_max,
            n_radial=n_radial,
            orthonormalize=orthonormalize,
            orth_method=orth_method,
            radial_mixing=radial_mixing,
            delta_area=delta_area,
            center=center,
            R=R,
            enforce_conjugate_symmetry=enforce_conjugate_symmetry,
            basis_dtype=basis_dtype,
        )
        super().__init__(*args, n_modes=(m_max, n_radial), conv_module=conv_module, **kwargs)

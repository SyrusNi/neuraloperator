from functools import partial

from ..layers.so2_temporal_convolution import SO2TemporalConv
from .fno import FNO


class SO2TimeFNO(FNO):
    """FNO wrapper with SO(2) spatial modes and Fourier temporal modes."""

    def __init__(
        self,
        *args,
        n_modes=None,
        so2_m_max=None,
        so2_n_radial=None,
        time_n_modes=None,
        orthonormalize: bool = False,
        orth_method: str = "qr",
        radial_mixing: str = "full",
        delta_area: float = 1.0,
        center=None,
        R=None,
        basis_dtype=None,
        **kwargs,
    ):
        if n_modes is not None:
            if isinstance(n_modes, int):
                raise ValueError("SO2TimeFNO expects n_modes=(m_max, n_radial, time_n_modes)")
            n_modes = list(n_modes)
            if len(n_modes) != 3:
                raise ValueError("SO2TimeFNO expects n_modes to have length 3")
            if so2_m_max is None:
                so2_m_max = int(n_modes[0])
            if so2_n_radial is None:
                so2_n_radial = int(n_modes[1])
            if time_n_modes is None:
                time_n_modes = int(n_modes[2])

        if None in (so2_m_max, so2_n_radial, time_n_modes):
            raise ValueError(
                "Expected n_modes=(m_max, n_radial, time_n_modes) or explicit so2_m_max/so2_n_radial/time_n_modes"
            )

        conv_module = partial(
            SO2TemporalConv,
            m_max=so2_m_max,
            n_radial=so2_n_radial,
            time_n_modes=time_n_modes,
            orthonormalize=orthonormalize,
            orth_method=orth_method,
            radial_mixing=radial_mixing,
            delta_area=delta_area,
            center=center,
            R=R,
            basis_dtype=basis_dtype,
        )
        super().__init__(
            *args,
            n_modes=(so2_m_max, so2_n_radial, time_n_modes),
            conv_module=conv_module,
            **kwargs,
        )

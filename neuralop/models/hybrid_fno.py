"""
HybridFNO - FNO backbone with a gated SO(2) residual correction branch.

Each layer uses a standard FNO block as the main path. The first `so2_layers`
also add an SO(2)-equivariant correction computed in parallel and gated by a
learnable scalar.
"""
from functools import partial
from typing import Tuple, List, Union, Literal

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers.embeddings import GridEmbeddingND, GridEmbedding2D
from ..layers.spectral_convolution import SpectralConv
from ..layers.fno_block import FNOBlocks
from ..layers.channel_mlp import ChannelMLP
from ..layers.complex import ComplexValued
from ..layers.padding import DomainPadding
from ..layers.so2_equivariant import SO2EquivariantConv
from .base_model import BaseModel

Number = Union[float, int]


class HybridFNO(BaseModel, name="HybridFNO"):
    """FNO backbone with gated SO(2) residual corrections.

    Parameters
    ----------
    so2_layers : int
        Number of initial layers that receive an SO(2) residual correction.
    so2_m_max : int
        Number of angular modes kept in the centered SO2 angular band.
    so2_n_radial : int
        Radial basis count for SO2 blocks.
    so2_max_n_modes : Tuple[int, int] or None
        Maximum modes for SO2 blocks (used for incremental-style schedules).
    fno_n_modes : Tuple[int, ...]
        n_modes for the FNO backbone blocks.
    so2_gate_init : float
        Initial value for the learnable SO(2) residual gate on each corrected layer.
    """

    def __init__(
        self,
        fno_n_modes: Tuple[int, ...],
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_layers: int = 4,
        so2_layers: int = 2,
        so2_m_max: int = 16,
        so2_n_radial: int = 8,
        so2_max_n_modes: Tuple[int, int] = None,
        so2_gate_init: float = 0.0,
        lifting_channel_ratio: Number = 2,
        projection_channel_ratio: Number = 2,
        positional_embedding: Union[str, nn.Module] = "grid",
        non_linearity: nn.Module = F.gelu,
        norm: Literal["ada_in", "group_norm", "instance_norm"] = None,
        complex_data: bool = False,
        use_channel_mlp: bool = True,
        channel_mlp_dropout: float = 0,
        channel_mlp_expansion: float = 0.5,
        channel_mlp_skip: Literal["linear", "identity", "soft-gating", None] = "soft-gating",
        fno_skip: Literal["linear", "identity", "soft-gating", None] = "linear",
        resolution_scaling_factor: Union[Number, List[Number]] = None,
        domain_padding: Union[Number, List[Number]] = None,
        fno_block_precision: str = "full",
        stabilizer: str = None,
        max_n_modes: Tuple[int, ...] = None,
        factorization: str = None,
        rank: float = 1.0,
        fixed_rank_modes: bool = False,
        implementation: str = "factorized",
        decomposition_kwargs: dict = None,
        separable: bool = False,
        preactivation: bool = False,
        # SO2-specific
        so2_orthonormalize: bool = False,
        so2_orth_method: str = "qr",
        so2_radial_mixing: str = "full",
        so2_delta_area: float = 1.0,
        so2_center=None,
        so2_R=None,
        so2_enforce_conjugate_symmetry=None,
        so2_basis_dtype=None,
    ):
        if decomposition_kwargs is None:
            decomposition_kwargs = {}
        super().__init__()

        self.n_dim = len(fno_n_modes)
        self._n_modes = fno_n_modes
        self._so2_n_modes = (so2_m_max, so2_n_radial)

        self.hidden_channels = hidden_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_layers = n_layers
        self.so2_layers = max(0, min(int(so2_layers), n_layers))
        self.so2_gate_init = float(so2_gate_init)

        # init lifting and projection channels
        self.lifting_channel_ratio = lifting_channel_ratio
        self.lifting_channels = int(lifting_channel_ratio * self.hidden_channels)
        self.projection_channel_ratio = projection_channel_ratio
        self.projection_channels = int(projection_channel_ratio * self.hidden_channels)

        self.non_linearity = non_linearity
        self.rank = rank
        self.factorization = factorization
        self.fixed_rank_modes = fixed_rank_modes
        self.implementation = implementation
        self.separable = separable
        self.preactivation = preactivation
        self.stabilizer = stabilizer
        self.norm = norm
        self.channel_mlp_dropout = channel_mlp_dropout
        self.channel_mlp_expansion = channel_mlp_expansion
        self.channel_mlp_skip = channel_mlp_skip
        self.fno_skip = fno_skip
        self.complex_data = complex_data

        # positional embedding
        if positional_embedding == "grid":
            spatial_grid_boundaries = [[0.0, 1.0]] * self.n_dim
            self.positional_embedding = GridEmbeddingND(
                in_channels=self.in_channels,
                dim=self.n_dim,
                grid_boundaries=spatial_grid_boundaries,
            )
        elif isinstance(positional_embedding, GridEmbeddingND) or isinstance(
            positional_embedding, GridEmbedding2D
        ):
            self.positional_embedding = positional_embedding
        elif positional_embedding is None:
            self.positional_embedding = None
        else:
            raise ValueError(
                f"Error: tried to instantiate HybridFNO positional embedding with {positional_embedding},\
                              expected one of 'grid', GridEmbeddingND"
            )

        # domain padding
        if domain_padding is not None and (
            (isinstance(domain_padding, list) and sum(domain_padding) > 0)
            or (isinstance(domain_padding, (float, int)) and domain_padding > 0)
        ):
            self.domain_padding = DomainPadding(
                domain_padding=domain_padding,
                resolution_scaling_factor=resolution_scaling_factor,
            )
        else:
            self.domain_padding = None

        # resolution scaling
        if resolution_scaling_factor is not None:
            if isinstance(resolution_scaling_factor, (float, int)):
                resolution_scaling_factor = [resolution_scaling_factor] * self.n_layers
        self.resolution_scaling_factor = resolution_scaling_factor

        # build FNO backbone used at every layer
        self.fno_blocks = FNOBlocks(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            n_modes=self._n_modes,
            resolution_scaling_factor=resolution_scaling_factor,
            use_channel_mlp=use_channel_mlp,
            channel_mlp_dropout=channel_mlp_dropout,
            channel_mlp_expansion=channel_mlp_expansion,
            non_linearity=non_linearity,
            stabilizer=stabilizer,
            norm=norm,
            preactivation=preactivation,
            fno_skip=fno_skip,
            channel_mlp_skip=channel_mlp_skip,
            complex_data=complex_data,
            max_n_modes=max_n_modes,
            fno_block_precision=fno_block_precision,
            rank=rank,
            fixed_rank_modes=fixed_rank_modes,
            implementation=implementation,
            separable=separable,
            factorization=factorization,
            decomposition_kwargs=decomposition_kwargs,
            conv_module=SpectralConv,
            n_layers=self.n_layers,
        )

        if self.so2_layers > 0:
            so2_conv = partial(
                SO2EquivariantConv,
                m_max=so2_m_max,
                n_radial=so2_n_radial,
                max_n_modes=so2_max_n_modes,
                orthonormalize=so2_orthonormalize,
                orth_method=so2_orth_method,
                radial_mixing=so2_radial_mixing,
                delta_area=so2_delta_area,
                center=so2_center,
                R=so2_R,
                enforce_conjugate_symmetry=so2_enforce_conjugate_symmetry,
                basis_dtype=so2_basis_dtype,
            )
            self.so2_blocks = FNOBlocks(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                n_modes=self._so2_n_modes,
                resolution_scaling_factor=resolution_scaling_factor,
                use_channel_mlp=use_channel_mlp,
                channel_mlp_dropout=channel_mlp_dropout,
                channel_mlp_expansion=channel_mlp_expansion,
                non_linearity=non_linearity,
                stabilizer=stabilizer,
                norm=norm,
                preactivation=preactivation,
                fno_skip=fno_skip,
                channel_mlp_skip=channel_mlp_skip,
                complex_data=complex_data,
                max_n_modes=so2_max_n_modes,
                fno_block_precision=fno_block_precision,
                rank=rank,
                fixed_rank_modes=fixed_rank_modes,
                implementation=implementation,
                separable=separable,
                factorization=factorization,
                decomposition_kwargs=decomposition_kwargs,
                conv_module=so2_conv,
                n_layers=self.so2_layers,
            )
            self.so2_gates = nn.Parameter(
                torch.full((self.so2_layers,), self.so2_gate_init, dtype=torch.float32)
            )
        else:
            self.so2_blocks = None
            self.register_parameter("so2_gates", None)

        # lifting
        lifting_in_channels = self.in_channels
        if self.positional_embedding is not None:
            lifting_in_channels += self.n_dim
        if self.lifting_channels:
            self.lifting = ChannelMLP(
                in_channels=lifting_in_channels,
                out_channels=self.hidden_channels,
                hidden_channels=self.lifting_channels,
                n_layers=2,
                n_dim=self.n_dim,
                non_linearity=non_linearity,
            )
        else:
            self.lifting = ChannelMLP(
                in_channels=lifting_in_channels,
                hidden_channels=self.hidden_channels,
                out_channels=self.hidden_channels,
                n_layers=1,
                n_dim=self.n_dim,
                non_linearity=non_linearity,
            )
        if self.complex_data:
            self.lifting = ComplexValued(self.lifting)

        # projection
        self.projection = ChannelMLP(
            in_channels=self.hidden_channels,
            out_channels=out_channels,
            hidden_channels=self.projection_channels,
            n_layers=2,
            n_dim=self.n_dim,
            non_linearity=non_linearity,
        )
        if self.complex_data:
            self.projection = ComplexValued(self.projection)

    def forward(self, x, output_shape=None, **kwargs):
        if kwargs:
            warnings.warn(
                f"HybridFNO.forward() received unexpected keyword arguments: {list(kwargs.keys())}. "
                "These arguments will be ignored.",
                UserWarning,
                stacklevel=2,
            )

        if output_shape is None:
            output_shape = [None] * self.n_layers
        elif isinstance(output_shape, tuple):
            output_shape = [None] * (self.n_layers - 1) + [output_shape]

        if self.positional_embedding is not None:
            x = self.positional_embedding(x)

        x = self.lifting(x)

        if self.domain_padding is not None:
            x = self.domain_padding.pad(x)

        for layer_idx in range(self.n_layers):
            x_input = x
            x = self.fno_blocks(x_input, layer_idx, output_shape=output_shape[layer_idx])

            if self.so2_blocks is not None and layer_idx < self.so2_layers:
                # Treat the full SO(2) branch as a residual correction on top of
                # the FNO backbone output. gate=0 recovers pure FNO.
                so2_out = self.so2_blocks(x_input, layer_idx, output_shape=output_shape[layer_idx])
                x = x + self.so2_gates[layer_idx] * so2_out

        if self.domain_padding is not None:
            x = self.domain_padding.unpad(x)

        x = self.projection(x)
        return x

    @property
    def n_modes(self):
        return self._n_modes

    @n_modes.setter
    def n_modes(self, n_modes):
        self._n_modes = n_modes
        self.fno_blocks.n_modes = n_modes

    @property
    def so2_n_modes(self):
        return self._so2_n_modes

    @so2_n_modes.setter
    def so2_n_modes(self, n_modes):
        self._so2_n_modes = n_modes
        if self.so2_blocks is not None:
            self.so2_blocks.n_modes = n_modes

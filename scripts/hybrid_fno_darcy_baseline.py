import argparse

import torch

from darcy_baseline_common import add_common_args, run_baseline, validate_common_args
from neuralop.models import HybridFNO


def build_parser():
    parser = argparse.ArgumentParser(description="HybridFNO Darcy baseline.")
    add_common_args(parser, "HybridFNO Darcy baseline.")
    parser.add_argument("--n-modes", type=str, default="12,12")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--norm", type=str, default="batch_norm")
    parser.add_argument("--so2-layers", type=int, default=2)
    parser.add_argument("--so2-m-max", type=int, default=8)
    parser.add_argument("--so2-n-radial", type=int, default=8)
    parser.add_argument("--so2-orthonormalize", action="store_true", default=False)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.n_modes = [int(x) for x in args.n_modes.split(",") if x.strip()]
    if len(args.n_modes) != 2:
        raise ValueError("--n-modes must be two comma-separated integers, e.g. 12,12")
    validate_common_args(args)

    model = HybridFNO(
        fno_n_modes=tuple(args.n_modes),
        hidden_channels=args.hidden_channels,
        in_channels=1,
        out_channels=1,
        n_layers=args.n_layers,
        so2_layers=args.so2_layers,
        so2_m_max=args.so2_m_max,
        so2_n_radial=args.so2_n_radial,
        so2_orthonormalize=args.so2_orthonormalize,
        non_linearity=torch.relu,
        norm=args.norm,
    )
    run_baseline(args, model, model_slug="hybrid_fno_darcy_baseline")


if __name__ == "__main__":
    main()

import argparse

import torch

from darcy_baseline_common import add_common_args, run_baseline, validate_common_args
from neuralop.models import SO2FNO


def build_parser():
    parser = argparse.ArgumentParser(description="SO2FNO Darcy baseline.")
    add_common_args(parser, "SO2FNO Darcy baseline.")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--norm", type=str, default="batch_norm")
    parser.add_argument("--m-max", type=int, default=8)
    parser.add_argument("--n-radial", type=int, default=8)
    parser.add_argument("--orthonormalize", action="store_true", default=False)
    parser.add_argument("--orth-method", type=str, default="qr")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_common_args(args)

    model = SO2FNO(
        in_channels=1,
        out_channels=1,
        hidden_channels=args.hidden_channels,
        n_layers=args.n_layers,
        m_max=args.m_max,
        n_radial=args.n_radial,
        orthonormalize=args.orthonormalize,
        orth_method=args.orth_method,
        non_linearity=torch.relu,
        norm=args.norm,
    )
    run_baseline(args, model, model_slug="so2fno_darcy_baseline")


if __name__ == "__main__":
    main()

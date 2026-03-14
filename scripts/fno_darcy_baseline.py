import argparse

import torch

from darcy_baseline_common import add_common_args, run_baseline, validate_common_args
from neuralop.models import FNO


def build_parser():
    parser = argparse.ArgumentParser(description="FNO Darcy baseline.")
    add_common_args(parser, "FNO Darcy baseline.")
    parser.add_argument("--n-modes", type=str, default="12,12")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--norm", type=str, default="batch_norm")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.n_modes = [int(x) for x in args.n_modes.split(",") if x.strip()]
    if len(args.n_modes) != 2:
        raise ValueError("--n-modes must be two comma-separated integers, e.g. 12,12")
    validate_common_args(args)

    model = FNO(
        n_modes=tuple(args.n_modes),
        hidden_channels=args.hidden_channels,
        in_channels=1,
        out_channels=1,
        n_layers=args.n_layers,
        non_linearity=torch.relu,
        norm=args.norm,
    )
    run_baseline(args, model, model_slug="fno_darcy_baseline")


if __name__ == "__main__":
    main()

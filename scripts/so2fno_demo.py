import math
import torch

from neuralop.models import SO2FNO


def rel_l2(a, b):
    return (a - b).norm() / (b.norm() + 1e-12)


def main():
    torch.manual_seed(0)
    device = torch.device("cpu")

    H, W = 32, 32
    center = ((W - 1) / 2.0, (H - 1) / 2.0)

    # Small model for a quick sanity check
    model = SO2FNO(
        in_channels=1,
        out_channels=1,
        hidden_channels=8,
        n_layers=2,
        m_max=8,
        n_radial=8,
        positional_embedding=None,
        complex_data=False,
        orthonormalize=False,
        center=center,
    ).to(device)

    x = torch.randn(2, 1, H, W, device=device)

    with torch.no_grad():
        y = model(x)

        # 90-degree rotation equivariance test (approximate)
        x_r = torch.rot90(x, k=1, dims=(-2, -1))
        y_r = model(x_r)
        y_rot = torch.rot90(y, k=1, dims=(-2, -1))

        print("output shape:", tuple(y.shape))
        print("rel_l2(rot(model(x)), model(rot(x))):", rel_l2(y_rot, y_r).item())


if __name__ == "__main__":
    main()

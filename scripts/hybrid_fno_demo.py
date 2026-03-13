import torch

from neuralop.models import HybridFNO


def main():
    torch.manual_seed(0)
    device = torch.device("cpu")

    model = HybridFNO(
        fno_n_modes=(8, 8),
        in_channels=1,
        out_channels=1,
        hidden_channels=16,
        n_layers=4,
        so2_layers=2,
        so2_m_max=4,
        so2_n_radial=4,
        so2_max_n_modes=(4, 4),
        so2_orthonormalize=True,
    ).to(device)

    x = torch.randn(2, 1, 16, 16, device=device)
    with torch.no_grad():
        y = model(x)

    print("HybridFNO output shape:", tuple(y.shape))


if __name__ == "__main__":
    main()

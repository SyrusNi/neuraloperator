import torch

from neuralop.models import SO2FNO
from neuralop.data.datasets.darcy import load_darcy_pt
from neuralop.training import AdamW, Trainer
from neuralop import LpLoss, H1Loss


def main():
    torch.manual_seed(0)

    # Data
    train_loader, test_loaders, data_processor = load_darcy_pt(
        n_train=100,
        n_tests=[100, 50],
        batch_size=16,
        test_batch_sizes=[32, 32],
        data_root="data/PDE",
        train_resolution=16,
        test_resolutions=[16, 32],
        encode_input=False,
        encode_output=True,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model
    model = SO2FNO(
        in_channels=1,
        out_channels=1,
        hidden_channels=32,
        n_layers=4,
        m_max=8,
        n_radial=8,
        complex_data=False,
        orthonormalize=False,
    ).to(device)

    # Optimizer / scheduler
    optimizer = AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    # Losses
    l2loss = LpLoss(d=2, p=2)
    h1loss = H1Loss(d=2)

    trainer = Trainer(
        model=model,
        n_epochs=2,
        device=device,
        data_processor=data_processor,
        verbose=True,
    )

    metrics = trainer.train(
        train_loader,
        test_loaders,
        optimizer,
        scheduler,
        training_loss=h1loss,
        eval_losses={"h1": h1loss, "l2": l2loss},
    )

    print("\nFinal eval metrics:", metrics)

    # Inference on a few samples (use 16-res test set)
    model.eval()
    data_processor = data_processor.to(device)
    data_processor.eval()

    test_dataset = test_loaders[16].dataset
    with torch.no_grad():
        for idx in range(3):
            data = test_dataset[idx]
            data = data_processor.preprocess(data, batched=False)
            x = data["x"].unsqueeze(0)
            y = data["y"].unsqueeze(0)

            out = model(x)
            out, _ = data_processor.postprocess(out, data)

            l2 = l2loss(out, y).item()
            h1 = h1loss(out, y).item()
            print(f"sample {idx}: l2={l2:.6f} h1={h1:.6f}")


if __name__ == "__main__":
    main()

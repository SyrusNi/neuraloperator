import torch

from neuralop.models import SO2FNO, FNO
from neuralop.data.datasets.darcy import load_darcy_pt
from neuralop.training import AdamW, Trainer
from neuralop import LpLoss, H1Loss
from neuralop.utils import count_model_params


def train_with_schedule(name, model, device, train_loader, test_loaders, data_processor, schedule):
    print(f"\n=== {name} ===")
    print(f"params: {count_model_params(model)}")

    optimizer = AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=sum(s[2] for s in schedule))

    l2loss = LpLoss(d=2, p=2)
    h1loss = H1Loss(d=2)

    trainer = Trainer(
        model=model,
        n_epochs=1,  # unused in manual loop
        device=device,
        data_processor=data_processor,
        verbose=True,
        eval_interval=1,
    )
    trainer.optimizer = optimizer
    trainer.scheduler = scheduler
    trainer.regularizer = None

    epoch = 0
    eval_losses = {"h1": h1loss, "l2": l2loss}

    for m_max, n_radial, n_epochs in schedule:
        model.n_modes = (m_max, n_radial)
        print(f"\n-- schedule: n_modes=({m_max},{n_radial}) for {n_epochs} epochs --")
        for _ in range(n_epochs):
            train_err, avg_loss, avg_lasso_loss, epoch_train_time = trainer.train_one_epoch(
                epoch, train_loader, h1loss
            )
            trainer.log_training(
                epoch=epoch,
                time=epoch_train_time,
                avg_loss=avg_loss,
                train_err=train_err,
                avg_lasso_loss=avg_lasso_loss,
                lr=optimizer.param_groups[0]["lr"],
            )
            metrics = trainer.evaluate_all(
                epoch=epoch,
                eval_losses=eval_losses,
                test_loaders=test_loaders,
                eval_modes={},
            )
            epoch += 1

    print("Final eval metrics:", metrics)
    return metrics


def main():
    torch.manual_seed(0)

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

    # Schedule: increase m only (n_radial fixed) for SO2FNO, total 20 epochs
    so2_schedule = [
        (2, 8, 3),
        (3, 8, 3),
        (4, 8, 3),
        (5, 8, 3),
        (6, 8, 3),
        (7, 8, 3),
        (8, 8, 2),
    ]

    # Schedule: increase modes uniformly for FNO, total 20 epochs
    fno_schedule = [
        (2, 2, 3),
        (3, 3, 3),
        (4, 4, 3),
        (5, 5, 3),
        (6, 6, 3),
        (7, 7, 3),
        (8, 8, 2),
    ]

    torch.manual_seed(0)
    so2_model = SO2FNO(
        in_channels=1,
        out_channels=1,
        hidden_channels=32,
        n_layers=4,
        m_max=2,
        n_radial=8,
        max_n_modes=(8, 8),
        complex_data=False,
        orthonormalize=True,
    ).to(device)

    so2_metrics = train_with_schedule(
        "SO2FNO (m-only schedule)",
        so2_model,
        device,
        train_loader,
        test_loaders,
        data_processor,
        so2_schedule,
    )

    torch.manual_seed(0)
    fno_model = FNO(
        n_modes=(2, 2),
        max_n_modes=(8, 8),
        hidden_channels=32,
        in_channels=1,
        out_channels=1,
        n_layers=4,
    ).to(device)

    fno_metrics = train_with_schedule(
        "FNO (uniform schedule)",
        fno_model,
        device,
        train_loader,
        test_loaders,
        data_processor,
        fno_schedule,
    )

    print("\n=== Comparison (lower is better) ===")
    for key in ["16_h1", "16_l2", "32_h1", "32_l2"]:
        so2_val = so2_metrics.get(key)
        fno_val = fno_metrics.get(key)
        print(f"{key}: SO2FNO={so2_val} | FNO={fno_val}")


if __name__ == "__main__":
    main()

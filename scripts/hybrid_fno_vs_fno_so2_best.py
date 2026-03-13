import torch

from neuralop.models import FNO, SO2FNO, HybridFNO
from neuralop.data.datasets.darcy import load_darcy_pt
from neuralop.training import AdamW, Trainer
from neuralop import LpLoss, H1Loss
from neuralop.utils import count_model_params


def expand_schedule(schedule):
    per_epoch = []
    for m0, m1, n_epochs in schedule:
        per_epoch.extend([(m0, m1)] * n_epochs)
    return per_epoch


def train_with_schedule(name, model, device, train_loader, test_loaders, data_processor, so2_schedule=None, fno_schedule=None):
    print(f"\n=== {name} ===")
    print(f"params: {count_model_params(model)}")

    optimizer = AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    total_epochs = len(so2_schedule) if so2_schedule is not None else len(fno_schedule)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    l2loss = LpLoss(d=2, p=2)
    h1loss = H1Loss(d=2)

    trainer = Trainer(
        model=model,
        n_epochs=1,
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

    for _ in range(total_epochs):
        if so2_schedule is not None:
            so2_m, so2_l = so2_schedule[epoch]
            if hasattr(model, "so2_n_modes"):
                model.so2_n_modes = (so2_m, so2_l)
            elif hasattr(model, "n_modes"):
                model.n_modes = (so2_m, so2_l)
        if fno_schedule is not None and hasattr(model, "n_modes"):
            fno_m, fno_l = fno_schedule[epoch]
            model.n_modes = (fno_m, fno_l)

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

    # Best schedule from prior run (20 epochs)
    so2_schedule = expand_schedule([
        (2, 8, 3),
        (3, 8, 3),
        (4, 8, 3),
        (5, 8, 3),
        (6, 8, 3),
        (7, 8, 3),
        (8, 8, 2),
    ])
    fno_schedule = expand_schedule([
        (2, 2, 3),
        (3, 3, 3),
        (4, 4, 3),
        (5, 5, 3),
        (6, 6, 3),
        (7, 7, 3),
        (8, 8, 2),
    ])

    # SO2FNO baseline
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
        "SO2FNO (best schedule)",
        so2_model,
        device,
        train_loader,
        test_loaders,
        data_processor,
        so2_schedule=so2_schedule,
        fno_schedule=None,
    )

    # FNO baseline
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
        "FNO (best schedule)",
        fno_model,
        device,
        train_loader,
        test_loaders,
        data_processor,
        so2_schedule=None,
        fno_schedule=fno_schedule,
    )

    # HybridFNO: first 2 layers SO2, last 2 layers FNO
    torch.manual_seed(0)
    hybrid_model = HybridFNO(
        fno_n_modes=(2, 2),
        in_channels=1,
        out_channels=1,
        hidden_channels=32,
        n_layers=4,
        so2_layers=2,
        so2_m_max=2,
        so2_n_radial=8,
        so2_max_n_modes=(8, 8),
        so2_orthonormalize=True,
    ).to(device)

    hybrid_metrics = train_with_schedule(
        "HybridFNO (best schedule)",
        hybrid_model,
        device,
        train_loader,
        test_loaders,
        data_processor,
        so2_schedule=so2_schedule,
        fno_schedule=fno_schedule,
    )

    print("\n=== Comparison (lower is better) ===")
    for key in ["16_h1", "16_l2", "32_h1", "32_l2"]:
        so2_val = so2_metrics.get(key)
        fno_val = fno_metrics.get(key)
        hyb_val = hybrid_metrics.get(key)
        print(f"{key}: SO2FNO={so2_val} | FNO={fno_val} | Hybrid={hyb_val}")


if __name__ == "__main__":
    main()

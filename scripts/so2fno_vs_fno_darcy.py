import torch

from neuralop.models import SO2FNO, FNO
from neuralop.data.datasets.darcy import load_darcy_pt
from neuralop.training import AdamW, Trainer
from neuralop.training.incremental import IncrementalFNOTrainer
from neuralop import LpLoss, H1Loss
from neuralop.utils import count_model_params


def run_model(name, model, device, train_loader, test_loaders, data_processor, incremental=False):
    print(f"\n=== {name} ===")
    print(f"params: {count_model_params(model)}")

    optimizer = AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    l2loss = LpLoss(d=2, p=2)
    h1loss = H1Loss(d=2)

    if incremental:
        trainer = IncrementalFNOTrainer(
            model=model,
            n_epochs=2,
            device=device,
            data_processor=data_processor,
            verbose=True,
            incremental_loss_gap=False,
            incremental_grad=True,
            incremental_grad_eps=0.9999,
            incremental_loss_eps=0.001,
            incremental_buffer=5,
            incremental_max_iter=1,
            incremental_grad_max_iter=2,
        )
    else:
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

    # SO2FNO
    torch.manual_seed(0)
    so2_model = SO2FNO(
        in_channels=1,
        out_channels=1,
        hidden_channels=32,
        n_layers=4,
        m_max=2,
        n_radial=2,
        max_n_modes=(8, 8),
        complex_data=False,
        orthonormalize=False,
    ).to(device)

    so2_metrics = run_model("SO2FNO (incremental)", so2_model, device, train_loader, test_loaders, data_processor, incremental=True)

    # FNO baseline (non-incremental, same training schedule)
    torch.manual_seed(0)
    fno_model = FNO(
        n_modes=(2, 2),
        max_n_modes=(8, 8),
        hidden_channels=32,
        in_channels=1,
        out_channels=1,
        n_layers=4,
    ).to(device)

    fno_metrics = run_model("FNO (incremental)", fno_model, device, train_loader, test_loaders, data_processor, incremental=True)

    print("\n=== Comparison (lower is better) ===")
    for key in ["16_h1", "16_l2", "32_h1", "32_l2"]:
        so2_val = so2_metrics.get(key)
        fno_val = fno_metrics.get(key)
        print(f"{key}: SO2FNO={so2_val} | FNO={fno_val}")


if __name__ == "__main__":
    main()

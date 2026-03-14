import argparse
import os
import subprocess
from datetime import datetime
from typing import List

import torch
from torch.utils.data import DataLoader

from neuralop.data.datasets.darcy import DarcyDataset
from neuralop.losses.data_losses import LpLoss
from neuralop.models import HybridFNO
from neuralop.training import AdamW, Trainer

try:
    import wandb
except Exception:
    wandb = None

try:
    from tqdm import trange
except Exception:
    def trange(n, **kwargs):  # type: ignore
        return range(n)


def parse_int_list(value: str) -> List[int]:
    if isinstance(value, list):
        return value
    return [int(x) for x in value.split(",") if str(x).strip()]


def build_loaders(args):
    dataset = DarcyDataset(
        root_dir=args.data_root,
        n_train=args.n_train,
        n_tests=[args.n_test] * len(args.test_resolutions),
        batch_size=args.batch_size,
        test_batch_sizes=[args.test_batch_size] * len(args.test_resolutions),
        train_resolution=args.train_resolution,
        test_resolutions=args.test_resolutions,
        encode_input=args.encode_input,
        encode_output=args.encode_output,
        download=args.download,
        channel_dim=1,
        encoding="channel-wise",
    )

    train_loader = DataLoader(
        dataset.train_db,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
    )

    test_loaders = {}
    for res in args.test_resolutions:
        test_loaders[res] = DataLoader(
            dataset.test_dbs[res],
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=False,
        )

    return train_loader, test_loaders, dataset.data_processor


def main():
    parser = argparse.ArgumentParser(description="HybridFNO Darcy baseline.")
    parser.add_argument("--data-root", type=str, default="data/PDE")
    parser.add_argument("--train-resolution", type=int, default=421)
    parser.add_argument("--test-resolutions", type=parse_int_list, default=[421])
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--test-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--encode-input", action="store_true", default=False)
    parser.add_argument("--encode-output", action="store_true", default=True)

    parser.add_argument("--n-modes", type=parse_int_list, default=[12, 12])
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--norm", type=str, default="batch_norm")
    parser.add_argument("--so2-layers", type=int, default=2)
    parser.add_argument("--so2-m-max", type=int, default=8)
    parser.add_argument("--so2-n-radial", type=int, default=8)
    parser.add_argument("--so2-orthonormalize", action="store_true", default=False)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-step", type=int, default=100)
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="neuraloperator")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-mode", type=str, default="online")
    parser.add_argument("--save-model-dir", type=str, default="models/hybrid_fno")
    parser.add_argument("--save-model-name", type=str, default=None)

    args = parser.parse_args()

    if len(args.n_modes) != 2:
        raise ValueError("--n-modes must be two comma-separated integers, e.g. 12,12")
    if len(args.test_resolutions) == 0:
        raise ValueError("--test-resolutions must be a comma-separated list, e.g. 421")

    train_loader, test_loaders, data_processor = build_loaders(args)

    if args.wandb:
        if wandb is None:
            raise RuntimeError("wandb is not installed but --wandb was set.")
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            mode=args.wandb_mode,
            config=vars(args),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"Device: {device} | GPU: None")
    try:
        if torch.cuda.is_available():
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                util, mem_used, mem_total = result.stdout.strip().split(",")[:3]
                print(
                    f"GPU util: {util.strip()}% | "
                    f"mem: {mem_used.strip()} / {mem_total.strip()} MiB"
                )
            else:
                print("GPU util: nvidia-smi unavailable or returned no data")
    except Exception as exc:
        print(f"GPU util: failed to query ({exc})")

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
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=args.lr_gamma
    )

    rel_l2 = LpLoss(d=2, p=2, reduction="mean")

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

    eval_losses = {"rel_l2": rel_l2}
    eval_modes = {}

    pbar = trange(args.epochs, desc="Epochs")
    global_step = 0
    for epoch in pbar:
        trainer.on_epoch_start(epoch)
        model.train()
        if data_processor:
            data_processor.train()

        train_err = 0.0
        avg_loss = 0.0
        n_samples = 0
        trainer.n_samples = 0

        for idx, sample in enumerate(train_loader):
            loss = trainer.train_one_batch(idx, sample, rel_l2)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            train_err += loss.item()
            avg_loss += loss.item()
            n_samples += 1

            if args.wandb and wandb is not None:
                wandb.log(
                    {"train/loss": loss.item(), "epoch": epoch, "step": global_step},
                    step=global_step,
                )
            global_step += 1

        train_err /= max(1, len(train_loader))
        avg_loss /= max(1, n_samples)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(train_err)
        else:
            scheduler.step()

        metrics = trainer.evaluate_all(
            epoch=epoch,
            eval_losses=eval_losses,
            test_loaders=test_loaders,
            eval_modes=eval_modes,
        )

        if hasattr(pbar, "set_postfix"):
            first_res = args.test_resolutions[0]
            key = f"{first_res}_rel_l2"
            pbar.set_postfix(
                train_err=f"{train_err:.4f}",
                test_rel_l2=f"{metrics.get(key):.4f}" if key in metrics else "n/a",
            )
        if args.wandb and wandb is not None:
            wandb.log(
                {"train/epoch_loss": avg_loss, "epoch": epoch, "step": global_step},
                step=global_step,
            )

    if args.wandb and wandb is not None:
        wandb.finish()

    os.makedirs(args.save_model_dir, exist_ok=True)
    if args.save_model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.save_model_name = f"hybrid_fno_darcy_baseline_{timestamp}.pt"
    save_path = os.path.join(args.save_model_dir, args.save_model_name)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": vars(args),
        },
        save_path,
    )
    print(f"Saved model to {save_path}")


if __name__ == "__main__":
    main()

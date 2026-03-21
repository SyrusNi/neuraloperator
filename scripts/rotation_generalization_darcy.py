import argparse
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from darcy_baseline_common import (
    add_common_args,
    collect_device_info,
    create_run_dir,
    finish_wandb,
    init_wandb,
    print_device_info,
    save_json,
)
from neuralop import H1Loss
from neuralop.data.datasets.darcy import DarcyDataset
from neuralop.losses.data_losses import LpLoss
from neuralop.models import FNO, HybridFNO, SO2FNO
from neuralop.training import AdamW, Trainer
from neuralop.utils import count_model_params

try:
    from tqdm import trange
except Exception:
    def trange(n, **kwargs):  # type: ignore
        return range(n)

try:
    import wandb
except Exception:
    wandb = None


def parse_int_list(value: str) -> List[int]:
    if isinstance(value, list):
        return value
    return [int(x) for x in value.split(",") if str(x).strip()]


class RotatedDarcyDataset(Dataset):
    def __init__(self, base_dataset: Dataset, rotations: Sequence[int]):
        self.base_dataset = base_dataset
        self.rotations = [int(r) % 4 for r in rotations]
        if not self.rotations:
            raise ValueError("rotations must not be empty")

    def __len__(self):
        return len(self.base_dataset) * len(self.rotations)

    def __getitem__(self, index):
        base_idx = index % len(self.base_dataset)
        rot = self.rotations[index // len(self.base_dataset)]
        sample = self.base_dataset[base_idx]
        return {
            "x": torch.rot90(sample["x"], k=rot, dims=(-2, -1)).clone(),
            "y": torch.rot90(sample["y"], k=rot, dims=(-2, -1)).clone(),
        }


def build_parser():
    parser = argparse.ArgumentParser(description="Rotation generalization experiment on Darcy.")
    add_common_args(parser, "Rotation generalization experiment on Darcy.")
    parser.add_argument("--model", type=str, choices=["fno", "so2fno", "hybrid"], default="fno")
    parser.add_argument("--n-modes", type=str, default="12,12")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--norm", type=str, default="batch_norm")
    parser.add_argument("--m-max", type=int, default=16)
    parser.add_argument("--n-radial", type=int, default=8)
    parser.add_argument("--orthonormalize", action="store_true", default=False)
    parser.add_argument("--orth-method", type=str, default="qr")
    parser.add_argument("--so2-layers", type=int, default=2)
    parser.add_argument("--train-rotations", type=parse_int_list, default=[0])
    parser.add_argument("--eval-rotations", type=parse_int_list, default=[0, 1, 2, 3])
    parser.add_argument("--equivariance-test-samples", type=int, default=32)
    return parser


def validate_args(args):
    if len(args.test_resolutions) != 1:
        raise ValueError("Use exactly one test resolution for this experiment.")
    if len(args.n_modes) != 2:
        raise ValueError("--n-modes must contain two integers")


def build_model(args):
    if args.model == "fno":
        return FNO(
            n_modes=tuple(args.n_modes),
            hidden_channels=args.hidden_channels,
            in_channels=1,
            out_channels=1,
            n_layers=args.n_layers,
            non_linearity=torch.relu,
            norm=args.norm,
        )
    if args.model == "so2fno":
        return SO2FNO(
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
    return HybridFNO(
        fno_n_modes=tuple(args.n_modes),
        hidden_channels=args.hidden_channels,
        in_channels=1,
        out_channels=1,
        n_layers=args.n_layers,
        so2_layers=args.so2_layers,
        so2_m_max=args.m_max,
        so2_n_radial=args.n_radial,
        so2_orthonormalize=args.orthonormalize,
        non_linearity=torch.relu,
        norm=args.norm,
    )


def build_datasets_and_processor(args):
    dataset = DarcyDataset(
        root_dir=args.data_root,
        n_train=args.n_train,
        n_tests=[args.n_test],
        batch_size=args.batch_size,
        test_batch_sizes=[args.test_batch_size],
        train_resolution=args.train_resolution,
        test_resolutions=args.test_resolutions,
        encode_input=args.encode_input,
        encode_output=args.encode_output,
        download=args.download,
        channel_dim=1,
        encoding="channel-wise",
    )

    train_dataset = RotatedDarcyDataset(dataset.train_db, args.train_rotations)
    test_dataset = dataset.test_dbs[args.test_resolutions[0]]
    eval_datasets = {
        rot: RotatedDarcyDataset(test_dataset, [rot]) for rot in args.eval_rotations
    }
    return train_dataset, eval_datasets, dataset.data_processor


def build_loaders(args):
    train_dataset, eval_datasets, data_processor = build_datasets_and_processor(args)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
    )
    eval_loaders = {
        rot: DataLoader(
            ds,
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=False,
        )
        for rot, ds in eval_datasets.items()
    }
    return train_loader, eval_loaders, data_processor


def preprocess_batch(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {"x": batch["x"], "y": batch["y"]}


def evaluate_rotation_loaders(
    trainer: Trainer,
    eval_loaders: Dict[int, DataLoader],
    rel_l2: LpLoss,
    h1: H1Loss,
) -> Dict[str, float]:
    metrics = {}
    for rot, loader in eval_loaders.items():
        result = trainer.evaluate(
            {"rel_l2": rel_l2, "h1": h1},
            loader,
            log_prefix=f"rot{rot}",
        )
        metrics.update({k: float(v) for k, v in result.items()})
    return metrics


def forward_with_processor(
    model,
    data_processor,
    sample: Dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    proc = {"x": sample["x"].to(device), "y": sample["y"].to(device)}
    if data_processor is not None:
        proc = data_processor.preprocess(proc)
    out = model(proc["x"])
    if data_processor is not None:
        out, _ = data_processor.postprocess(out, proc)
    return out


def compute_equivariance_error(
    model,
    data_processor,
    dataset: Dataset,
    device: torch.device,
    rotations: Iterable[int],
    max_samples: int,
) -> Dict[str, float]:
    model.eval()
    if data_processor is not None:
        data_processor.eval()

    errors = {int(rot): [] for rot in rotations}
    n_samples = min(len(dataset), max_samples)
    with torch.no_grad():
        for idx in range(n_samples):
            sample = dataset[idx]
            base = {"x": sample["x"].unsqueeze(0), "y": sample["y"].unsqueeze(0)}
            base_out = forward_with_processor(model, data_processor, base, device)
            for rot in rotations:
                rot = int(rot) % 4
                if rot == 0:
                    continue
                rotated = {
                    "x": torch.rot90(base["x"], k=rot, dims=(-2, -1)),
                    "y": torch.rot90(base["y"], k=rot, dims=(-2, -1)),
                }
                rotated_out = forward_with_processor(model, data_processor, rotated, device)
                expected = torch.rot90(base_out, k=rot, dims=(-2, -1))
                error = (rotated_out - expected).norm() / (rotated_out.norm() + 1e-12)
                errors[rot].append(float(error.item()))

    summary = {}
    all_values = []
    for rot, values in errors.items():
        if rot == 0:
            continue
        if values:
            summary[f"eq_rot{rot}"] = float(sum(values) / len(values))
            all_values.extend(values)
    if all_values:
        summary["eq_mean"] = float(sum(all_values) / len(all_values))
    return summary


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.n_modes = parse_int_list(args.n_modes)
    validate_args(args)

    model_slug = f"{args.model}_rotation_generalization"
    run_dir = create_run_dir(args.run_dir, model_slug)
    train_loader, eval_loaders, data_processor = build_loaders(args)
    device_info = collect_device_info()
    print_device_info(device_info)

    init_wandb(args, model_slug)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=args.lr_gamma
    )
    rel_l2 = LpLoss(d=2, p=2, reduction="mean")
    h1 = H1Loss(d=2)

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
    trainer.model = trainer.model.to(device)
    if trainer.data_processor is not None:
        data_processor_device = getattr(trainer.data_processor, "device", None)
        if data_processor_device != device:
            trainer.data_processor = trainer.data_processor.to(device)

    eval_base_dataset = next(iter(eval_loaders.values())).dataset.base_dataset

    epoch_history = []
    total_start = time.perf_counter()

    for epoch in trange(args.epochs, desc="Epochs"):
        trainer.on_epoch_start(epoch)
        trainer.model.train()
        if trainer.data_processor:
            trainer.data_processor.train()

        train_losses = []
        batch_times = []
        trainer.n_samples = 0

        for idx, sample in enumerate(train_loader):
            batch = preprocess_batch(sample)
            batch_start = time.perf_counter()
            loss = trainer.train_one_batch(idx, batch, rel_l2)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_times.append(time.perf_counter() - batch_start)
            train_losses.append(loss.item())

        scheduler.step()

        rotation_metrics = evaluate_rotation_loaders(trainer, eval_loaders, rel_l2, h1)
        equiv_metrics = compute_equivariance_error(
            trainer.model,
            trainer.data_processor,
            eval_base_dataset,
            device,
            args.eval_rotations,
            args.equivariance_test_samples,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": float(sum(train_losses) / max(1, len(train_losses))),
            "avg_batch_time_sec": float(sum(batch_times) / max(1, len(batch_times))),
            "lr": optimizer.param_groups[0]["lr"],
        }
        epoch_record.update(rotation_metrics)
        epoch_record.update(equiv_metrics)
        epoch_history.append(epoch_record)

        if args.wandb and wandb is not None:
            wandb.log({f"train/{k}": v for k, v in epoch_record.items()}, step=epoch)

    total_time = time.perf_counter() - total_start
    final_metrics = epoch_history[-1] if epoch_history else {}
    checkpoint_path = run_dir / (args.save_model_name or f"{model_slug}.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": vars(args),
            "device_info": device_info,
            "final_metrics": final_metrics,
        },
        checkpoint_path,
    )

    payload = {
        "model_slug": model_slug,
        "model_class": model.__class__.__name__,
        "param_count": count_model_params(model),
        "config": vars(args),
        "device_info": device_info,
        "train_rotations": args.train_rotations,
        "eval_rotations": args.eval_rotations,
        "total_time_sec": total_time,
        "final_metrics": final_metrics,
        "epoch_history": epoch_history,
        "checkpoint_path": checkpoint_path,
    }
    save_json(Path(run_dir) / args.metrics_name, payload)
    finish_wandb()


if __name__ == "__main__":
    main()

import inspect
import time
from pathlib import Path
from typing import Any, Dict, List, Union

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

from neuralop import H1Loss
from neuralop.data.datasets import load_navier_stokes_3d_pt
from neuralop.losses.data_losses import LpLoss
from neuralop.training import AdamW, Trainer
from neuralop.utils import count_model_params
from scripts.darcy_baseline_common import (
    collect_device_info,
    create_run_dir,
    finish_wandb,
    init_wandb,
    print_device_info,
    save_json,
    trange,
    wandb,
)


DEFAULT_TRAIN_FILENAME = "ns_V1e-3_N5000_T50_train.pt"
DEFAULT_TEST_FILENAME = "ns_V1e-3_N5000_T50_test.pt"


def _resolve_repo_path(value: Union[str, Path]) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def resolve_split_paths(args):
    data_root = _resolve_repo_path(getattr(args, "data_root", "data/PDE/NS_3d"))
    train_path = getattr(args, "train_path", None)
    if train_path is None:
        train_path = data_root / DEFAULT_TRAIN_FILENAME
    else:
        train_path = _resolve_repo_path(train_path)

    raw_test_paths = _ensure_list(getattr(args, "test_paths", None))
    if not raw_test_paths:
        raw_test_paths = [data_root / DEFAULT_TEST_FILENAME]
    test_paths = [
        path if isinstance(path, Path) and path.is_absolute() else _resolve_repo_path(path)
        for path in raw_test_paths
    ]
    return train_path, test_paths


def validate_common_args(args) -> None:
    _, test_paths = resolve_split_paths(args)
    if len(test_paths) == 0:
        raise ValueError("At least one test path is required.")
    if getattr(args, "n_train", None) is not None and args.n_train <= 0:
        raise ValueError("n_train must be positive when set.")
    if getattr(args, "n_test", None) is not None and args.n_test <= 0:
        raise ValueError("n_test must be positive when set.")


def build_loaders(args):
    train_path, test_paths = resolve_split_paths(args)
    args.train_path = train_path.as_posix()
    args.test_paths = [path.as_posix() for path in test_paths]

    n_tests = None
    if getattr(args, "n_test", None) is not None:
        n_tests = [args.n_test] * len(test_paths)

    train_loader, test_loaders, data_processor = load_navier_stokes_3d_pt(
        batch_size=args.batch_size,
        test_batch_sizes=[args.test_batch_size] * len(test_paths),
        train_path=train_path,
        test_paths=test_paths,
        n_train=getattr(args, "n_train", None),
        n_tests=n_tests,
        encode_input=getattr(args, "encode_input", False),
        encode_output=getattr(args, "encode_output", True),
        num_workers=getattr(args, "num_workers", 0),
        fit_batch_size=getattr(args, "fit_batch_size", 32),
    )
    return train_loader, test_loaders, data_processor


def run_baseline(args, model, model_slug: str) -> Dict[str, Any]:
    validate_common_args(args)
    run_dir = create_run_dir(args.run_dir, model_slug)
    train_loader, test_loaders, data_processor = build_loaders(args)
    device_info = collect_device_info()
    print_device_info(device_info)

    init_wandb(args, model_slug)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    adamw_kwargs = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    if hasattr(args, "adamw_betas") and args.adamw_betas is not None:
        adamw_kwargs["betas"] = tuple(args.adamw_betas)
    if hasattr(args, "adamw_eps") and args.adamw_eps is not None:
        adamw_kwargs["eps"] = args.adamw_eps
    adamw_signature = inspect.signature(AdamW)
    supported_adamw_kwargs = {
        key: value for key, value in adamw_kwargs.items() if key in adamw_signature.parameters
    }
    optimizer = AdamW(model.parameters(), **supported_adamw_kwargs)

    scheduler_name = getattr(args, "scheduler", "step")
    if scheduler_name is None or str(scheduler_name).lower() == "none":
        scheduler = None
    elif str(scheduler_name).lower() == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_step, gamma=args.lr_gamma
        )
    else:
        raise ValueError(
            f"Unsupported scheduler={scheduler_name!r}. Expected one of ['none', 'step']."
        )

    train_rel_l2 = LpLoss(d=3, p=2, reduction="mean")
    eval_rel_l2 = LpLoss(d=3, p=2, reduction="sum")
    h1 = H1Loss(d=3)
    training_loss_name = getattr(args, "training_loss", "rel_l2")
    if training_loss_name == "rel_l2":
        training_loss = train_rel_l2
    elif training_loss_name == "h1":
        training_loss = h1
    else:
        raise ValueError(
            f"Unsupported training_loss={training_loss_name!r}. "
            "Expected one of ['rel_l2', 'h1']."
        )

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

    epoch_history = []
    pbar = trange(args.epochs, desc="Epochs")
    global_step = 0
    total_start = time.perf_counter()

    for epoch in pbar:
        trainer.on_epoch_start(epoch)
        model.train()
        if data_processor:
            data_processor.train()

        train_err = 0.0
        avg_loss = 0.0
        n_samples = 0
        trainer.n_samples = 0
        batch_times = []

        for idx, sample in enumerate(train_loader):
            batch_start = time.perf_counter()
            loss = trainer.train_one_batch(idx, sample, training_loss)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_times.append(time.perf_counter() - batch_start)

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

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(train_err)
            else:
                scheduler.step()

        eval_start = time.perf_counter()
        metrics = trainer.evaluate_all(
            epoch=epoch,
            eval_losses={"rel_l2": eval_rel_l2, "h1": h1},
            test_loaders=test_loaders,
            eval_modes={},
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        eval_time = time.perf_counter() - eval_start
        epoch_time = sum(batch_times)
        max_memory_mib = None
        if device.type == "cuda":
            max_memory_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            torch.cuda.reset_peak_memory_stats(device)

        epoch_record = {
            "epoch": epoch,
            "train_err": train_err,
            "avg_loss": avg_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "avg_batch_time_sec": sum(batch_times) / max(1, len(batch_times)),
            "train_loop_time_sec": epoch_time,
            "eval_time_sec": eval_time,
            "max_memory_mib": max_memory_mib,
        }
        epoch_record.update({k: float(v) for k, v in metrics.items()})
        epoch_history.append(epoch_record)

        if hasattr(pbar, "set_postfix"):
            first_loader_name = next(iter(test_loaders.keys()))
            postfix = {
                "train_err": f"{train_err:.4f}",
                "rel_l2": f"{metrics.get(f'{first_loader_name}_rel_l2', float('nan')):.4f}",
                "h1": f"{metrics.get(f'{first_loader_name}_h1', float('nan')):.4f}",
            }
            pbar.set_postfix(postfix)

        if args.wandb and wandb is not None:
            wandb.log(
                {
                    "train/epoch_loss": avg_loss,
                    "train/epoch_err": train_err,
                    "timing/avg_batch_time_sec": epoch_record["avg_batch_time_sec"],
                    "timing/eval_time_sec": eval_time,
                    "epoch": epoch,
                    "step": global_step,
                    **{f"eval/{k}": float(v) for k, v in metrics.items()},
                },
                step=global_step,
            )

    total_time = time.perf_counter() - total_start
    final_metrics = epoch_history[-1].copy() if epoch_history else {}
    checkpoint_name = args.save_model_name or f"{model_slug}.pt"
    checkpoint_path = run_dir / checkpoint_name

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": vars(args),
            "device_info": device_info,
            "final_metrics": final_metrics,
        },
        checkpoint_path,
    )

    results = {
        "model_slug": model_slug,
        "model_class": model.__class__.__name__,
        "param_count": count_model_params(model),
        "run_dir": run_dir,
        "checkpoint_path": checkpoint_path,
        "device_info": device_info,
        "config": vars(args),
        "total_time_sec": total_time,
        "final_metrics": final_metrics,
        "epoch_history": epoch_history,
    }
    save_json(run_dir / args.metrics_name, results)
    finish_wandb()

    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Saved metrics to {run_dir / args.metrics_name}")
    return results

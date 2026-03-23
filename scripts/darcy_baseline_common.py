import inspect
import json
import subprocess
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from neuralop import H1Loss
from neuralop.data.datasets.darcy import DarcyDataset
from neuralop.losses.data_losses import LpLoss
from neuralop.training import AdamW, Trainer
from neuralop.utils import count_model_params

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


def add_common_args(parser: ArgumentParser, description: str) -> None:
    parser.description = description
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
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--save-model-name", type=str, default=None)
    parser.add_argument("--metrics-name", type=str, default="metrics.json")


def validate_common_args(args) -> None:
    if len(args.test_resolutions) == 0:
        raise ValueError("--test-resolutions must be a comma-separated list, e.g. 421")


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


def _serialize(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize(v) for v in value]
    if isinstance(value, tuple):
        return [_serialize(v) for v in value]
    return value


def create_run_dir(run_dir: str, model_slug: str) -> Path:
    if run_dir is not None:
        path = Path(run_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = Path("experiments") / f"{timestamp}-{model_slug}"
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except PermissionError:
        fallback = Path("models_local") / "experiments" / path.name
        fallback.mkdir(parents=True, exist_ok=True)
        print(f"run_dir fallback: {path} is not writable, using {fallback}")
        return fallback


def query_nvidia_smi() -> Dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return {"available": False, "error": "nvidia-smi not found"}
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    if result.returncode != 0:
        return {
            "available": False,
            "error": result.stderr.strip() or f"returncode={result.returncode}",
        }

    rows = []
    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 4:
            rows.append(
                {
                    "name": parts[0],
                    "utilization_gpu_percent": parts[1],
                    "memory_used_mib": parts[2],
                    "memory_total_mib": parts[3],
                }
            )
    return {"available": True, "gpus": rows}


def collect_device_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "nvidia_smi": query_nvidia_smi(),
    }
    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["devices"] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            info["devices"].append(
                {
                    "index": idx,
                    "name": torch.cuda.get_device_name(idx),
                    "capability": list(torch.cuda.get_device_capability(idx)),
                    "total_memory_gib": round(props.total_memory / (1024 ** 3), 2),
                }
            )
    else:
        info["device"] = "cpu"
    return info


def print_device_info(device_info: Dict[str, Any]) -> None:
    print(f"torch: {device_info['torch_version']}")
    print(
        f"cuda_available: {device_info['cuda_available']} | "
        f"device_count: {device_info['cuda_device_count']}"
    )
    nvidia_smi = device_info["nvidia_smi"]
    if nvidia_smi.get("available"):
        for gpu in nvidia_smi.get("gpus", []):
            print(
                "nvidia-smi: "
                f"{gpu['name']} | util {gpu['utilization_gpu_percent']}% | "
                f"mem {gpu['memory_used_mib']} / {gpu['memory_total_mib']} MiB"
            )
    else:
        print(f"nvidia-smi: unavailable ({nvidia_smi.get('error', 'unknown error')})")


def init_wandb(args, model_slug: str) -> None:
    if not args.wandb:
        return
    if wandb is None:
        raise RuntimeError("wandb is not installed but --wandb was set.")
    run_name = args.wandb_run_name or model_slug
    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=run_name,
        mode=args.wandb_mode,
        config=vars(args),
    )


def finish_wandb() -> None:
    if wandb is not None and wandb.run is not None:
        wandb.finish()


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(_serialize(payload), f, indent=2, sort_keys=True)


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

    train_rel_l2 = LpLoss(d=2, p=2, reduction="mean")
    eval_rel_l2 = LpLoss(d=2, p=2, reduction="sum")
    h1 = H1Loss(d=2)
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
            first_res = args.test_resolutions[0]
            postfix = {
                "train_err": f"{train_err:.4f}",
                "rel_l2": f"{metrics.get(f'{first_res}_rel_l2', float('nan')):.4f}",
                "h1": f"{metrics.get(f'{first_res}_h1', float('nan')):.4f}",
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

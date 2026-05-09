"""Run an Optuna sweep for Navier-Stokes 2D JSON configs.

The default search space is tuned for the current 128 gated-hybrid setup:

- keep `so2.layers=1`
- keep `radial_mixing` unchanged
- keep `weight_decay` and `step_size` unchanged from the JSON config
- search conservative SO(2) mode counts, gate init, and selected optimizer/scheduler knobs
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]
if SCRIPT_DIR.as_posix() not in sys.path:
    sys.path.insert(0, SCRIPT_DIR.as_posix())
if REPO_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, REPO_ROOT.as_posix())

try:
    import optuna
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Optuna is not installed. Install it with `pip install optuna` or refresh the project environment."
    ) from exc

from train_navier_stokes_2d_from_json import train_navier_stokes_payload, write_metrics_file

SO2_MODE_PAIR_CHOICES = [
    "8x6",
    "8x8",
    "10x6",
    "10x8",
    "10x10",
    "12x6",
    "12x8",
    "12x10",
    "12x12",
    "14x6",
    "14x8",
    "14x10",
    "14x12",
]


def build_search_distributions() -> dict[str, "optuna.distributions.BaseDistribution"]:
    return {
        "so2_mode_pair": optuna.distributions.CategoricalDistribution(SO2_MODE_PAIR_CHOICES),
        "so2_gate_init": optuna.distributions.FloatDistribution(-0.20, 0.05, step=0.05),
        "lr": optuna.distributions.FloatDistribution(2e-3, 8e-3, log=True),
        "gamma": optuna.distributions.CategoricalDistribution([0.4, 0.5, 0.6]),
    }


def params_from_trial_payload(payload: dict[str, Any]) -> dict[str, Any]:
    so2_cfg = payload["model"]["so2"]
    return {
        "so2_mode_pair": f"{int(so2_cfg['m_max'])}x{int(so2_cfg['n_radial'])}",
        "so2_gate_init": float(so2_cfg["gate_init"]),
        "lr": float(payload["optimizer"]["lr"]),
        "gamma": float(payload["scheduler"]["gamma"]),
    }


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resume_local_study(
    study: "optuna.study.Study",
    study_dir: Path,
    metric_name: str,
) -> tuple[int, list[str]]:
    distributions = build_search_distributions()
    restored_trials: list[optuna.trial.FrozenTrial] = []
    skipped_dirs: list[str] = []

    for trial_dir in sorted(study_dir.glob("trial_*")):
        if not trial_dir.is_dir():
            continue

        summary_path = trial_dir / "trial_summary.json"
        failure_path = trial_dir / "failure.json"
        config_path = trial_dir / "config.json"

        if summary_path.exists():
            summary = load_json(summary_path)
            params = {
                "so2_mode_pair": f"{int(summary['search_params']['m_max'])}x{int(summary['search_params']['n_radial'])}",
                "so2_gate_init": float(summary["search_params"]["gate_init"]),
                "lr": float(summary["search_params"]["lr"]),
                "gamma": float(summary["search_params"]["gamma"]),
            }
            restored_trials.append(
                optuna.trial.create_trial(
                    state=optuna.trial.TrialState.COMPLETE,
                    params=params,
                    distributions=distributions,
                    value=float(summary["metric_value"]),
                    user_attrs={
                        "run_dir": str(trial_dir),
                        "n_params": int(summary["n_params"]),
                        "m_max": int(summary["search_params"]["m_max"]),
                        "n_radial": int(summary["search_params"]["n_radial"]),
                        "gate_init": float(summary["search_params"]["gate_init"]),
                        "lr": float(summary["search_params"]["lr"]),
                        "gamma": float(summary["search_params"]["gamma"]),
                        "metric_name": summary.get("metric_name", metric_name),
                    },
                )
            )
            continue

        if failure_path.exists():
            failure = load_json(failure_path)
            params = dict(failure.get("params", {}))
            if params:
                restored_trials.append(
                    optuna.trial.create_trial(
                        state=optuna.trial.TrialState.FAIL,
                        params=params,
                        distributions=distributions,
                        user_attrs={
                            "run_dir": str(trial_dir),
                            "failure_reason": failure.get("reason", "unknown"),
                        },
                    )
                )
            else:
                skipped_dirs.append(trial_dir.name)
            continue

        if config_path.exists():
            payload = load_json(config_path)
            restored_trials.append(
                optuna.trial.create_trial(
                    state=optuna.trial.TrialState.FAIL,
                    params=params_from_trial_payload(payload),
                    distributions=distributions,
                    user_attrs={
                        "run_dir": str(trial_dir),
                        "failure_reason": "incomplete_trial_dir",
                    },
                )
            )
            continue

        skipped_dirs.append(trial_dir.name)

    if restored_trials:
        study.add_trials(restored_trials)

    return len(restored_trials), skipped_dirs


def resolve_absolute_path(path_like: str, base_dir: Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="scripts/configs/navier_stokes_2d_gatedhybrid_l1.json",
        help="Base Navier-Stokes 2D JSON config. Relative paths are resolved from the repo root.",
    )
    parser.add_argument(
        "--study-name",
        default=None,
        help="Optional Optuna study name. Defaults to a timestamped name derived from the config.",
    )
    parser.add_argument(
        "--storage",
        default=None,
        help="Optional Optuna storage URL, e.g. sqlite:///experiments/optuna/ns2d128.db",
    )
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials to run.")
    parser.add_argument("--timeout", type=int, default=None, help="Optional timeout in seconds.")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--data-root",
        default="D:/4/data/PDE/ns_2d_1024",
        help="Dataset root forwarded to Navier-Stokes training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed for the Optuna sampler and training reproducibility.",
    )
    parser.add_argument(
        "--metric",
        default=None,
        help="Objective metric key, e.g. 128_l2. Defaults to <test_resolution>_l2 from the config.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override applied to every trial.",
    )
    parser.add_argument(
        "--run-root",
        default="experiments/optuna",
        help="Directory used to store trial outputs and summaries.",
    )
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="If set, each trial saves the best checkpoint under its run directory.",
    )
    return parser.parse_args()


def suggest_hybrid_search_space(trial: "optuna.Trial", payload: dict) -> dict:
    trial_payload = copy.deepcopy(payload)
    model_cfg = trial_payload["model"]
    so2_cfg = model_cfg["so2"]

    mode_pair = trial.suggest_categorical("so2_mode_pair", SO2_MODE_PAIR_CHOICES)
    m_max_str, n_radial_str = mode_pair.split("x", maxsplit=1)
    so2_cfg["m_max"] = int(m_max_str)
    so2_cfg["n_radial"] = int(n_radial_str)
    so2_cfg["gate_init"] = trial.suggest_float("so2_gate_init", -0.20, 0.05, step=0.05)

    optimizer_cfg = trial_payload["optimizer"]
    optimizer_cfg["lr"] = trial.suggest_float("lr", 2e-3, 8e-3, log=True)
    scheduler_cfg = trial_payload["scheduler"]
    scheduler_cfg["gamma"] = trial.suggest_categorical("gamma", [0.4, 0.5, 0.6])
    return trial_payload


def build_trial_summary(result: dict, payload: dict, metric_name: str, run_dir: Path) -> dict:
    final_metrics = dict(result["final_metrics"])
    return {
        "seed": result.get("seed"),
        "metric_name": metric_name,
        "metric_value": final_metrics[metric_name],
        "n_params": result["n_params"],
        "final_metrics": final_metrics,
        "search_params": {
            "m_max": payload["model"]["so2"]["m_max"],
            "n_radial": payload["model"]["so2"]["n_radial"],
            "gate_init": payload["model"]["so2"]["gate_init"],
            "lr": payload["optimizer"]["lr"],
            "gamma": payload["scheduler"]["gamma"],
        },
        "run_dir": str(run_dir),
    }


def main() -> int:
    args = parse_args()
    config_path = resolve_absolute_path(args.config, REPO_ROOT)
    run_root = resolve_absolute_path(args.run_root, REPO_ROOT)
    run_root.mkdir(parents=True, exist_ok=True)

    with config_path.open("r", encoding="utf-8") as f:
        base_payload = json.load(f)

    test_resolution = int(base_payload["data"]["test_resolutions"])
    metric_name = args.metric or f"{test_resolution}_l2"
    config_stem = config_path.stem
    if args.study_name:
        study_name = args.study_name
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        study_name = f"{config_stem}_{timestamp}"

    study_dir = run_root / study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study_kwargs = {
        "direction": "minimize",
        "study_name": study_name,
        "sampler": sampler,
    }
    if args.storage:
        study_kwargs["storage"] = args.storage
        study_kwargs["load_if_exists"] = True
    study = optuna.create_study(**study_kwargs)

    restored_count = 0
    skipped_dirs: list[str] = []
    if not args.storage and any(study_dir.glob("trial_*")):
        restored_count, skipped_dirs = resume_local_study(study, study_dir, metric_name)
        if restored_count:
            print(f"restored_trials={restored_count}")
        if skipped_dirs:
            print(f"skipped_trial_dirs={json.dumps(skipped_dirs, ensure_ascii=True)}")

    def objective(trial: "optuna.Trial") -> float:
        trial_payload = suggest_hybrid_search_space(trial, base_payload)
        if args.epochs is not None:
            trial_payload["train"]["epochs"] = int(args.epochs)

        trial_dir = study_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        trial_payload.setdefault("logging", {})["run_dir"] = str(trial_dir)
        trial.set_user_attr("run_dir", str(trial_dir))

        config_out = trial_dir / "config.json"
        with config_out.open("w", encoding="utf-8") as f:
            json.dump(trial_payload, f, indent=2)

        ckpt_dir = trial_dir if args.save_checkpoints else None
        try:
            result = train_navier_stokes_payload(
                trial_payload,
                device=torch.device(f"cuda:{args.device}"),
                data_root=args.data_root,
                seed=args.seed,
                ckpt_dir=ckpt_dir,
            )
            write_metrics_file(trial_payload, trial_dir, result, config_path=config_out)

            summary = build_trial_summary(result, trial_payload, metric_name, trial_dir)
            summary_path = trial_dir / "trial_summary.json"
            with summary_path.open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            metric_value = float(summary["metric_value"])
            trial.set_user_attr("n_params", int(summary["n_params"]))
            for key, value in summary["search_params"].items():
                trial.set_user_attr(key, value)
            return metric_value
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                failure_payload = {
                    "trial_number": trial.number,
                    "reason": "cuda_oom",
                    "message": str(exc),
                    "params": trial.params,
                    "run_dir": str(trial_dir),
                }
                with (trial_dir / "failure.json").open("w", encoding="utf-8") as f:
                    json.dump(failure_payload, f, indent=2)
                trial.set_user_attr("failure_reason", "cuda_oom")
                raise optuna.TrialPruned(f"CUDA OOM: {exc}") from exc
            raise
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    remaining_trials = max(args.n_trials - len(study.trials), 0)
    print(f"target_trials={args.n_trials}")
    print(f"existing_trials={len(study.trials)}")
    print(f"remaining_trials={remaining_trials}")
    if remaining_trials > 0:
        study.optimize(objective, n_trials=remaining_trials, timeout=args.timeout)

    completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    best_summary = {
        "study_name": study.study_name,
        "metric_name": metric_name,
        "best_value": best.value,
        "best_params": best.params,
        "best_trial_number": best.number,
        "best_run_dir": best.user_attrs.get("run_dir"),
        "n_completed_trials": len(completed_trials),
    }
    with (study_dir / "best_trial.json").open("w", encoding="utf-8") as f:
        json.dump(best_summary, f, indent=2)

    trials_summary = []
    for trial in completed_trials:
        trials_summary.append(
            {
                "number": trial.number,
                "value": trial.value,
                "params": trial.params,
                "user_attrs": trial.user_attrs,
            }
        )
    with (study_dir / "trials.json").open("w", encoding="utf-8") as f:
        json.dump(trials_summary, f, indent=2)

    print(f"study_name={study.study_name}")
    print(f"study_dir={study_dir}")
    print(f"best_trial={best.number}")
    print(f"{metric_name}={best.value}")
    print(f"best_params={json.dumps(best.params, ensure_ascii=True)}")
    best_run_dir = best.user_attrs.get("run_dir")
    if best_run_dir:
        print(f"best_run_dir={best_run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

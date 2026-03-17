import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if REPO_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, REPO_ROOT.as_posix())

from neuralop.models import FNO, HybridFNO, SO2FNO
from scripts.darcy_baseline_common import run_baseline


DEFAULT_MODEL_SLUGS: Dict[str, str] = {
    "fno": "fno_darcy_baseline",
    "so2fno": "so2fno_darcy_baseline",
    "hybrid": "hybrid_fno_darcy_baseline",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Darcy baseline runner driven by JSON configs."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to a JSON config file.")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory override.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate and print the resolved config without starting training.",
    )
    return parser


def normalize_none(value: Any) -> Any:
    if isinstance(value, str) and value.lower() == "none":
        return None
    if isinstance(value, dict):
        return {key: normalize_none(val) for key, val in value.items()}
    if isinstance(value, list):
        return [normalize_none(val) for val in value]
    return value


def normalize_model_kwargs(model_type: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_none(kwargs)
    if model_type == "fno" and "n_modes" in normalized:
        normalized["n_modes"] = tuple(normalized["n_modes"])
    if model_type == "hybrid" and "fno_n_modes" in normalized:
        normalized["fno_n_modes"] = tuple(normalized["fno_n_modes"])
    return normalized


def normalize_training_cfg(training_cfg: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_none(training_cfg)
    if "test_resolutions" in normalized:
        normalized["test_resolutions"] = [int(x) for x in normalized["test_resolutions"]]
    return normalized


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("Top-level JSON payload must be an object.")
    return payload


def resolve_experiment_config(path: Path) -> Dict[str, Any]:
    config = load_json(path)
    model_type = config.get("model_type")
    if model_type not in DEFAULT_MODEL_SLUGS:
        raise ValueError(
            f"Unsupported model_type={model_type!r}. Expected one of {sorted(DEFAULT_MODEL_SLUGS.keys())}."
        )

    model_cfg = config.get("model")
    training_cfg = config.get("training")
    if not isinstance(model_cfg, dict):
        raise ValueError("Config must contain a 'model' object.")
    if not isinstance(training_cfg, dict):
        raise ValueError("Config must contain a 'training' object.")

    resolved = {
        "model_type": model_type,
        "model_slug": config.get("model_slug") or DEFAULT_MODEL_SLUGS[model_type],
        "model": normalize_model_kwargs(model_type, model_cfg),
        "training": normalize_training_cfg(training_cfg),
    }

    if not resolved["training"].get("test_resolutions"):
        raise ValueError("training.test_resolutions must not be empty.")

    return resolved


def build_model(model_type: str, model_kwargs: Dict[str, Any]):
    if model_type == "fno":
        return FNO(**model_kwargs)
    if model_type == "so2fno":
        return SO2FNO(**model_kwargs)
    if model_type == "hybrid":
        return HybridFNO(**model_kwargs)
    raise ValueError(f"Unsupported model_type={model_type!r}.")


def build_runtime_args(training_cfg: Dict[str, Any], cli_args) -> SimpleNamespace:
    runtime = dict(training_cfg)
    if cli_args.run_dir is not None:
        runtime["run_dir"] = cli_args.run_dir
    return SimpleNamespace(**runtime)


def main() -> None:
    parser = build_parser()
    cli_args = parser.parse_args()
    config_path = Path(cli_args.config).expanduser()
    resolved = resolve_experiment_config(config_path)
    model = build_model(resolved["model_type"], resolved["model"])

    if cli_args.validate_only:
        print(
            json.dumps(
                {
                    "config_path": config_path.as_posix(),
                    "model_type": resolved["model_type"],
                    "model_slug": resolved["model_slug"],
                    "model": resolved["model"],
                    "training": resolved["training"],
                    "model_class": model.__class__.__name__,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    runtime_args = build_runtime_args(resolved["training"], cli_args)
    run_baseline(runtime_args, model, model_slug=resolved["model_slug"])


if __name__ == "__main__":
    main()

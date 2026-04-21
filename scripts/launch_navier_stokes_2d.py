"""Launch Navier-Stokes 2D training in the background with redirected logs.

This mirrors the behavior of ``scripts/launch_darcy.py`` for the JSON-based
2D Navier-Stokes training entrypoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_absolute_path(path_like: str, base_dir: Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-path",
        default="scripts/configs/navier_stokes_2d_fno_baseline.json",
        help="Path to the Navier-Stokes 2D JSON config. Relative paths are resolved from repo root.",
    )
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used to spawn the training process.",
    )
    parser.add_argument(
        "--experiments-root",
        default="experiments",
        help="Experiment directory root relative to repo root.",
    )
    parser.add_argument(
        "--ckpt-dir",
        nargs="?",
        const="__RUN_DIR__",
        help="Enable checkpoint saving. If provided without a value, checkpoints are saved to the experiment run directory. Relative paths are resolved from repo root.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index forwarded to train_navier_stokes_2d_from_json.py (default: 0).",
    )
    parser.add_argument(
        "--data-root",
        help='Optional override for payload["data"]["root"] in the training config.',
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Optional random seed forwarded to train_navier_stokes_2d_from_json.py.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    resolved_config = resolve_absolute_path(args.config_path, REPO_ROOT)
    resolved_python = resolve_absolute_path(args.python_exe, REPO_ROOT)

    if not resolved_config.exists():
        raise FileNotFoundError(f"Config file not found: {resolved_config}")

    if not resolved_python.exists():
        raise FileNotFoundError(f"Python executable not found: {resolved_python}")

    name = resolved_config.stem
    seed_suffix = f"-s{args.seed}" if args.seed is not None else ""
    date = datetime.now().strftime("%m%d")
    run_name = f"{date}-{os.getpid()}-{name}{seed_suffix}"
    experiments_dir = resolve_absolute_path(args.experiments_root, REPO_ROOT)
    run_dir = experiments_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = None
    if args.ckpt_dir is not None:
        ckpt_dir = run_dir if args.ckpt_dir == "__RUN_DIR__" else resolve_absolute_path(args.ckpt_dir, REPO_ROOT)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    out_log = run_dir / "out.log"
    err_log = run_dir / "err.log"

    creationflags = 0
    if sys.platform == "win32":
        creationflags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)

    command = [
        str(resolved_python),
        "-u",
        "scripts/train_navier_stokes_2d_from_json.py",
        "--config",
        str(resolved_config),
        "--device",
        str(args.device),
    ]
    if ckpt_dir is not None:
        command.extend(["--ckpt-dir", str(ckpt_dir)])
    if args.data_root:
        command.extend(["--data-root", args.data_root])
    if args.seed is not None:
        command.extend(["--seed", str(args.seed)])

    with out_log.open("ab") as stdout_handle, err_log.open("ab") as stderr_handle:
        proc = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=stdout_handle,
            stderr=stderr_handle,
            creationflags=creationflags,
        )

    print(f"child_pid={proc.pid}")
    print(f"run_dir={run_dir}")
    if ckpt_dir is not None:
        print(f"ckpt_dir={ckpt_dir}")
    print(f"out_log={out_log}")
    print(f"err_log={err_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

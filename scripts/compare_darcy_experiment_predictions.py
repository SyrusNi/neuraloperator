"""Compare Darcy experiment checkpoints and export prediction visualizations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if REPO_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, REPO_ROOT.as_posix())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from neuralop import get_model

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", required=True, help="Experiment dir containing baseline best_model files.")
    parser.add_argument("--baseline-config", required=True, help="JSON config used to build the baseline model.")
    parser.add_argument("--hybrid-dir", required=True, help="Experiment dir containing hybrid best_model files.")
    parser.add_argument("--hybrid-config", required=True, help="JSON config used to build the hybrid model.")
    parser.add_argument("--data-root", default="D:/4/data/PDE/darcy", help="Darcy dataset root.")
    parser.add_argument("--output-dir", help="Directory for output images and summary JSON.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="Inference device.")
    parser.add_argument("--batch-size", type=int, help="Optional override for evaluation batch size.")
    parser.add_argument("--top-k-best", type=int, default=1, help="How many best hybrid-gain samples to export.")
    parser.add_argument("--top-k-worst", type=int, default=1, help="How many worst hybrid-gain samples to export.")
    return parser.parse_args()


def resolve_path(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def load_payload(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_model(payload: dict, experiment_dir: Path, device: torch.device):
    model = get_model(payload).to(device)
    model.load_checkpoint(experiment_dir, "best_model", map_location=device)
    model.eval()
    return model


def load_test_samples(payload: dict, data_root: str):
    data_cfg = payload["data"]
    test_resolution = int(data_cfg["test_resolutions"])
    test_path = Path(data_root).expanduser() / f"darcy_test_{test_resolution}.pt"
    try:
        data = torch.load(test_path.as_posix(), map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        data = torch.load(test_path.as_posix(), map_location="cpu", weights_only=False)

    n_test = int(data_cfg["n_test"])
    x_test = data["x"][:n_test].to(torch.float32).unsqueeze(1).contiguous()
    y_test = data["y"][:n_test].to(torch.float32).unsqueeze(1).contiguous()
    test_resolution = int(data_cfg["test_resolutions"])
    batch_size = int(data_cfg["test_batch_size"])
    return x_test, y_test, batch_size, test_resolution


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    denom = torch.linalg.norm(target_flat, dim=1).clamp_min(1e-12)
    return torch.linalg.norm(pred_flat - target_flat, dim=1) / denom


def evaluate_model(model, x_test: torch.Tensor, y_test: torch.Tensor, batch_size: int, device: torch.device):
    loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    rel_l2 = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            rel_l2.append(relative_l2(pred, y).cpu())
    return torch.cat(rel_l2, dim=0)


def predict_indices(model, x_test: torch.Tensor, indices: list[int], device: torch.device):
    preds = {}
    with torch.no_grad():
        for index in sorted(set(indices)):
            x = x_test[index : index + 1].to(device)
            preds[index] = model(x).cpu()[0]
    return preds


def gate_values(model) -> list[float]:
    gates = getattr(model, "so2_gates", None)
    if gates is None:
        return []
    return [float(x) for x in gates.detach().cpu().tolist()]


def darcy_velocity_from_pressure(coeff: np.ndarray, pressure: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover a dimensionless Darcy velocity field u_tilde = -a * grad(p_tilde) on [0, 1]^2."""
    n_y, n_x = pressure.shape
    dx = 1.0 / max(n_x - 1, 1)
    dy = 1.0 / max(n_y - 1, 1)
    dp_dy, dp_dx = np.gradient(pressure, dy, dx, edge_order=2)
    u_x = -coeff * dp_dx
    u_y = -coeff * dp_dy
    speed = np.sqrt(u_x**2 + u_y**2)
    return u_x, u_y, speed


def plot_velocity_vectors(ax, u_x: np.ndarray, u_y: np.ndarray, speed: np.ndarray, title: str):
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    bg = ax.imshow(speed, cmap="viridis", origin="lower")
    n_y, n_x = speed.shape
    step = max(min(n_y, n_x) // 24, 1)
    yy, xx = np.mgrid[0:n_y:step, 0:n_x:step]
    ax.quiver(
        xx,
        yy,
        u_x[::step, ::step],
        u_y[::step, ::step],
        color="white",
        pivot="mid",
        angles="xy",
        scale_units="xy",
        scale=None,
        width=0.0022,
    )
    return bg


def plot_sample(output_path: Path, index: int, x: torch.Tensor, y: torch.Tensor, baseline_pred: torch.Tensor, hybrid_pred: torch.Tensor, baseline_l2: float, hybrid_l2: float):
    x2d = x.squeeze().numpy()
    y2d = y.squeeze().numpy()
    baseline2d = baseline_pred.squeeze().numpy()
    hybrid2d = hybrid_pred.squeeze().numpy()
    baseline_err = abs(baseline2d - y2d)
    hybrid_err = abs(hybrid2d - y2d)
    ref_u_x, ref_u_y, ref_speed = darcy_velocity_from_pressure(x2d, y2d)
    baseline_u_x, baseline_u_y, baseline_speed = darcy_velocity_from_pressure(x2d, baseline2d)
    hybrid_u_x, hybrid_u_y, hybrid_speed = darcy_velocity_from_pressure(x2d, hybrid2d)

    field_min = min(y2d.min(), baseline2d.min(), hybrid2d.min())
    field_max = max(y2d.max(), baseline2d.max(), hybrid2d.max())
    err_max = max(baseline_err.max(), hybrid_err.max())
    speed_max = max(ref_speed.max(), baseline_speed.max(), hybrid_speed.max())

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    fig.suptitle(
        (
            f"Darcy sample {index} | baseline relL2={baseline_l2:.4f} | hybrid relL2={hybrid_l2:.4f}\n"
            "Interpretation: a(x,y) [-] is relative permeability, p_tilde(x,y) [-] is normalized pressure, and "
            "u_tilde(x,y) [-] = -a grad(p_tilde) on Omega=[0,1]^2"
        ),
        fontsize=14,
    )

    images = [
        (x2d, "Relative permeability a(x,y) [-]", None, None),
        (y2d, "Reference pressure p_tilde(x,y) [-]", field_min, field_max),
        (ref_speed, "Reference speed |u_tilde(x,y)| [-]", 0.0, speed_max),
        (baseline2d, "Baseline predicted pressure [-]", field_min, field_max),
        (baseline_speed, "Baseline predicted speed [-]", 0.0, speed_max),
        (baseline_err, "Baseline abs pressure error [-]", 0.0, err_max),
        (hybrid2d, "Hybrid predicted pressure [-]", field_min, field_max),
        (hybrid_speed, "Hybrid predicted speed [-]", 0.0, speed_max),
        (hybrid_err, "Hybrid abs pressure error [-]", 0.0, err_max),
    ]

    scalar_axes = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2], axes[2, 0], axes[2, 1], axes[2, 2]]
    for ax, (image, title, vmin, vmax) in zip(scalar_axes, images):
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        im = ax.imshow(image, cmap="viridis", origin="lower", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    vector_specs = [
        (axes[0, 3], ref_u_x, ref_u_y, ref_speed, "Reference velocity vectors"),
        (axes[1, 3], baseline_u_x, baseline_u_y, baseline_speed, "Baseline velocity vectors"),
        (axes[2, 3], hybrid_u_x, hybrid_u_y, hybrid_speed, "Hybrid velocity vectors"),
    ]
    for ax, u_x, u_y, speed, title in vector_specs:
        bg = plot_velocity_vectors(ax, u_x, u_y, speed, title)
        fig.colorbar(bg, ax=ax, fraction=0.046, pad=0.04)

    fig.text(
        0.5,
        0.006,
        (
            "Units: a, p_tilde, u_tilde are dimensionless [-]. "
            "Velocity arrows show the direction of u_tilde = -a grad(p_tilde) on a subsampled grid. "
            "Map to physical units via kappa = kappa0 a [m^2], p = p0 p_tilde [Pa], "
            "u = (kappa0 p0 / (mu L0)) u_tilde [m/s]."
        ),
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.96))

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    baseline_dir = resolve_path(args.baseline_dir)
    baseline_config = resolve_path(args.baseline_config)
    hybrid_dir = resolve_path(args.hybrid_dir)
    hybrid_config = resolve_path(args.hybrid_config)
    output_dir = resolve_path(args.output_dir) if args.output_dir else (hybrid_dir / "comparison_vs_baseline")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    baseline_payload = load_payload(baseline_config)
    hybrid_payload = load_payload(hybrid_config)

    x_test, y_test, batch_size, test_resolution = load_test_samples(baseline_payload, args.data_root)
    if args.batch_size is not None:
        batch_size = args.batch_size
    baseline_model = load_model(baseline_payload, baseline_dir, device)
    hybrid_model = load_model(hybrid_payload, hybrid_dir, device)

    baseline_l2 = evaluate_model(baseline_model, x_test, y_test, batch_size, device)
    hybrid_l2 = evaluate_model(hybrid_model, x_test, y_test, batch_size, device)

    improvement = baseline_l2 - hybrid_l2
    best_gain_idx = int(torch.argmax(improvement).item())
    worst_gain_idx = int(torch.argmin(improvement).item())
    selected = {
        "sample0": 0,
        "best_hybrid_gain": best_gain_idx,
        "worst_hybrid_gain": worst_gain_idx,
    }
    top_k_best = max(1, int(args.top_k_best))
    top_k_worst = max(1, int(args.top_k_worst))
    best_order = torch.argsort(improvement, descending=True)
    worst_order = torch.argsort(improvement, descending=False)
    best_indices = [int(i) for i in best_order[:top_k_best].tolist()]
    worst_indices = [int(i) for i in worst_order[:top_k_worst].tolist()]

    for rank, sample_idx in enumerate(best_indices, start=1):
        selected[f"best_hybrid_gain_top{rank}"] = sample_idx
    for rank, sample_idx in enumerate(worst_indices, start=1):
        selected[f"worst_hybrid_gain_top{rank}"] = sample_idx

    baseline_preds = predict_indices(baseline_model, x_test, list(selected.values()), device)
    hybrid_preds = predict_indices(hybrid_model, x_test, list(selected.values()), device)

    image_paths = {}
    for label, sample_idx in selected.items():
        image_path = output_dir / f"{label}_idx{sample_idx}.png"
        plot_sample(
            output_path=image_path,
            index=sample_idx,
            x=x_test[sample_idx],
            y=y_test[sample_idx],
            baseline_pred=baseline_preds[sample_idx],
            hybrid_pred=hybrid_preds[sample_idx],
            baseline_l2=float(baseline_l2[sample_idx]),
            hybrid_l2=float(hybrid_l2[sample_idx]),
        )
        image_paths[label] = str(image_path)

    summary = {
        "test_resolution": test_resolution,
        "baseline_dir": str(baseline_dir),
        "hybrid_dir": str(hybrid_dir),
        "baseline_mean_rel_l2": float(baseline_l2.mean()),
        "hybrid_mean_rel_l2": float(hybrid_l2.mean()),
        "baseline_best_rel_l2": float(baseline_l2.min()),
        "hybrid_best_rel_l2": float(hybrid_l2.min()),
        "hybrid_gate_values": gate_values(hybrid_model),
        "top_k_best_indices": best_indices,
        "top_k_worst_indices": worst_indices,
        "selected_samples": {
            label: {
                "index": int(sample_idx),
                "baseline_rel_l2": float(baseline_l2[sample_idx]),
                "hybrid_rel_l2": float(hybrid_l2[sample_idx]),
                "improvement": float(improvement[sample_idx]),
                "image_path": image_paths[label],
            }
            for label, sample_idx in selected.items()
        },
    }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

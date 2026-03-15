import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize experiment metrics.json files.")
    parser.add_argument(
        "--roots",
        nargs="+",
        default=["../experiments", "models_local"],
        help="Directories to scan for metrics.json files.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to save the raw summary as JSON.",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=None,
        help="Optional path to save the markdown summary.",
    )
    return parser.parse_args()


def find_metrics_files(roots: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for root_str in roots:
        root = Path(root_str)
        if not root.exists():
            continue
        paths.extend(root.rglob("metrics.json"))
    return sorted(set(paths))


def load_metrics(path: Path) -> Optional[Dict]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def parse_run_identity(path: Path) -> Tuple[str, Optional[str], Optional[str]]:
    run_dir = path.parent.name
    jobid_match = re.search(r"(?<!\d)(\d{5,})(?!\d)", run_dir)
    jobid = jobid_match.group(1) if jobid_match else None
    date_match = re.search(r"(?<!\d)(\d{4})(?!\d)", run_dir)
    date_code = date_match.group(1) if date_match else None
    return run_dir, jobid, date_code


def infer_experiment_type(data: Dict) -> str:
    model_slug = str(data.get("model_slug", ""))
    if "rotation_generalization" in model_slug:
        return "rotation_generalization"
    if "darcy_baseline" in model_slug:
        return "darcy_baseline"
    return "other"


def round_or_none(value, digits: int = 6):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    return value


def summarize_rotation(final_metrics: Dict) -> Dict:
    summary = {}
    for key in ["rot0_rel_l2", "rot0_h1", "eq_mean", "train_loss", "avg_batch_time_sec"]:
        if key in final_metrics:
            summary[key] = round_or_none(final_metrics[key])

    unseen_rel_l2 = [final_metrics.get(f"rot{k}_rel_l2") for k in (1, 2, 3)]
    unseen_h1 = [final_metrics.get(f"rot{k}_h1") for k in (1, 2, 3)]
    unseen_rel_l2 = [x for x in unseen_rel_l2 if x is not None]
    unseen_h1 = [x for x in unseen_h1 if x is not None]
    if unseen_rel_l2:
        unseen_rel_l2_mean = sum(unseen_rel_l2) / len(unseen_rel_l2)
        summary["unseen_rel_l2_mean"] = round_or_none(unseen_rel_l2_mean)
        if "rot0_rel_l2" in final_metrics:
            summary["rel_l2_gap"] = round_or_none(unseen_rel_l2_mean - final_metrics["rot0_rel_l2"])
    if unseen_h1:
        unseen_h1_mean = sum(unseen_h1) / len(unseen_h1)
        summary["unseen_h1_mean"] = round_or_none(unseen_h1_mean)
        if "rot0_h1" in final_metrics:
            summary["h1_gap"] = round_or_none(unseen_h1_mean - final_metrics["rot0_h1"])
    return summary


def summarize_baseline(final_metrics: Dict) -> Dict:
    summary = {}
    metric_keys = sorted(
        key for key in final_metrics.keys() if re.match(r"^\d+_(rel_l2|h1)$", key)
    )
    for key in metric_keys:
        summary[key] = round_or_none(final_metrics[key])
    for key in ["train_err", "avg_loss", "avg_batch_time_sec", "eval_time_sec", "max_memory_mib"]:
        if key in final_metrics:
            summary[key] = round_or_none(final_metrics[key])
    return summary


def build_records(paths: List[Path]) -> List[Dict]:
    records = []
    for path in paths:
        data = load_metrics(path)
        if data is None:
            continue
        final_metrics = data.get("final_metrics") or {}
        run_dir, jobid, date_code = parse_run_identity(path)
        experiment_type = infer_experiment_type(data)
        record = {
            "path": path.as_posix(),
            "run_dir": run_dir,
            "jobid": jobid,
            "date_code": date_code,
            "model_slug": data.get("model_slug"),
            "model_class": data.get("model_class"),
            "experiment_type": experiment_type,
            "param_count": data.get("param_count"),
            "total_time_sec": round_or_none(data.get("total_time_sec")),
            "config": data.get("config", {}),
            "final_metrics": final_metrics,
        }
        if experiment_type == "rotation_generalization":
            record["summary"] = summarize_rotation(final_metrics)
        elif experiment_type == "darcy_baseline":
            record["summary"] = summarize_baseline(final_metrics)
        else:
            record["summary"] = {k: round_or_none(v) for k, v in final_metrics.items()}
        records.append(record)
    return records


def markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    if not rows:
        return "_No runs found._"
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_markdown(records: List[Dict]) -> str:
    baseline_records = [r for r in records if r["experiment_type"] == "darcy_baseline"]
    rotation_records = [r for r in records if r["experiment_type"] == "rotation_generalization"]
    other_records = [r for r in records if r["experiment_type"] == "other"]

    lines: List[str] = ["# Experiment Summary", ""]

    lines.append("## Darcy Baselines")
    baseline_headers = [
        "jobid",
        "model",
        "run_dir",
        "params",
        "total_time_sec",
        "summary",
    ]
    baseline_rows = []
    for record in baseline_records:
        metric_parts = [f"{k}={fmt(v)}" for k, v in record["summary"].items()]
        baseline_rows.append(
            [
                fmt(record["jobid"]),
                fmt(record["model_class"]),
                fmt(record["run_dir"]),
                fmt(record["param_count"]),
                fmt(record["total_time_sec"]),
                "<br>".join(metric_parts),
            ]
        )
    lines.append(markdown_table(baseline_headers, baseline_rows))
    lines.append("")

    lines.append("## Rotation Generalization")
    rotation_headers = [
        "jobid",
        "model",
        "run_dir",
        "train_rotations",
        "eval_rotations",
        "rot0_rel_l2",
        "unseen_rel_l2_mean",
        "rel_l2_gap",
        "rot0_h1",
        "unseen_h1_mean",
        "h1_gap",
        "eq_mean",
    ]
    rotation_rows = []
    for record in rotation_records:
        config = record["config"]
        summary = record["summary"]
        rotation_rows.append(
            [
                fmt(record["jobid"]),
                fmt(record["model_class"]),
                fmt(record["run_dir"]),
                fmt(config.get("train_rotations")),
                fmt(config.get("eval_rotations")),
                fmt(summary.get("rot0_rel_l2")),
                fmt(summary.get("unseen_rel_l2_mean")),
                fmt(summary.get("rel_l2_gap")),
                fmt(summary.get("rot0_h1")),
                fmt(summary.get("unseen_h1_mean")),
                fmt(summary.get("h1_gap")),
                fmt(summary.get("eq_mean")),
            ]
        )
    lines.append(markdown_table(rotation_headers, rotation_rows))
    lines.append("")

    if other_records:
        lines.append("## Other Runs")
        other_headers = ["jobid", "model", "run_dir", "summary"]
        other_rows = []
        for record in other_records:
            summary = "<br>".join(f"{k}={fmt(v)}" for k, v in record["summary"].items())
            other_rows.append(
                [fmt(record["jobid"]), fmt(record["model_class"]), fmt(record["run_dir"]), summary]
            )
        lines.append(markdown_table(other_headers, other_rows))
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main():
    args = parse_args()
    metric_files = find_metrics_files(args.roots)
    records = build_records(metric_files)
    markdown = render_markdown(records)
    print(markdown)

    if args.output_json is not None:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(records, indent=2, sort_keys=True))

    if args.output_md is not None:
        output_md = Path(args.output_md)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(markdown)


if __name__ == "__main__":
    main()

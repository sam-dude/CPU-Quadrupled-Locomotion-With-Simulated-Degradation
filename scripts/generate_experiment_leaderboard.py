from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SummaryRow:
    rank_key: tuple[float, float, float, float]
    run_folder: str
    condition: str
    success_rate: float
    fall_rate: float
    no_progress_rate: float
    mean_distance_m: float
    mean_velocity_tracking_error_mps: float
    mean_mechanical_power_w: float
    mean_true_slip_ratio: float | None
    episodes: int
    summary_path: Path


def _as_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _load_summary(path: Path) -> SummaryRow | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None

    run_dir_raw = str(payload.get("run_dir", "")).strip()
    run_folder = Path(run_dir_raw).name if run_dir_raw else path.parent.name

    condition = str(payload.get("condition", "unknown")).strip().lower()
    success_rate = _as_float(payload.get("survival_success_rate"), 0.0)
    fall_rate = _as_float(payload.get("fall_rate"), 0.0)
    no_progress_rate = _as_float(payload.get("no_progress_rate"), 0.0)
    mean_distance_m = _as_float(payload.get("mean_distance_m"), 0.0)
    mean_velocity_tracking_error_mps = _as_float(payload.get("mean_velocity_tracking_error_mps"), float("inf"))
    mean_mechanical_power_w = _as_float(payload.get("mean_mechanical_power_w"), float("inf"))

    mean_true_slip_ratio: float | None
    if payload.get("mean_true_slip_ratio") is None:
        mean_true_slip_ratio = None
    else:
        mean_true_slip_ratio = _as_float(payload.get("mean_true_slip_ratio"), float("nan"))

    episodes = _as_int(payload.get("episodes"), 0)

    # Higher is better for success and distance; lower is better for error and power.
    rank_key = (
        success_rate,
        mean_distance_m,
        -mean_velocity_tracking_error_mps,
        -mean_mechanical_power_w,
    )

    return SummaryRow(
        rank_key=rank_key,
        run_folder=run_folder,
        condition=condition,
        success_rate=success_rate,
        fall_rate=fall_rate,
        no_progress_rate=no_progress_rate,
        mean_distance_m=mean_distance_m,
        mean_velocity_tracking_error_mps=mean_velocity_tracking_error_mps,
        mean_mechanical_power_w=mean_mechanical_power_w,
        mean_true_slip_ratio=mean_true_slip_ratio,
        episodes=episodes,
        summary_path=path,
    )


def _format_float(value: float, digits: int = 4) -> str:
    if value != value:  # NaN
        return "nan"
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return f"{value:.{digits}f}"


def _format_percent(value: float) -> str:
    return _format_float(100.0 * value, 2) + "%"


def _format_slip(value: float | None) -> str:
    if value is None:
        return "n/a"
    return _format_float(value, 4)


def _build_markdown_table(rows: list[SummaryRow]) -> str:
    header = (
        "| rank | run_folder | condition | success_rate | fall_rate | no_progress_rate | "
        "mean_distance_m | mean_velocity_tracking_error_mps | mean_mechanical_power_w | mean_true_slip_ratio | episodes | summary_path |"
    )
    sep = "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"

    lines = [header, sep]
    for index, row in enumerate(rows, start=1):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    row.run_folder,
                    row.condition,
                    _format_percent(row.success_rate),
                    _format_percent(row.fall_rate),
                    _format_percent(row.no_progress_rate),
                    _format_float(row.mean_distance_m, 3),
                    _format_float(row.mean_velocity_tracking_error_mps, 4),
                    _format_float(row.mean_mechanical_power_w, 3),
                    _format_slip(row.mean_true_slip_ratio),
                    str(row.episodes),
                    str(row.summary_path),
                ]
            )
            + " |"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a leaderboard from evaluation paper summary JSON files. "
            "Ranking priority: success_rate desc, distance desc, velocity_error asc, power asc."
        )
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("training_runs"),
        help="Root folder containing run_* directories.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="run_*/evaluation_paper_summary_*.json",
        help="Glob pattern under --runs-root for summary files.",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default=None,
        help="Optional condition filter (clean/degraded/auto).",
    )
    parser.add_argument(
        "--run-folder-contains",
        type=str,
        default=None,
        help="Optional substring filter on run folder name (example: deg_robust).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum rows in leaderboard output.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional markdown output path. If omitted, prints to stdout.",
    )

    args = parser.parse_args()

    runs_root = args.runs_root
    condition_filter = str(args.condition).strip().lower() if args.condition else None
    run_folder_contains = str(args.run_folder_contains).strip().lower() if args.run_folder_contains else None

    summary_paths = sorted(runs_root.glob(args.pattern))
    rows: list[SummaryRow] = []
    for summary_path in summary_paths:
        row = _load_summary(summary_path)
        if row is None:
            continue
        if condition_filter and row.condition != condition_filter:
            continue
        if run_folder_contains and run_folder_contains not in row.run_folder.lower():
            continue
        rows.append(row)

    rows.sort(key=lambda item: item.rank_key, reverse=True)
    if args.limit > 0:
        rows = rows[: args.limit]

    table = _build_markdown_table(rows)

    if args.output is None:
        print(table)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table + "\n", encoding="utf-8")
        print(f"Wrote leaderboard: {args.output}")


if __name__ == "__main__":
    main()

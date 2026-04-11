from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import graph_constants as gc


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = WORKSPACE_ROOT / "outputs" / "figures"


def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def _resolve_path(path_str: str) -> Path | None:
    raw = str(path_str).strip()
    if not raw or raw == "..." or "..." in raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = (WORKSPACE_ROOT / p).resolve()
    return p


def _find_latest(pattern: str, root: Path) -> Path | None:
    matches = sorted(root.glob(pattern), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True)
    return matches[0] if matches else None


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.warn(f"Failed to read JSON {path}: {exc}")
        return None


def _extract_training_curves(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    # 1) Preferred fallback in this repo: episode_metrics_*.csv under run dir.
    episode_metrics_csv = _find_latest("episode_metrics_*.csv", run_dir)
    if episode_metrics_csv is not None:
        df = pd.read_csv(episode_metrics_csv)
        required = {"timestep", "total_reward", "episode_length_steps"}
        if required.issubset(df.columns):
            x = df["timestep"].to_numpy(dtype=float)
            reward = df["total_reward"].to_numpy(dtype=float)
            length = df["episode_length_steps"].to_numpy(dtype=float)
            return x, reward, length

    # 2) TensorBoard CSV export support (if user exported scalar CSVs).
    tb_root = run_dir / "tensorboard"
    if tb_root.exists():
        csv_files = sorted(tb_root.glob("**/*.csv"))
        reward_df = None
        length_df = None

        for csv_path in csv_files:
            name = csv_path.name.lower()
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue

            step_col = None
            value_col = None
            for col in df.columns:
                lower = col.lower()
                if lower in {"step", "global_step", "timestep"}:
                    step_col = col
                if lower in {"value", "scalar", "total_reward", "episode_length_steps"}:
                    value_col = col

            if step_col is None or value_col is None:
                continue

            normalized = df[[step_col, value_col]].copy()
            normalized.columns = ["step", "value"]

            if "reward" in name and reward_df is None:
                reward_df = normalized
            if ("length" in name or "episode_len" in name) and length_df is None:
                length_df = normalized

        if reward_df is not None and length_df is not None:
            merged = pd.merge(reward_df, length_df, on="step", suffixes=("_reward", "_length"))
            return (
                merged["step"].to_numpy(dtype=float),
                merged["value_reward"].to_numpy(dtype=float),
                merged["value_length"].to_numpy(dtype=float),
            )

    return None


def _plot_training_curves() -> None:
    policy_runs = [
        (gc.LABEL_PI_C, _resolve_path(gc.PI_C_TRAIN_DIR)),
        (gc.LABEL_PI_D, _resolve_path(gc.PI_D_TRAIN_DIR)),
        (gc.LABEL_PI_D_R1, _resolve_path(gc.PI_D_R1_TRAIN_DIR)),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    plotted = 0
    for label, run_dir in policy_runs:
        if run_dir is None or not run_dir.exists():
            continue

        curves = _extract_training_curves(run_dir)
        if curves is None:
            warnings.warn(f"No training curve source found for {label} in {run_dir}")
            continue

        x, reward, length = curves
        axes[0].plot(x, reward, linewidth=1.6, label=label)
        axes[1].plot(x, length, linewidth=1.6, label=label)
        plotted += 1

    axes[0].set_title("Episode Reward vs Timesteps")
    axes[0].set_ylabel("Episode Reward")
    axes[1].set_title("Episode Length vs Timesteps")
    axes[1].set_xlabel("Timesteps")
    axes[1].set_ylabel("Episode Length")

    if plotted > 0:
        axes[0].legend(frameon=False)
        axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=300)
    plt.close(fig)


def _metric_from_summary(summary: dict[str, Any] | None, key: str) -> float:
    if summary is None:
        return float("nan")
    value = summary.get(key, float("nan"))
    try:
        return float(value)
    except Exception:
        return float("nan")


def _plot_flat_terrain_comparison() -> None:
    summary_mc = _load_json(_resolve_path(gc.PI_C_CLEAN_EVAL))
    summary_pc_md = _load_json(_resolve_path(gc.PI_C_FLAT_EVAL))
    summary_pd_md = _load_json(_resolve_path(gc.PI_D_FLAT_EVAL))

    metric_keys = [
        ("mean_distance_m", "Distance"),
        ("mean_velocity_tracking_error_mps", "Velocity Error"),
        ("mean_mechanical_power_w", "Power"),
        ("mean_full_contact_ratio", "Full Contact Ratio"),
    ]

    conditions = [gc.LABEL_BASELINE, f"{gc.LABEL_PI_C} in M_D", f"{gc.LABEL_PI_D} in M_D"]
    summaries = [summary_mc, summary_pc_md, summary_pd_md]

    x = np.arange(len(metric_keys), dtype=float)
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 4.8))

    for idx, (condition_label, summary) in enumerate(zip(conditions, summaries)):
        values = [_metric_from_summary(summary, key) for key, _ in metric_keys]
        ax.bar(x + (idx - 1) * width, values, width=width, label=condition_label)

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metric_keys])
    ax.set_ylabel("Metric Value")
    ax.set_title("Flat Terrain Comparison")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "flat_terrain_comparison.png", dpi=300)
    plt.close(fig)


def _plot_ood_distance_comparison() -> None:
    terrain_defs = [
        ("Laterite", _resolve_path(gc.PI_C_LATERITE_EVAL), _resolve_path(gc.PI_D_LATERITE_EVAL)),
        ("Debris", _resolve_path(gc.PI_C_DEBRIS_EVAL), _resolve_path(gc.PI_D_DEBRIS_EVAL)),
        ("Uneven", _resolve_path(gc.PI_C_UNEVEN_EVAL), _resolve_path(gc.PI_D_UNEVEN_EVAL)),
    ]

    terrains = []
    pi_c_values = []
    pi_d_values = []

    for terrain_name, pi_c_path, pi_d_path in terrain_defs:
        terrains.append(terrain_name)
        pi_c_values.append(_metric_from_summary(_load_json(pi_c_path), "mean_distance_m"))
        pi_d_values.append(_metric_from_summary(_load_json(pi_d_path), "mean_distance_m"))

    x = np.arange(len(terrains), dtype=float)
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x - width / 2, pi_c_values, width=width, label=gc.LABEL_PI_C)
    ax.bar(x + width / 2, pi_d_values, width=width, label=gc.LABEL_PI_D)

    ax.set_xticks(x)
    ax.set_xticklabels(terrains)
    ax.set_ylabel("Mean Distance (m)")
    ax.set_title("OOD Terrain Distance Comparison")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ood_distance_comparison.png", dpi=300)
    plt.close(fig)


def _numeric_metrics(summary: dict[str, Any] | None) -> dict[str, float]:
    if summary is None:
        return {}

    blocked = {
        "timestamp_utc",
        "run_dir",
        "model_path",
        "condition",
        "reference_benchmarks",
    }

    numeric: dict[str, float] = {}
    for key, value in summary.items():
        if key in blocked:
            continue
        if isinstance(value, (int, float)):
            numeric[key] = float(value)
    return numeric


def _plot_ood_full_metrics() -> None:
    terrain_defs = [
        ("Laterite", _resolve_path(gc.PI_C_LATERITE_EVAL), _resolve_path(gc.PI_D_LATERITE_EVAL)),
        ("Debris", _resolve_path(gc.PI_C_DEBRIS_EVAL), _resolve_path(gc.PI_D_DEBRIS_EVAL)),
        ("Uneven", _resolve_path(gc.PI_C_UNEVEN_EVAL), _resolve_path(gc.PI_D_UNEVEN_EVAL)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=False)

    for ax, (terrain_name, pi_c_path, pi_d_path) in zip(axes, terrain_defs):
        pi_c_summary = _load_json(pi_c_path)
        pi_d_summary = _load_json(pi_d_path)

        pi_c_metrics = _numeric_metrics(pi_c_summary)
        pi_d_metrics = _numeric_metrics(pi_d_summary)

        metric_keys = sorted(set(pi_c_metrics.keys()) | set(pi_d_metrics.keys()))
        if not metric_keys:
            ax.set_title(f"{terrain_name} (missing)")
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        x = np.arange(len(metric_keys), dtype=float)
        width = 0.38

        pi_c_vals = [pi_c_metrics.get(k, float("nan")) for k in metric_keys]
        pi_d_vals = [pi_d_metrics.get(k, float("nan")) for k in metric_keys]

        ax.bar(x - width / 2, pi_c_vals, width=width, label=gc.LABEL_PI_C)
        ax.bar(x + width / 2, pi_d_vals, width=width, label=gc.LABEL_PI_D)
        ax.set_title(terrain_name)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_keys, rotation=80, ha="right")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)

    fig.suptitle("OOD Full Metrics Comparison", y=1.03)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ood_full_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _configure_matplotlib_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _plot_training_curves()
    _plot_flat_terrain_comparison()
    _plot_ood_distance_comparison()
    _plot_ood_full_metrics()

    print(f"Saved figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

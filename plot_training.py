import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
from pathlib import Path

workspace_root = Path(__file__).resolve().parent

# Map of display name -> run folder name inside `training_runs`.
# Example:
# runs_to_plot = {
#     "PPO Base 055618": "run_ppo_base_20260228_055618",
#     "Trajectory Run": "run_traj_20260228_051316",
# }
# Leave empty to auto-discover all CSVs under `training_runs`.
runs_to_plot = {
    # "Example Run": "run_ppo_base_20260228_055618",
    "PPO_From_BC": "run_ppo_from_bc_20260314_164956"
}

def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path, comment="#")
    except pd.errors.EmptyDataError:
        return None
    except Exception as exc:
        print(f"Skipping unreadable CSV ({path}): {exc}")
        return None


# Build list of entries to plot
log_entries = []
run_dirs_for_save = []
if runs_to_plot:
    for display_name, folder_name in runs_to_plot.items():
        run_dir = workspace_root / "training_runs" / folder_name
        if not run_dir.exists():
            print(f"Skipping missing run folder: {run_dir}")
            continue
        run_dirs_for_save.append(run_dir)

        preferred_files = [
            run_dir / "rollout_metrics_clean.csv",
            run_dir / "episode_metrics_clean.csv",
            run_dir / "monitor.csv",
            run_dir / "episode_data.csv",
        ]

        for csv_path in preferred_files:
            if csv_path.exists():
                log_entries.append((csv_path, display_name))

        # Fallback: include any CSVs in the run folder (without duplicating)
        found = list(run_dir.glob("*.csv"))
        if found:
            for f in found:
                if (f, display_name) not in log_entries:
                    log_entries.append((f, display_name))
        else:
            print(f"No CSVs found in run folder: {run_dir}")
else:
    # Auto-discover all CSV logs (legacy behaviour)
    discovered = sorted(glob.glob(
        str(workspace_root / "training_runs" / "**" / "*.csv"),
        recursive=True,
    ))
    log_entries = [(Path(f), os.path.basename(os.path.dirname(f))) for f in discovered]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Go1 Training Progress", fontsize=14)
plotted_any = False

for log_file, run_name in log_entries:
    if not log_file.exists() or log_file.stat().st_size == 0:
        print(f"Skipping empty log file: {log_file}")
        continue

    df = _safe_read_csv(log_file)
    if df is None or df.empty:
        print(f"Skipping invalid/empty CSV: {log_file}")
        continue

    # Legacy aggregated format
    monitor_aggregated_columns = {
        "timestep",
        "ep_len_mean",
        "ep_rew_mean",
        "fps",
        "time_elapsed_seconds",
    }
    # Legacy per-episode callback format
    episode_columns = {
        "timestep",
        "episode_length",
        "episode_reward",
        "episode_time_seconds",
    }
    # SB3 Monitor format (r,l,t)
    sb3_monitor_columns = {"r", "l", "t"}
    # New callback format
    episode_metrics_columns = {
        "timestep",
        "episode_length_steps",
        "total_reward",
        "cumulative_wall_clock_s",
    }
    rollout_metrics_columns = {
        "timestep",
        "mean_episode_reward_last_rollout",
        "mean_episode_length_last_rollout",
        "sim_steps_per_second",
        "cumulative_wall_clock_s",
    }

    series_label = run_name
    if runs_to_plot:
        series_label = f"{run_name} ({log_file.stem})"

    if monitor_aggregated_columns.issubset(df.columns):
        axes[0, 0].plot(df["timestep"], df["ep_len_mean"], label=run_name)
        axes[0, 1].plot(df["timestep"], df["ep_rew_mean"], label=run_name)
        axes[1, 0].plot(df["timestep"], df["fps"], label=run_name)
        axes[1, 1].plot(df["timestep"], df["time_elapsed_seconds"], label=run_name)
        plotted_any = True
        continue

    if episode_columns.issubset(df.columns):
        axes[0, 0].plot(df["timestep"], df["episode_length"], label=run_name)
        axes[0, 1].plot(df["timestep"], df["episode_reward"], label=run_name)

        elapsed = df["episode_time_seconds"] - df["episode_time_seconds"].iloc[0]
        delta_t = elapsed.diff().replace(0, pd.NA)
        delta_steps = df["timestep"].diff()
        fps_series = (delta_steps / delta_t).fillna(0)

        axes[1, 0].plot(df["timestep"], fps_series, label=run_name)
        axes[1, 1].plot(df["timestep"], elapsed, label=run_name)
        plotted_any = True
        continue

    if sb3_monitor_columns.issubset(df.columns):
        df = df.copy()
        df["timestep"] = df["l"].cumsum()
        elapsed = df["t"] - df["t"].iloc[0]
        delta_t = elapsed.diff().replace(0, pd.NA)
        delta_steps = df["timestep"].diff()
        fps_series = (delta_steps / delta_t).fillna(0)

        axes[0, 0].plot(df["timestep"], df["l"], label=series_label)
        axes[0, 1].plot(df["timestep"], df["r"], label=series_label)
        axes[1, 0].plot(df["timestep"], fps_series, label=series_label)
        axes[1, 1].plot(df["timestep"], elapsed, label=series_label)
        plotted_any = True
        continue

    if episode_metrics_columns.issubset(df.columns):
        elapsed = df["cumulative_wall_clock_s"] - df["cumulative_wall_clock_s"].iloc[0]
        delta_t = elapsed.diff().replace(0, pd.NA)
        delta_steps = df["timestep"].diff()
        fps_series = (delta_steps / delta_t).fillna(0)

        axes[0, 0].plot(df["timestep"], df["episode_length_steps"], label=series_label)
        axes[0, 1].plot(df["timestep"], df["total_reward"], label=series_label)
        axes[1, 0].plot(df["timestep"], fps_series, label=series_label)
        axes[1, 1].plot(df["timestep"], elapsed, label=series_label)
        plotted_any = True
        continue

    if rollout_metrics_columns.issubset(df.columns):
        elapsed = df["cumulative_wall_clock_s"] - df["cumulative_wall_clock_s"].iloc[0]
        axes[0, 0].plot(df["timestep"], df["mean_episode_length_last_rollout"], label=series_label)
        axes[0, 1].plot(df["timestep"], df["mean_episode_reward_last_rollout"], label=series_label)
        axes[1, 0].plot(df["timestep"], df["sim_steps_per_second"], label=series_label)
        axes[1, 1].plot(df["timestep"], elapsed, label=series_label)
        plotted_any = True
        continue

    print(f"Skipping CSV missing known training columns: {log_file}")

axes[0, 0].set_title("Episode Length Mean")
axes[0, 0].set_xlabel("Timesteps")
axes[0, 1].set_title("Episode Reward Mean")
axes[0, 1].set_xlabel("Timesteps")
axes[1, 0].set_title("FPS (Training Speed)")
axes[1, 0].set_xlabel("Timesteps")
axes[1, 1].set_title("Wall Clock Time (seconds)")
axes[1, 1].set_xlabel("Timesteps")

for ax in axes.flat:
    if ax.lines:
        ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

if not plotted_any:
    print("No plottable training data found in training_runs.")

plt.tight_layout()
if len(run_dirs_for_save) == 1:
    output_path = run_dirs_for_save[0] / "training_progress.png"
else:
    output_path = workspace_root / "training_progress.png"

plt.savefig(str(output_path), dpi=150)
plt.show()
print(f"Plot saved: {output_path}")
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
    "PPO_Base": "run_ppo_base_20260228_055618"
}

# Build list of (csv_path, display_name) to plot
log_files = []
if runs_to_plot:
    for display_name, folder_name in runs_to_plot.items():
        run_dir = workspace_root / "training_runs" / folder_name
        if not run_dir.exists():
            print(f"Skipping missing run folder: {run_dir}")
            continue

        monitor_csv = run_dir / "monitor.csv"
        episode_csv = run_dir / "episode_data.csv"

        if monitor_csv.exists():
            log_files.append((str(monitor_csv), display_name))
            continue

        if episode_csv.exists():
            log_files.append((str(episode_csv), display_name))
            continue

        # Fallback: include any CSVs in the run folder
        found = list(run_dir.glob("*.csv"))
        if found:
            for f in found:
                log_files.append((str(f), display_name))
        else:
            print(f"No CSVs found in run folder: {run_dir}")
else:
    # Auto-discover all CSV logs (legacy behaviour)
    discovered = glob.glob(
        str(workspace_root / "training_runs" / "**" / "*.csv"),
        recursive=True,
    )
    log_files = [(f, os.path.basename(os.path.dirname(f))) for f in discovered]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Go1 Training Progress", fontsize=14)
plotted_any = False

for log_file, run_name in log_files:

    if os.path.getsize(log_file) == 0:
        print(f"Skipping empty log file: {log_file}")
        continue

    try:
        df = pd.read_csv(log_file)
    except pd.errors.EmptyDataError:
        print(f"Skipping invalid/empty CSV: {log_file}")
        continue
    except Exception as exc:
        print(f"Skipping unreadable CSV ({log_file}): {exc}")
        continue

    monitor_columns = {
        "timestep",
        "ep_len_mean",
        "ep_rew_mean",
        "fps",
        "time_elapsed_seconds",
    }
    episode_columns = {
        "timestep",
        "episode_length",
        "episode_reward",
        "episode_time_seconds",
    }

    if monitor_columns.issubset(df.columns):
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
plt.savefig(
    str(workspace_root / "training_progress.png"),
    dpi=150
)
plt.show()
print("Plot saved.")
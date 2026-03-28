from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    workspace_root = Path(__file__).resolve().parent
    run_dirs = sorted((workspace_root / "training_runs").glob("run_ppo_from_bc_*"))
    if not run_dirs:
        print("No run_ppo_from_bc_* folders found.")
        return

    run_dir = run_dirs[-1]
    csv_path = run_dir / "episode_metrics_clean.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        print(f"No episode metrics found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    required = [
        "forward_distance_m",
        "episode_length_steps",
        "mean_feet_gait_reward",
        "mean_joint_mirror_penalty",
        "mean_target_progress_reward",
        "mean_speed_tracking_reward",
        "mean_stride_amplitude_reward", 
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Missing columns in {csv_path.name}: {missing}")
        return

    tail = df.tail(min(100, len(df)))

    mean_distance = float(tail["forward_distance_m"].mean())
    mean_episode_len = float(tail["episode_length_steps"].mean())
    mean_progress_rate = mean_distance / max(mean_episode_len, 1.0)

    print(f"Run: {run_dir.name}")
    print(f"Rows analyzed: {len(tail)}")
    print(f"Mean forward distance/episode: {mean_distance:.3f} m")
    print(f"Mean episode length: {mean_episode_len:.1f} steps")
    print(f"Mean progress per step: {mean_progress_rate:.5f} m/step")
    print("\nMean reward-term contributions (episode means):")
    print(f"  feet_gait_reward:           {float(tail['mean_feet_gait_reward'].mean()):+.4f}")
    print(f"  joint_mirror_penalty:       {float(tail['mean_joint_mirror_penalty'].mean()):+.4f}")
    print(f"  target_progress_reward:     {float(tail['mean_target_progress_reward'].mean()):+.4f}")
    print(f"  speed_tracking_reward:      {float(tail['mean_speed_tracking_reward'].mean()):+.4f}")
    print(f"  stride_amplitude_reward:    {float(tail['mean_stride_amplitude_reward'].mean()):+.4f}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from utils.callbacks.training_callbacks import TrainingMetricsCallback

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
TRAINING_RUNS_DIR = WORKSPACE_ROOT / "training_runs"


def get_trot_reference(t: float, frequency: float = 1.5, amplitude: float = 0.4) -> np.ndarray:
    phase_fl_rr = 2 * np.pi * frequency * t
    phase_fr_rl = phase_fl_rr + np.pi

    fl_hip = 0.0
    fl_thigh = 0.8 + amplitude * np.sin(phase_fl_rr)
    fl_calf = -1.5 - amplitude * np.abs(np.sin(phase_fl_rr))

    fr_hip = 0.0
    fr_thigh = 0.8 + amplitude * np.sin(phase_fr_rl)
    fr_calf = -1.5 - amplitude * np.abs(np.sin(phase_fr_rl))

    rl_hip = 0.0
    rl_thigh = 0.8 + amplitude * np.sin(phase_fr_rl)
    rl_calf = -1.5 - amplitude * np.abs(np.sin(phase_fr_rl))

    rr_hip = 0.0
    rr_thigh = 0.8 + amplitude * np.sin(phase_fl_rr)
    rr_calf = -1.5 - amplitude * np.abs(np.sin(phase_fl_rr))

    return np.array([
        fl_hip, fl_thigh, fl_calf,
        fr_hip, fr_thigh, fr_calf,
        rl_hip, rl_thigh, rl_calf,
        rr_hip, rr_thigh, rr_calf,
    ], dtype=np.float64)


def to_normalized_action(env, target_joint_angles: np.ndarray) -> np.ndarray:
    normalized = (target_joint_angles - env.default_pose_array) / env.action_scale
    return np.clip(normalized, env.action_space.low, env.action_space.high)


def create_run_dir(prefix: str) -> Path:
    run_name = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S")
    run_dir = TRAINING_RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def find_artifact(run_folder_name: str | None, artifact_name: str, run_prefix: str) -> Path:
    if run_folder_name:
        artifact = TRAINING_RUNS_DIR / run_folder_name / artifact_name
        if not artifact.exists():
            raise FileNotFoundError(f"Artifact not found: {artifact}")
        return artifact

    candidates = sorted(
        TRAINING_RUNS_DIR.glob(f"{run_prefix}_*/{artifact_name}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No artifact found for prefix '{run_prefix}' and file '{artifact_name}'."
        )
    return candidates[0]


def collect_reference_trajectory(
    env,
    output_path: Path,
    n_steps: int = 10_000,
    frequency: float = 1.5,
    amplitude: float = 0.4,
) -> Path:
    observations = []
    actions = []

    obs, _ = env.reset()
    t = 0.0
    dt = env.timestep / 1000.0

    for _ in range(n_steps):
        reference_pose = get_trot_reference(t, frequency=frequency, amplitude=amplitude)
        reference_action = to_normalized_action(env, reference_pose)

        observations.append(obs)
        actions.append(reference_action)

        obs, _, terminated, truncated, _ = env.step(reference_action)
        t += dt

        if terminated or truncated:
            obs, _ = env.reset()
            t = 0.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        observations=np.array(observations, dtype=np.float32),
        actions=np.array(actions, dtype=np.float32),
    )
    return output_path


def train_bc_from_dataset(
    env,
    dataset_path: Path,
    output_model_path: Path,
    n_epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
) -> Path:
    dataset = np.load(dataset_path)
    obs_data = dataset["observations"]
    action_data = dataset["actions"]

    model = PPO("MlpPolicy", env, verbose=1, device="cpu")
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=learning_rate)

    obs_tensor = torch.tensor(obs_data, dtype=torch.float32)
    action_tensor = torch.tensor(action_data, dtype=torch.float32)
    train_dataset = torch.utils.data.TensorDataset(obs_tensor, action_tensor)
    loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(n_epochs):
        total_loss = 0.0
        for batch_obs, batch_actions in loader:
            batch_obs = batch_obs.to(model.device)
            batch_actions = batch_actions.to(model.device)

            optimizer.zero_grad()
            distribution = model.policy.get_distribution(batch_obs)
            predicted_actions = distribution.distribution.mean
            loss = nn.MSELoss()(predicted_actions, batch_actions)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            avg_loss = total_loss / max(1, len(loader))
            print(f"BC epoch {epoch + 1}/{n_epochs} | loss={avg_loss:.6f}")

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_model_path))
    return output_model_path


def build_ppo_callbacks(
    run_dir: Path,
    checkpoint_freq: int = 5_000,
    condition: str = "clean",
) -> CallbackList:
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=str(checkpoint_dir),
        name_prefix="go1_ppo",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    metrics_callback = TrainingMetricsCallback(run_dir=run_dir, condition=condition)
    return CallbackList([checkpoint_callback, metrics_callback])


def make_monitored_env(env, run_dir: Path):
    return Monitor(env, filename=str(run_dir / "monitor.csv"))

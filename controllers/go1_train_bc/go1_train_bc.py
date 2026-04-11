import sys
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from utils.pipelines.bc_pipeline import (
    create_run_dir,
    find_artifact,
    train_bc_from_dataset,
)
from utils.envs.go1_env import Go1Env

TRAJECTORY_RUN_FOLDER_NAME = None
TRAJECTORY_ARTIFACT_NAME = "trajectory_data_window3.npz"
BC_EPOCHS = 50
BC_BATCH_SIZE = 64
BC_LEARNING_RATE = 1e-3
BC_POLICY_NET_ARCH = [128, 128]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_obs_history_frames(dataset_path: Path) -> int:
    with np.load(dataset_path) as dataset:
        observations = np.asarray(dataset["observations"])
        if observations.ndim != 2:
            raise ValueError(
                "BC dataset observations must be 2D [samples, obs_dim]. "
                f"Found shape={tuple(observations.shape)} in {dataset_path}."
            )

        if "sliding_window_size" in dataset.files:
            frames = int(np.asarray(dataset["sliding_window_size"]).reshape(-1)[0])
            return max(1, frames)

        obs_dim = int(observations.shape[1])
        base_dim = int(Go1Env.BASE_OBSERVATION_DIM)
        if obs_dim % base_dim != 0:
            raise ValueError(
                "Unable to infer GO1_OBS_HISTORY_FRAMES from dataset width. "
                f"obs_dim={obs_dim}, base_dim={base_dim}, dataset={dataset_path}."
            )
        return max(1, obs_dim // base_dim)


def main() -> None:
    trajectory_path = find_artifact(
        run_folder_name=TRAJECTORY_RUN_FOLDER_NAME,
        artifact_name=TRAJECTORY_ARTIFACT_NAME,
        run_prefix="run_traj",
    )
    obs_history_frames = _resolve_obs_history_frames(trajectory_path)
    os.environ["GO1_OBS_HISTORY_FRAMES"] = str(obs_history_frames)

    run_dir = create_run_dir("run_bc")
    output_model_path = run_dir / "go1_bc_policy"
    model_name = f"PPO(MlpPolicy, net_arch={BC_POLICY_NET_ARCH})"
    started_utc = _utc_now_iso()

    print(
        "BC training start | "
        f"date_utc={started_utc} "
        f"run_folder={run_dir} "
        f"model={model_name}"
    )
    print(f"GO1_OBS_HISTORY_FRAMES={obs_history_frames}")
    print(f"BC expert data folder: {trajectory_path.parent}")
    print(f"BC expert data file: {trajectory_path}")

    metadata = {
        "created_utc": started_utc,
        "run_dir": str(run_dir),
        "model": model_name,
        "dataset_file": str(trajectory_path),
        "dataset_folder": str(trajectory_path.parent),
        "go1_obs_history_frames": obs_history_frames,
        "policy_net_arch": BC_POLICY_NET_ARCH,
        "controller": str(Path(__file__).resolve()),
    }
    metadata_path = run_dir / "run_config.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved reproducibility metadata: {metadata_path}")

    env = Go1Env()
    train_bc_from_dataset(
        env,
        dataset_path=trajectory_path,
        output_model_path=output_model_path,
        n_epochs=BC_EPOCHS,
        batch_size=BC_BATCH_SIZE,
        learning_rate=BC_LEARNING_RATE,
        policy_net_arch=BC_POLICY_NET_ARCH,
    )

    print(f"BC training complete: {output_model_path}.zip")
    print(f"Source trajectory: {trajectory_path}")


if __name__ == "__main__":
    main()

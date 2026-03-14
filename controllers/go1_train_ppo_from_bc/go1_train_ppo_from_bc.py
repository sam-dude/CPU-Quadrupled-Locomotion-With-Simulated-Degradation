import sys
import os
from pathlib import Path

sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from stable_baselines3 import PPO

from utils.pipelines.bc_pipeline import (
    build_ppo_callbacks,
    create_run_dir,
    find_artifact,
    make_monitored_env,
)
from utils.envs.go1_env import Go1Env

BC_RUN_FOLDER_NAME = None
TOTAL_TIMESTEPS = 500_000
CHECKPOINT_FREQ = 5_000
HEADING_FLIP = False
DEBUG_DIAGNOSTICS = False
DEBUG_STEPS = 10
USE_TARGET_GUIDANCE = True
TARGET_DISTANCE_M = 5.0
TARGET_DEF = "TRAINING_TARGET"
PRINT_TRAINING_CONFIG = False


def main() -> None:
    os.environ["GO1_HEADING_FLIP"] = "1" if HEADING_FLIP else "0"
    os.environ["GO1_DEBUG_DIAGNOSTICS"] = "1" if DEBUG_DIAGNOSTICS else "0"
    os.environ["GO1_DEBUG_STEPS"] = str(DEBUG_STEPS)
    os.environ["GO1_USE_TARGET_GUIDANCE"] = "1" if USE_TARGET_GUIDANCE else "0"
    os.environ["GO1_TARGET_DISTANCE_M"] = str(TARGET_DISTANCE_M)
    os.environ["GO1_TARGET_DEF"] = TARGET_DEF

    bc_model_path = find_artifact(
        run_folder_name=BC_RUN_FOLDER_NAME,
        artifact_name="go1_bc_policy.zip",
        run_prefix="run_bc",
    )

    run_dir = create_run_dir("run_ppo_from_bc")
    tensorboard_dir = run_dir / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    base_env = Go1Env()
    env = make_monitored_env(base_env, run_dir)
    callbacks = build_ppo_callbacks(run_dir, checkpoint_freq=CHECKPOINT_FREQ, condition="clean")

    model = PPO.load(str(bc_model_path), env=env, device="cpu")
    model.tensorboard_log = str(tensorboard_dir)
    if PRINT_TRAINING_CONFIG:
        print(
            "Training config | "
            f"GO1_HEADING_FLIP={os.environ['GO1_HEADING_FLIP']} "
            f"GO1_DEBUG_DIAGNOSTICS={os.environ['GO1_DEBUG_DIAGNOSTICS']} "
            f"GO1_DEBUG_STEPS={os.environ['GO1_DEBUG_STEPS']} "
            f"GO1_USE_TARGET_GUIDANCE={os.environ['GO1_USE_TARGET_GUIDANCE']} "
            f"GO1_TARGET_DISTANCE_M={os.environ['GO1_TARGET_DISTANCE_M']} "
            f"GO1_TARGET_DEF={os.environ['GO1_TARGET_DEF']}"
        )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks, tb_log_name=run_dir.name)
    model.save(str(run_dir / "go1_ppo_final"))

    env.close()
    print(f"PPO fine-tuning from BC complete: {run_dir}")


if __name__ == "__main__":
    main()

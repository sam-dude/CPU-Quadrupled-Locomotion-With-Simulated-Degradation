import sys
import os
import json
from pathlib import Path
from datetime import datetime, timezone

sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from stable_baselines3 import PPO

from utils.pipelines.bc_pipeline import (
    build_ppo_callbacks,
    create_run_dir,
    make_monitored_env,
)
from utils.envs.go1_env import Go1Env

TOTAL_TIMESTEPS = 50_000
CHECKPOINT_FREQ = 5_000
HEADING_FLIP = False
DEBUG_DIAGNOSTICS = False
DEBUG_STEPS = 10
USE_TARGET_GUIDANCE = True
TARGET_DISTANCE_M = 5.0
TARGET_DEF = "TRAINING_TARGET"
PRINT_TRAINING_CONFIG = False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    os.environ["GO1_HEADING_FLIP"] = "1" if HEADING_FLIP else "0"
    os.environ["GO1_DEBUG_DIAGNOSTICS"] = "1" if DEBUG_DIAGNOSTICS else "0"
    os.environ["GO1_DEBUG_STEPS"] = str(DEBUG_STEPS)
    os.environ["GO1_USE_TARGET_GUIDANCE"] = "1" if USE_TARGET_GUIDANCE else "0"
    os.environ["GO1_TARGET_DISTANCE_M"] = str(TARGET_DISTANCE_M)
    os.environ["GO1_TARGET_DEF"] = TARGET_DEF

    run_dir = create_run_dir("run_ppo_base")
    tensorboard_dir = run_dir / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    model_name = "PPO(MlpPolicy)"
    started_utc = _utc_now_iso()

    print(
        "PPO base training start | "
        f"date_utc={started_utc} "
        f"run_folder={run_dir} "
        f"model={model_name}"
    )

    metadata = {
        "created_utc": started_utc,
        "run_dir": str(run_dir),
        "model": model_name,
        "controller": str(Path(__file__).resolve()),
    }
    metadata_path = run_dir / "run_config.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved reproducibility metadata: {metadata_path}")

    base_env = Go1Env()
    env = make_monitored_env(base_env, run_dir)
    callbacks = build_ppo_callbacks(run_dir, checkpoint_freq=CHECKPOINT_FREQ, condition="clean")

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        device="cpu",
        tensorboard_log=str(tensorboard_dir),
    )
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
    print(f"PPO base training complete: {run_dir}")


if __name__ == "__main__":
    main()

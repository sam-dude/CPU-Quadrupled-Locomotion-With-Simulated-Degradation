import sys
from pathlib import Path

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


def main() -> None:
    run_dir = create_run_dir("run_ppo_base")
    tensorboard_dir = run_dir / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    base_env = Go1Env()
    env = make_monitored_env(base_env, run_dir)
    callbacks = build_ppo_callbacks(run_dir, checkpoint_freq=CHECKPOINT_FREQ)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        device="cpu",
        tensorboard_log=str(tensorboard_dir),
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callbacks, tb_log_name=run_dir.name)
    model.save(str(run_dir / "go1_ppo_final"))

    env.close()
    print(f"PPO base training complete: {run_dir}")


if __name__ == "__main__":
    main()

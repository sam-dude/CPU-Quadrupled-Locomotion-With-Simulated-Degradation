import sys
from pathlib import Path

sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from stable_baselines3 import PPO

from utils.pipelines.bc_pipeline import find_artifact
from utils.envs.go1_env import Go1Env

BC_RUN_FOLDER_NAME = None
TEST_STEPS = 5_000


def main() -> None:
    model_path = find_artifact(
        run_folder_name=BC_RUN_FOLDER_NAME,
        artifact_name="go1_bc_policy.zip",
        run_prefix="run_bc",
    )

    model = PPO.load(str(model_path), device="cpu")
    env = Go1Env()
    obs, _ = env.reset()

    print(f"Testing BC policy: {model_path}")

    for _ in range(TEST_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()


if __name__ == "__main__":
    main()

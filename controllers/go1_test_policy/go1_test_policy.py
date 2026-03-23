import sys
import os
from pathlib import Path

sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from stable_baselines3 import PPO
from utils.envs.go1_env import Go1Env

RUN_FOLDER_NAME = "run_ppo_from_bc_20260314_164956"
TEST_STEPS = 5_000
DETERMINISTIC = False
PRINT_EVERY = 50
DEBUG_CONTACTS = True


def find_model_path(run_folder_name: str | None = None) -> Path:
    if run_folder_name:
        model_path = workspace_root / "training_runs" / run_folder_name / "go1_ppo_final.zip"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found for run folder '{run_folder_name}'. Expected: {model_path}"
            )
        return model_path

    candidates = sorted(
        workspace_root.glob("training_runs/run_*/go1_ppo_final.zip"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "No trained model found. Run training first to create training_runs/run_*/go1_ppo_final.zip"
        )
    return candidates[0]


def main() -> None:
    model_path = find_model_path(RUN_FOLDER_NAME)
    model = PPO.load(str(model_path))

    env = Go1Env()
    obs, _ = env.reset()

    print(f"Running trained policy from: {model_path}")

    for step in range(1, TEST_STEPS + 1):
        action, _ = model.predict(obs, deterministic=DETERMINISTIC)
        obs, reward, terminated, truncated, info = env.step(action)

        if step % PRINT_EVERY == 0:
            action_magnitude = float(abs(action).mean())
            print(
                f"step={step:05d} reward={reward:7.3f} "
                f"body_forward_velocity={info['body_forward_velocity']:+.3f}m/s "
                f"forward_v_init_heading={info['forward_velocity_initial_heading']:+.3f}m/s "
                f"heading_error={info['heading_error']:.3f}rad "
                f"world_vx={info['forward_velocity_world_x']:+.3f}m/s "
                f"|a|={action_magnitude:.3f}"
            )
            if DEBUG_CONTACTS:
                print(
                    "contact_debug "
                    f"has_foot_contact_sensors={int(info.get('has_foot_contact_sensors', 0))} "
                    f"contact_sensor_reliable={int(info.get('contact_sensor_reliable', 0))} "
                    f"contact_zero_steps={int(info.get('contact_zero_steps', 0))} "
                    f"foot_contact_vector={info.get('foot_contact_vector')} "
                    f"foot_contact_strengths={info.get('foot_contact_strengths')} "
                    f"using_contact_sensors={int(float(info.get('using_contact_sensors', 0.0)) > 0.5)}"
                )

        if terminated or truncated:
            print("Episode ended. Resetting...")
            obs, _ = env.reset()


if __name__ == "__main__":
    main()

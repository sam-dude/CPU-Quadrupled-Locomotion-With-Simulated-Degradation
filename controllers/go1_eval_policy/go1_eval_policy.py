import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from stable_baselines3 import PPO

from utils.envs.go1_env import Go1Env

RUN_FOLDER_NAME = "run_ppo_from_bc_20260314_164956"
EPISODES = 50
DETERMINISTIC = True
CONDITION = "clean"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    run_dir = model_path.parent

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_csv_path = run_dir / f"evaluation_{CONDITION}_{timestamp}.csv"

    model = PPO.load(str(model_path), device="cpu")
    env = Go1Env()

    print(f"Evaluating policy: {model_path}")
    print(f"Writing evaluation CSV: {eval_csv_path}")

    start_time = time.perf_counter()

    with eval_csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "timestamp_utc",
                "condition",
                "episode_number",
                "success",
                "forward_distance_m",
                "episode_survival_length",
                "mean_body_forward_velocity",
                "mean_yaw_rate",
                "termination_reason",
                "episode_wall_clock_s",
                "cumulative_wall_clock_s",
            ]
        )

        for episode_number in range(1, EPISODES + 1):
            obs, _ = env.reset()
            episode_body_forward_sum = 0.0
            episode_yaw_rate_sum = 0.0
            step_count = 0
            episode_start_time = time.perf_counter()

            while True:
                action, _ = model.predict(obs, deterministic=DETERMINISTIC)
                obs, _, terminated, truncated, info = env.step(action)

                episode_body_forward_sum += float(info.get("body_forward_velocity", 0.0))
                episode_yaw_rate_sum += abs(float(info.get("yaw_rate", 0.0)))
                step_count += 1

                if terminated or truncated:
                    termination_reason = info.get("termination_reason", "unknown")
                    success = 1 if termination_reason != "fall" else 0

                    writer.writerow(
                        [
                            utc_now_iso(),
                            CONDITION,
                            episode_number,
                            success,
                            float(info.get("forward_distance", 0.0)),
                            step_count,
                            episode_body_forward_sum / max(1, step_count),
                            episode_yaw_rate_sum / max(1, step_count),
                            termination_reason,
                            time.perf_counter() - episode_start_time,
                            time.perf_counter() - start_time,
                        ]
                    )

                    print(
                        f"Episode {episode_number:02d}/{EPISODES} | "
                        f"success={success} | "
                        f"distance={float(info.get('forward_distance', 0.0)):.3f} m | "
                        f"mean_body_v={episode_body_forward_sum / max(1, step_count):.3f} m/s | "
                        f"reason={termination_reason}"
                    )
                    break

    env.close()
    print("Evaluation complete.")


if __name__ == "__main__":
    main()

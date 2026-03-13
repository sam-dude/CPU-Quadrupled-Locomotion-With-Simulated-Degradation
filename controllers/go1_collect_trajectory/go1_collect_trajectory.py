import sys
from pathlib import Path

sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from utils.pipelines.bc_pipeline import collect_reference_trajectory, create_run_dir
from utils.envs.go1_env import Go1Env

TRAJECTORY_STEPS = 10_000
TROT_FREQUENCY = 1.5
TROT_AMPLITUDE = 0.4


def main() -> None:
    run_dir = create_run_dir("run_traj")
    output_path = run_dir / "trajectory_data.npz"

    env = Go1Env()
    collect_reference_trajectory(
        env,
        output_path=output_path,
        n_steps=TRAJECTORY_STEPS,
        frequency=TROT_FREQUENCY,
        amplitude=TROT_AMPLITUDE,
    )

    print(f"Trajectory collection complete: {output_path}")


if __name__ == "__main__":
    main()

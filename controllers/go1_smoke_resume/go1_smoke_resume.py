"""WP3 smoke test 2 controller: a short resumable PPO run on the real Go1Env.

Run through scripts/smoke_resume.py --webots (worlds/smoke_resume.wbt). Reads GO1_RUN_ID,
GO1_SMOKE_STEPS and GO1_SMOKE_CKPT_EVERY; starts the run or resumes it from the latest
checkpoint in runs/<run_id>/ (GO1_RUNS_DIR overrides the folder). Quits Webots at the end.
"""
import os
import sys
from pathlib import Path

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from stable_baselines3 import PPO  # noqa: E402

from utils.envs.go1_env import Go1Env  # noqa: E402
from utils.experiment.resume import train_resumable  # noqa: E402
from utils.experiment.run_record import RunRecord  # noqa: E402
from utils.experiment.seeding import SeedStreams  # noqa: E402
from utils.pipelines.bc_pipeline import build_ppo_callbacks, make_monitored_env  # noqa: E402

run_id = os.environ.get("GO1_RUN_ID", "smoke_scratch_s1_test")
total = int(os.getenv("GO1_SMOKE_STEPS", "20000"))
every = int(os.getenv("GO1_SMOKE_CKPT_EVERY", "4096"))
seed = 1

config = {"condition": "smoke", "init": "scratch", "seed": seed, "total_timesteps": total}
rec = RunRecord(run_id, config)
streams = SeedStreams(seed)
base = Go1Env()
base.set_degradation_rng(streams.generator("env_randomisation"))
env = make_monitored_env(base, rec.run_dir, resume=rec.resumed)
cbs = list(build_ppo_callbacks(rec.run_dir, condition="smoke", progress_log_every=2_048,
                               sb3_checkpoints=False, run_name=run_id).callbacks)
train_resumable(
    run_record=rec, env=env, streams=streams, total_timesteps=total, checkpoint_every=every,
    callbacks=cbs, build_model=lambda e: PPO("MlpPolicy", e, device="cpu", verbose=0,
                                           tensorboard_log=str(rec.run_dir / "tensorboard")),
)
print(f"[smoke_resume] done: {rec.run_dir}", flush=True)
base.supervisor.simulationQuit(0)

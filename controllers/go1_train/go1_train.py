"""Unified trainer controller (WP4). World: worlds/train.wbt.

Reads GO1_RUN_ID (`<condition>_<bc|scratch>_s<seed>_<YYYYMMDD>`, set by the launcher), resolves
configs/base.json + configs/conditions/<condition>.json, and trains to exactly
training.total_timesteps, resuming from runs/<run_id>/checkpoints if present. All logic is in
utils/experiment/trainer.py. GO1_CONFIG_DIR replaces configs/ (smoke tests only;
recorded in config.json). Quits Webots at the end (exit code 1 on error).
"""
import os
import sys
import traceback
from pathlib import Path

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from utils.envs.go1_env import Go1Env  # noqa: E402
from utils.experiment.config import CONFIG_DIR  # noqa: E402
from utils.experiment.trainer import run_training  # noqa: E402

holder = {}


def make_env(spec):
    holder["env"] = Go1Env(degradation_spec=spec)
    return holder["env"]


code = 0
try:
    run_id = os.environ.get("GO1_RUN_ID", "").strip()
    if not run_id:
        raise SystemExit("GO1_RUN_ID is not set")
    config_dir = Path(os.environ.get("GO1_CONFIG_DIR", "").strip() or CONFIG_DIR)
    result = run_training(run_id, make_env, config_dir=config_dir)
    print(f"[go1_train] done: {result['run_dir']} at {result['steps']} steps", flush=True)
except BaseException:
    traceback.print_exc()
    code = 1
finally:
    env = holder.get("env")
    if env is not None:
        env.supervisor.simulationQuit(code)
    sys.exit(code)

"""Frozen evaluation suite controller (WP6). Worlds: worlds/eval_{flat,laterite,debris,uneven}.wbt.
All logic in utils/eval/suite.py. GO1_EVAL_MODEL, GO1_EVAL_WORLD required; GO1_EVAL_ACTIONS,
GO1_EVAL_OUT, GO1_EVAL_EPISODES, GO1_EVAL_CONDITIONS optional. Launch: scripts/run_eval.sh.
Quits Webots at the end (exit code 1 on error).
"""
import os
import sys
import traceback
from pathlib import Path

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from utils.envs.degradation import DegradationSpec  # noqa: E402
from utils.envs.go1_env import Go1Env  # noqa: E402
from utils.eval import suite  # noqa: E402

holder = {}


def make_env():
    holder["env"] = Go1Env(degradation_spec=DegradationSpec.for_condition("clean", mode="fixed"))
    return holder["env"]


code = 0
try:
    only = [c for c in os.environ.get("GO1_EVAL_CONDITIONS", "").split(",") if c.strip()]
    suite.run_world(
        os.environ["GO1_EVAL_WORLD"], Path(os.environ["GO1_EVAL_MODEL"]), make_env,
        out_dir=os.environ.get("GO1_EVAL_OUT") or None,
        actions=os.environ.get("GO1_EVAL_ACTIONS") or None,
        episodes=int(os.environ["GO1_EVAL_EPISODES"]) if os.environ.get("GO1_EVAL_EPISODES") else None,
        only=only or None,
    )
    print("[go1_eval] done", flush=True)
except BaseException:
    traceback.print_exc()
    code = 1
finally:
    env = holder.get("env")
    if env is not None:
        env.supervisor.simulationQuit(code)
    sys.exit(code)

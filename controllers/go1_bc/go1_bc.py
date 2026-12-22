"""BC controller (WP5). World: worlds/bc.wbt. All logic in utils/experiment/bc.py.

GO1_BC_SEED   base seed (output runs/bc/bc_s<seed>/)
GO1_BC_STAGE  collect_train | rollout | push_check | trace (GO1_BC_EPISODE_SEED) | play (GO1_BC_PLAY expert|bc, GUI)
Each stage is a separate Webots launch (scripts/run_bc.sh). Quits Webots at the end
(exit code 1 on error).
"""
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from utils.envs.degradation import DegradationSpec  # noqa: E402
from utils.envs.go1_env import Go1Env  # noqa: E402
from utils.experiment import bc  # noqa: E402

holder = {}


def make_env():
    holder["env"] = Go1Env(degradation_spec=DegradationSpec.for_condition("clean", mode="fixed"))
    return holder["env"]


code = 0
try:
    stage = os.environ.get("GO1_BC_STAGE", "collect_train").strip()
    if stage == "push_check":
        res = bc.push_check(make_env)
        out = workspace_root / "training_logs" / f"bc_push_check_{datetime.now():%Y%m%d_%H%M%S}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
    else:
        seed = int(os.environ["GO1_BC_SEED"])
        if stage == "play":
            bc.play(seed, make_env, who=os.environ.get("GO1_BC_PLAY", "expert"))
        elif stage == "trace":
            bc.trace(seed, make_env, int(os.environ["GO1_BC_EPISODE_SEED"]))
        else:
            {"collect_train": bc.collect_and_train, "rollout": bc.rollout}[stage](seed, make_env)
    print(f"[go1_bc] {stage} done", flush=True)
except BaseException:
    traceback.print_exc()
    code = 1
finally:
    env = holder.get("env")
    if env is not None:
        env.supervisor.simulationQuit(code)
    sys.exit(code)

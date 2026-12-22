"""Replays one evaluation episode and saves rendered frames for figures (not part of the evaluation suite).
Env: GO1_SNAP_MODEL (model.zip), GO1_SNAP_COND (condition name in GO1_EVAL_SUITE), GO1_SNAP_SEED (episode seed),
GO1_SNAP_OUT (directory), GO1_SNAP_TIMES (comma-separated seconds; default 0,2.5,5,7.5,10).
Needs rendering (no --no-rendering). Launch: scripts/snapshot_terrains.sh.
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
from utils.eval import suite as S  # noqa: E402

code, env = 0, None
try:
    from stable_baselines3 import PPO
    suite = S.load_suite()
    cond = suite["conditions"][os.environ["GO1_SNAP_COND"]]
    os.environ.update(S.eval_env_vars(suite))
    env = Go1Env(degradation_spec=DegradationSpec.for_condition("clean", mode="fixed"))
    env.set_degradation_spec(S.degradation_spec(cond))
    model = PPO.load(os.environ["GO1_SNAP_MODEL"], device="cpu")
    out = Path(os.environ["GO1_SNAP_OUT"]); out.mkdir(parents=True, exist_ok=True)
    tag = os.environ["GO1_SNAP_COND"]
    dt = env.timestep / 1000.0
    times = [float(t) for t in os.environ.get("GO1_SNAP_TIMES", "0,2.5,5,7.5,10").split(",")]
    want = {max(0, int(round(t / dt)) - 1): t for t in times}
    vp = env.supervisor.getRoot().getField("children")
    viewpoint = next(vp.getMFNode(i) for i in range(vp.getCount()) if vp.getMFNode(i).getTypeName() == "Viewpoint")
    orig_step, n = env.step, {"k": 0}

    def place_camera():
        import math
        p = env.trunk_node.getPosition()
        h = env.initial_heading
        bx, by = -h[0], -h[1]               # behind
        lx, ly = -h[1], h[0]                # left
        cam = [p[0] + 1.6 * bx + 1.5 * lx, p[1] + 1.6 * by + 1.5 * ly, p[2] + 0.75]
        dx, dy, dz = p[0] - cam[0], p[1] - cam[1], p[2] - cam[2]
        yaw = math.atan2(dy, dx); pitch = math.atan2(-dz, math.hypot(dx, dy))
        # rotation = yaw about z, then pitch about the new y axis, as one axis-angle
        cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        w, x, y, z = cy * cp, -sy * sp, cy * sp, sy * cp
        ang = 2 * math.acos(max(-1, min(1, w))); s = math.sqrt(max(1e-12, 1 - w * w))
        viewpoint.getField("position").setSFVec3f(cam)
        viewpoint.getField("orientation").setSFRotation([x / s, y / s, z / s, ang])

    def step(action):
        k = n["k"]
        place_camera()                      # rendered with this step, so no extra physics step is taken
        r = orig_step(action)
        n["k"] += 1
        ended = r[2] or r[3]
        if k in want or (ended and k < max(want)):
            t = want.get(k, (k + 1) * dt)
            env.supervisor.exportImage(str(out / f"{tag}_t{t:05.2f}.png"), 95)
        return r

    viewpoint.getField("follow").setSFString("")
    env.step = step
    seed = int(os.environ["GO1_SNAP_SEED"])
    m = S.run_episode(env, model, seed, cond, suite, True)
    print(f"[snap] {tag} seed {seed}: {m['end_reason']} fwd {m['forward_m']:.2f} m", flush=True)
except BaseException:
    traceback.print_exc()
    code = 1
finally:
    if env is not None:
        env.supervisor.simulationQuit(code)
    sys.exit(code)

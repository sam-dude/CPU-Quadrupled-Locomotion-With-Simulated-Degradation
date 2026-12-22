"""OI-11 check: is the sampled friction actually applied in Webots?

For each friction value the controller:
  1. sets it through the WP1 degradation spec and calls env.reset(),
  2. reads coulombFriction back from WorldInfo (go1_foot/floor_mat ContactProperties),
  3. holds the default pose, pushes the trunk forward with a fixed force and measures
     how far the trunk and feet slide. Lower friction should slide further.

Also checks the friction factor in sample mode (training ranges) a few times.
Writes results to training_logs/friction_check_<time>.json and prints PASS/FAIL.
Run with worlds/check_friction.wbt.
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from utils.envs.degradation import DegradationSpec  # noqa: E402
from utils.envs.go1_env import Go1Env  # noqa: E402

PUSH_FORCE_N = float(os.getenv("GO1_CHECK_PUSH_N", "120"))
SETTLE_S = 1.0
PUSH_S = 2.0
REST_S = 1.5
FIXED_VALUES = [None, 1.0, 0.6, 0.4, 0.2, 0.1]  # None = friction off (world nominal)
SAMPLE_EPISODES = 3


def seconds_to_steps(env, s):
    return max(1, int(round(s * 1000.0 / env.timestep)))


def read_world_friction(env):
    field = env._find_foot_floor_friction_field()  # fresh lookup, independent of the cached field
    return None if field is None else float(field.getMFFloat(0))


def label(env, text, line=0):
    env.supervisor.setLabel(line, text, 0.02, 0.02 + 0.05 * line, 0.08, 0xFFFFFF, 0.0, "Arial")


def run_episode(env, spec, name):
    env.set_degradation_spec(spec)
    env.reset()
    target = env.episode_degradation.friction
    expected = env.nominal_friction if target is None else target
    world_mu = read_world_friction(env)
    label(env, f"{name}: friction set to {expected:.2f}, read back from world {world_mu:.2f}")
    label(env, f"pushing trunk forward with {PUSH_FORCE_N:.0f} N ...", 1)

    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    body = env.trunk_node if env.trunk_node is not None else env.robot_node  # Robot root has no physics
    for _ in range(seconds_to_steps(env, SETTLE_S)):
        env.step(zero)

    trunk0 = np.array(body.getPosition()[:2])
    feet0 = env._read_foot_xy()
    for _ in range(seconds_to_steps(env, PUSH_S)):
        body.addForce([PUSH_FORCE_N, 0.0, 0.0], False)
        env.step(zero)
    trunk1 = np.array(body.getPosition()[:2])
    feet1 = env._read_foot_xy()

    trunk_slide = float(np.linalg.norm(trunk1 - trunk0))
    foot_slide = None
    if feet0 is not None and feet1 is not None:
        foot_slide = float(np.mean(np.linalg.norm(np.asarray(feet1) - np.asarray(feet0), axis=-1)))

    label(env, f"trunk moved {trunk_slide * 100:.1f} cm, feet slid "
               f"{'n/a' if foot_slide is None else f'{foot_slide * 100:.1f} cm'}", 1)
    for _ in range(seconds_to_steps(env, REST_S)):
        env.step(zero)

    ok = world_mu is not None and abs(world_mu - expected) < 1e-6
    row = {
        "episode": name,
        "mode": spec.mode,
        "friction_factor_on": spec.is_on("friction"),
        "expected_mu": expected,
        "world_mu_read_back": world_mu,
        "applied_ok": ok,
        "trunk_slide_m": trunk_slide,
        "mean_foot_slide_m": foot_slide,
    }
    print(f"[FRICTION CHECK] {json.dumps(row)}", flush=True)
    return row


def main():
    env = Go1Env(degradation_spec=DegradationSpec.for_condition("clean"), degradation_seed=0)
    print(f"[FRICTION CHECK] timestep={env.timestep} ms nominal_mu={env.nominal_friction} "
          f"push={PUSH_FORCE_N} N", flush=True)

    rows = []
    for value in FIXED_VALUES:
        if value is None:
            rows.append(run_episode(env, DegradationSpec.for_condition("clean"), "off (nominal)"))
        else:
            spec = DegradationSpec.for_condition("fric_only", mode="fixed", friction=value)
            rows.append(run_episode(env, spec, f"fixed mu={value}"))
    sample_spec = DegradationSpec.for_condition("fric_only", mode="sample")
    for i in range(SAMPLE_EPISODES):
        rows.append(run_episode(env, sample_spec, f"sampled #{i + 1}"))
    # Turning friction off again must restore the nominal value.
    rows.append(run_episode(env, DegradationSpec.for_condition("clean"), "off again (restore)"))

    all_applied = all(r["applied_ok"] for r in rows)
    fixed = [r for r in rows if r["mode"] == "fixed"]
    fixed_sorted = sorted(fixed, key=lambda r: -r["expected_mu"])
    slides = [r["trunk_slide_m"] for r in fixed_sorted]
    slide_monotone = all(b >= a - 0.005 for a, b in zip(slides, slides[1:]))
    low, high = fixed_sorted[-1], fixed_sorted[0]
    slide_effect = low["trunk_slide_m"] > high["trunk_slide_m"] + 0.02

    verdict = "PASS" if (all_applied and slide_effect) else "FAIL"
    summary = {
        "verdict": verdict,
        "all_values_applied": all_applied,
        "low_mu_slides_more_than_high_mu": slide_effect,
        "slide_monotone_in_mu": slide_monotone,
        "timestep_ms": env.timestep,
        "nominal_mu": env.nominal_friction,
        "push_force_n": PUSH_FORCE_N,
        "rows": rows,
    }
    out_dir = workspace_root / "training_logs"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"friction_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"[FRICTION CHECK] {verdict} applied={all_applied} slide_effect={slide_effect} "
          f"monotone={slide_monotone} -> {out}", flush=True)
    label(env, f"OI-11 friction check: {verdict}", 0)
    label(env, "all values applied" if all_applied else "some values NOT applied", 1)
    env.supervisor.simulationSetMode(env.supervisor.SIMULATION_MODE_PAUSE)
    env.supervisor.step(env.timestep)


if __name__ == "__main__":
    main()

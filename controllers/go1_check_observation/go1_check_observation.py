"""WP2 runtime check: timestep and observation layout against the Webots devices.

Run worlds/check_observation.wbt (copy of world.wbt with this controller).
Webots may drop the last stdout lines on quit; the JSON file is the record.
Clean episode: every observation block must equal the device reading it names in
utils/envs/observation.py. IMU noise+bias episode: roll/pitch/yaw change, gyro does not.
Writes training_logs/observation_check_<time>.json and quits with 0 (pass) or 1.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

workspace_root = Path(__file__).resolve().parents[2]
if str(workspace_root) not in sys.path:
    sys.path.append(str(workspace_root))

from utils.envs.degradation import DegradationSpec  # noqa: E402
from utils.envs.go1_env import Go1Env  # noqa: E402
from utils.envs.observation import OBS_DIM, assert_observation, obs_slices  # noqa: E402

S = obs_slices()
results: list[dict] = []


def check(ok: bool, msg: str, **extra) -> None:
    print(("PASS " if ok else "FAIL ") + msg + (f" {extra}" if extra else ""), flush=True)
    results.append({"ok": bool(ok), "check": msg, **{k: float(v) for k, v in extra.items()}})


def device_readings(env: Go1Env) -> dict[str, np.ndarray]:
    touch = np.array([1.0 if env._safe_touch_scalar(s) > env.contact_threshold else 0.0
                      for s in env.foot_touch_sensors]) if env.foot_touch_sensors else np.zeros(4)
    return {
        "joint_pos": np.array([s.getValue() for s in env.joint_sensors]),
        "base_rpy": np.array(env.imu.getRollPitchYaw()),
        "base_ang_vel": np.array(env.gyro.getValues()),
        "foot_contact": touch,
    }


env = Go1Env(degradation_spec=DegradationSpec(enabled=frozenset(), mode="fixed", condition="clean"))
obs, info = env.reset(seed=0)
check(info["basic_timestep_ms"] == 32.0, "basicTimeStep read at runtime is 32 ms", value=info["basic_timestep_ms"])
check(env.observation_space.shape == (OBS_DIM,), "observation_space is (34,)")

prev = obs
max_err = {k: 0.0 for k in ("joint_pos", "joint_vel", "base_rpy", "base_ang_vel", "foot_contact")}
contacts_seen = 0.0
for t in range(60):
    action = 0.3 * np.sin(0.2 * t + np.arange(12))
    obs, _, term, trunc, _ = env.step(action)
    assert_observation(obs, "step obs")
    dev = device_readings(env)
    for k in ("joint_pos", "base_rpy", "base_ang_vel", "foot_contact"):
        max_err[k] = max(max_err[k], float(np.max(np.abs(obs[S[k]] - dev[k]))))
    fd = (obs[S["joint_pos"]] - prev[S["joint_pos"]]) / env.dt
    max_err["joint_vel"] = max(max_err["joint_vel"], float(np.max(np.abs(obs[S["joint_vel"]] - fd))))
    contacts_seen = max(contacts_seen, float(obs[S["foot_contact"]].sum()))
    prev = obs
    if term or trunc:
        break
for k, err in max_err.items():
    check(err < 1e-9, f"clean: {k} equals its device reading", max_abs_err=err)
check(contacts_seen > 0, "clean: at least one foot contact seen", max_contacts=contacts_seen)

env.set_degradation_spec(DegradationSpec(enabled=frozenset({"imu_noise", "imu_bias"}), mode="fixed", condition="custom"))
obs, _ = env.reset(seed=1)
rpy_diff, gyro_diff = 0.0, 0.0
for t in range(20):
    obs, *_ = env.step(np.zeros(12))
    dev = device_readings(env)
    rpy_diff = max(rpy_diff, float(np.max(np.abs(obs[S["base_rpy"]] - dev["base_rpy"]))))
    gyro_diff = max(gyro_diff, float(np.max(np.abs(obs[S["base_ang_vel"]] - dev["base_ang_vel"]))))
check(rpy_diff > 1e-3, "IMU on: roll/pitch/yaw perturbed", max_abs_diff=rpy_diff)
check(gyro_diff < 1e-9, "IMU on: gyro untouched", max_abs_diff=gyro_diff)

ok = all(r["ok"] for r in results)
out = workspace_root / "training_logs" / f"observation_check_{datetime.now():%Y%m%d_%H%M%S}.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"pass": ok, "webots_timestep_ms": env.basic_timestep_ms, "results": results}, indent=2))
print(f"{'PASS' if ok else 'FAIL'} -> {out}", flush=True)
env.supervisor.simulationQuit(0 if ok else 1)

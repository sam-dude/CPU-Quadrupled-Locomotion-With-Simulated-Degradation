"""WP6 offline check of utils/eval/metrics.py on synthetic episodes with known answers. No Webots.
Run: .venv/bin/python scripts/check_metrics.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.eval.metrics import debounce, episode_metrics, push_metrics  # noqa: E402
from utils.eval.suite import load_suite, start_state  # noqa: E402

suite = load_suite()
dt, n, v = 0.032, 400, 0.5          # 12.8 s at 0.5 m/s
yaw0 = 0.3
h = np.array([np.cos(yaw0), np.sin(yaw0)])
left = np.array([-h[1], h[0]])
t = np.arange(1, n + 1) * dt
pos = np.zeros((n, 3)); pos[:, :2] = np.outer(v * t, h) + 0.2 * left; pos[:, 2] = 0.3
vel = np.zeros((n, 3)); vel[:, :2] = v * h
rpy = np.zeros((n, 3)); rpy[:, 2] = yaw0 + 0.1
gyro = np.zeros((n, 3))
# trot: period 16 steps (0.512 s), stance 10 steps, swing 6 steps; diagonal pairs half a period apart
phase = np.arange(n) % 16
cA = (phase < 10).astype(float); cB = (((np.arange(n) + 8) % 16) < 10).astype(float)
contact = np.stack([cA, cB, cB, cA], axis=1)
raw = contact.copy(); raw[50, 0] = 1 - raw[50, 0]     # one-step glitch, removed by the debounce
feet = np.zeros((n, 4, 3))
for f in range(4):
    x = np.cumsum(np.where(contact[:, f] > 0, 0.001, 2 * v * dt))   # 1 mm slip per stance step
    feet[:, f, :2] = np.outer(x, h)
slip_vel = np.where(contact > 0, 0.03, np.nan); slip_vel[::10, 0] = np.where(contact[::10, 0] > 0, 0.2, np.nan)
log = dict(pos=pos, vel=vel, rpy=rpy, gyro=gyro, foot_pos=feet, contact=raw, slip_vel=slip_vel, power=np.full(n, 40.0),
           env_slip=np.full(n, 0.002), env_intended=np.full(n, 0.004))
ctx = dict(start_xy=np.zeros(2), start_yaw=yaw0, heading=h, fell=False, cmd_speed=0.8, dt=dt,
           horizon_steps=n, cfg=suite["metrics"], completion=suite["completion"])
m = episode_metrics(log, ctx)

T = n * dt
fwd = v * T
checks = {
    "forward_m": fwd, "cross_track_final_m": 0.2, "heading_err_final_rad": 0.1, "track_err_mps": 0.3,
    "mean_speed_mps": v, "power_w": 40.0, "energy_j": 40.0 * T,
    "cot": 40.0 * T / (13.1 * 9.81 * fwd), "slip_ratio_env": 0.5, "duty_factor": 10 / 16,
    "gait_freq_hz": 1 / 0.512, "swing_s": 6 * dt, "pause_ratio": 0.0, "survival": 1, "completed": 1,
    "full_contact_ratio": 4 / 16, "no_contact_ratio": 0.0,
}
fails = []
for k, exp in checks.items():
    tol = 0.03 * abs(exp) + 1e-6 if k in ("gait_freq_hz", "duty_factor", "full_contact_ratio", "stride_m") else 1e-6 * max(1, abs(exp))
    if not abs(m[k] - exp) <= tol:
        fails.append(f"{k}: got {m[k]:.6f}, expected {exp:.6f}")
# stance slip: 1 mm per step with the foot in contact at t-1 and t
r = raw > 0.5
exp_slip = float(np.sum(np.linalg.norm(np.diff(feet[:, :, :2], axis=0), axis=2)[r[1:] & r[:-1]]))
if abs(m["stance_slip_centre_m"] - exp_slip) > 1e-3 * exp_slip:
    fails.append(f"stance_slip_centre_m: got {m['stance_slip_centre_m']:.5f}, expected ~{exp_slip:.5f}")
ok = np.isfinite(slip_vel)
if abs(m["stance_slip_m"] - np.nansum(slip_vel) * dt) > 1e-9 or abs(m["slip_speed_mps"] - np.nanmean(slip_vel)) > 1e-9:
    fails.append(f"contact slip: {m['stance_slip_m']}, {m['slip_speed_mps']}")
if abs(m["slip_share_sliding"] - np.mean(slip_vel[ok] > 0.05)) > 1e-9 or not 0 < m["slip_share_sliding"] < 0.1:
    fails.append(f"slip_share_sliding {m['slip_share_sliding']}")
# debounce removes the glitch: transitions equal the clean pattern's
clean_tr = int(np.abs(np.diff(contact, axis=0)).sum())
if m["contact_transitions"] != clean_tr:
    fails.append(f"contact_transitions {m['contact_transitions']} != {clean_tr} (glitch not debounced)")

# fall: no survival, no completion, time to fall = duration
m2 = episode_metrics({k: v_[:100] for k, v_ in log.items()}, {**ctx, "fell": True})
if not (m2["survival"] == 0 and m2["completed"] == 0 and abs(m2["time_to_fall_s"] - 100 * dt) < 1e-9):
    fails.append(f"fall handling: {m2['survival'], m2['completed'], m2['time_to_fall_s']}")
# too far off the line: not completed
m3 = episode_metrics({**log, "pos": pos + np.r_[0.6 * left, 0]}, ctx)
if m3["completed"] != 0:
    fails.append("completion ignores cross-track")
# push: lateral velocity spike of 0.7 m/s at steps 94..96
vel_p = vel.copy(); vel_p[94:97, :2] += 0.7 * left
pm = push_metrics({**log, "vel": vel_p}, ctx, 94, 3)
if abs(pm["push_peak_lat_vel_mps"] - 0.7) > 1e-9 or pm["push_recovered"] != 1:
    fails.append(f"push metrics {pm}")
# start state: deterministic per seed, within bounds, different across seeds
a, b, c2 = start_state(1, suite["start_state"]), start_state(1, suite["start_state"]), start_state(2, suite["start_state"])
ss = suite["start_state"]
if not (a["start_yaw"] == b["start_yaw"] and np.array_equal(a["joint_offsets"], b["joint_offsets"])
        and a["start_yaw"] != c2["start_yaw"] and abs(a["start_yaw"]) <= ss["yaw_rad"]
        and np.all(np.abs(a["joint_offsets"]) <= ss["joint_offset_rad"])):
    fails.append("start_state not deterministic / bounded")

print("\n".join(fails) if fails else f"check_metrics: all {len(checks) + 7} checks passed")
sys.exit(1 if fails else 0)

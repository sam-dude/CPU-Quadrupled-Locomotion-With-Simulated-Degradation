"""Evaluation metrics (WP6). One function, `episode_metrics`, turns one episode's per-step log into
one row of the per-episode CSV. Pure numpy, no Webots, so scripts/check_metrics.py tests it offline.

Per-step log (arrays of length n, one entry per policy step of dt seconds, recorded AFTER the step):
    pos        (n, 3)  trunk position, world frame [m]
    vel        (n, 3)  trunk linear velocity, world frame [m/s]
    rpy        (n, 3)  true roll, pitch, yaw from the IMU (not degraded) [rad]
    gyro       (n, 3)  body angular velocity [rad/s]
    foot_pos   (n, 4, 3) foot positions, world frame [m], order FL FR RL RR (Go1Env.foot_nodes)
    contact    (n, 4)  raw foot contact (0/1) from Go1Env's selected contact source
    slip_vel   (n, 4)  horizontal sliding speed of each foot's material at its ground contact points
                       [m/s] (suite.ContactSlip: net displacement over the step of the foot material that was at the contact at t-1; NaN unless in contact at t-1 and t)
    power      (n,)    mechanical power sum_j |tau_j * omega_j| [W] (Go1Env step_mechanical_power_w)
    env_slip   (n,)    Go1Env true_stance_slip_distance_step_m (NaN when not valid)
    env_intended (n,)  Go1Env true_stance_intended_distance_step_m (NaN when not valid)
Context: start_xy (2,), start_yaw (rad, IMU yaw after settling), heading (2,) unit start heading,
fell (bool), cmd_speed (m/s), dt (s), horizon_steps, cfg (eval_suite.json "metrics" and "completion").

Definitions (every rate is per episode; aggregation over episodes/seeds happens in WP8):
    survival            1 if the episode reached the horizon without a fall, else 0.
    fell                1 if Go1Env ended the episode with a fall (|roll| or |pitch| > 1 rad, or
                        trunk height < spawn height - 0.12 m).
    time_to_fall_s      time of the fall (steps x dt); NaN if no fall.
    forward_m           final trunk displacement along the start heading.
    cross_track_final_m signed final displacement perpendicular to the start heading (left +).
    cross_track_max_m   max |cross-track| over the episode.
    cross_track_rms_m   RMS cross-track over the episode.
    heading_err_final_rad |wrap(yaw_end - start_yaw)|.
    heading_err_mean_rad  mean |wrap(yaw - start_yaw)|.
    track_err_mps       mean |v_fwd - cmd_speed|, v_fwd = trunk velocity along the start heading.
    mean_speed_mps      forward_m / episode duration.
    power_w             mean mechanical power; energy_j = sum(power) x dt.
    cot                 energy_j / (m g forward_m); NaN if forward_m < min_distance_for_cot_m.
    slip_ratio_env      sum(env_slip) / sum(env_intended) over valid steps (old metric,
                        go1_eval_paper_metrics.py); NaN if no valid step.
    stance_slip_m       sum over feet and steps of slip_vel x dt (contact material sliding distance,
                        OI-36); stance_slip_m_per_m = stance_slip_m / forward_m, NaN if forward_m < min_distance_for_cot_m
                        (it diverges for a robot that does not move; use slip_speed_mps there).
    slip_speed_mps      mean slip_vel over foot-steps with a contact point; NaN if none.
    slip_share_sliding  share of contact foot-steps with slip_vel > 0.05 m/s.
    stance_slip_centre_m  old measure, kept for comparison: horizontal displacement of the foot
                        centre while in raw contact at both t-1 and t (raw because the debounce
                        lags one step and would add lift-off motion); counts rolling as slip.
    full_contact_ratio  share of steps with all 4 feet in (debounced) contact; no_contact_ratio
                        share with none.
    contact_transitions debounced contact changes summed over the 4 feet; also per second.
                        Debounce: a new contact state counts only once it has held for
                        contact_debounce_steps consecutive steps.
    gait_freq_hz        touchdowns (debounced 0->1) per foot per second, mean over feet.
    stride_m            forward_m / mean touchdowns per foot; NaN if no touchdown.
    duty_factor         mean over feet of the share of steps in stance.
    swing_s             mean duration of complete swing phases (between a lift-off and the next
                        touchdown), all feet; NaN if none.
    pause_ratio         share of steps with horizontal trunk speed < pause_speed_mps.
    roll_var, pitch_var variance of roll and pitch [rad^2]; angvel_var = sum of the variances
                        of the three gyro axes [(rad/s)^2].
    completed           1 if no fall, forward_m >= min_forward_m and |cross_track_final_m| <=
                        max_cross_track_m (OI-32).
"""
from __future__ import annotations

import numpy as np

FOOT_ORDER = ("FL", "FR", "RL", "RR")


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def debounce(raw: np.ndarray, k: int) -> np.ndarray:
    """raw (n, F) 0/1 -> debounced (n, F): the state switches only after k equal raw samples.
    The first sample sets the initial state."""
    raw = np.asarray(raw, dtype=np.int8)
    out = np.empty_like(raw)
    if raw.size == 0:
        return out
    state = raw[0].copy()
    run = np.ones(raw.shape[1], dtype=np.int64)
    out[0] = state
    for t in range(1, raw.shape[0]):
        same = raw[t] == raw[t - 1]
        run = np.where(same, run + 1, 1)
        flip = (raw[t] != state) & (run >= k)
        state = np.where(flip, raw[t], state)
        out[t] = state
    return out


def _phases(c: np.ndarray, dt: float) -> tuple[int, list[float]]:
    """One foot's debounced contact (n,) -> (touchdowns, complete swing durations in s)."""
    d = np.diff(c.astype(np.int8))
    touchdowns = np.flatnonzero(d == 1)
    liftoffs = np.flatnonzero(d == -1)
    swings = []
    for lo in liftoffs:
        nxt = touchdowns[touchdowns > lo]
        if nxt.size:
            swings.append(float((nxt[0] - lo) * dt))
    return int(touchdowns.size), swings


def episode_metrics(log: dict, ctx: dict) -> dict:
    cfg = ctx["cfg"]
    dt = float(ctx["dt"])
    n = int(len(log["power"]))
    if n == 0:
        raise ValueError("empty episode log")
    h = np.asarray(ctx["heading"], dtype=float)
    left = np.array([-h[1], h[0]])
    d_xy = np.asarray(log["pos"])[:, :2] - np.asarray(ctx["start_xy"])
    fwd = d_xy @ h
    xt = d_xy @ left
    yaw_err = wrap(np.asarray(log["rpy"])[:, 2] - ctx["start_yaw"])
    vel = np.asarray(log["vel"])
    v_fwd = vel[:, :2] @ h
    duration = n * dt
    fell = bool(ctx["fell"])
    forward_m = float(fwd[-1])

    power = np.asarray(log["power"], dtype=float)
    energy = float(np.sum(power) * dt)
    mg = float(cfg["robot_mass_kg"]) * float(cfg["gravity"])
    cot = energy / (mg * forward_m) if forward_m >= float(cfg["min_distance_for_cot_m"]) else np.nan

    es, ei = np.asarray(log["env_slip"], float), np.asarray(log["env_intended"], float)
    valid = np.isfinite(es) & np.isfinite(ei)
    slip_env = float(es[valid].sum() / max(ei[valid].sum(), 1e-9)) if valid.any() else np.nan

    raw = np.asarray(log["contact"]) > 0.5
    c = debounce(raw, int(cfg["contact_debounce_steps"]))
    foot_xy = np.asarray(log["foot_pos"])[:, :, :2]
    both = raw[1:] & raw[:-1]   # raw, not debounced: the debounce lags and would count lift-off motion
    disp = np.linalg.norm(np.diff(foot_xy, axis=0), axis=2)
    centre_slip = float(np.sum(disp[both])) if n > 1 else 0.0
    sv = np.asarray(log["slip_vel"], float)
    sv_ok = np.isfinite(sv)
    stance_slip = float(np.sum(sv[sv_ok]) * dt)
    transitions = int(np.sum(np.abs(np.diff(c.astype(np.int8), axis=0)))) if n > 1 else 0
    tds, swings = zip(*(_phases(c[:, f], dt) for f in range(c.shape[1])))
    swings = [s for per in swings for s in per]
    mean_td = float(np.mean(tds))

    speed_xy = np.linalg.norm(vel[:, :2], axis=1)
    rpy = np.asarray(log["rpy"])
    gyro = np.asarray(log["gyro"])
    comp = ctx["completion"]
    return {
        "steps": n,
        "duration_s": duration,
        "survival": int((not fell) and n >= int(ctx["horizon_steps"])),
        "fell": int(fell),
        "time_to_fall_s": duration if fell else np.nan,
        "forward_m": forward_m,
        "cross_track_final_m": float(xt[-1]),
        "cross_track_max_m": float(np.max(np.abs(xt))),
        "cross_track_rms_m": float(np.sqrt(np.mean(xt ** 2))),
        "heading_err_final_rad": float(abs(yaw_err[-1])),
        "heading_err_mean_rad": float(np.mean(np.abs(yaw_err))),
        "track_err_mps": float(np.mean(np.abs(v_fwd - float(ctx["cmd_speed"])))),
        "mean_speed_mps": forward_m / duration,
        "power_w": float(np.mean(power)),
        "energy_j": energy,
        "cot": float(cot),
        "slip_ratio_env": slip_env,
        "stance_slip_m": stance_slip,
        "stance_slip_m_per_m": (stance_slip / forward_m if forward_m >= float(cfg["min_distance_for_cot_m"])
                                else np.nan),
        "slip_speed_mps": float(np.mean(sv[sv_ok])) if sv_ok.any() else np.nan,
        "slip_share_sliding": float(np.mean(sv[sv_ok] > 0.05)) if sv_ok.any() else np.nan,
        "stance_slip_centre_m": centre_slip,
        "full_contact_ratio": float(np.mean(c.sum(axis=1) == 4)),
        "no_contact_ratio": float(np.mean(c.sum(axis=1) == 0)),
        "contact_transitions": transitions,
        "contact_transitions_per_s": transitions / duration,
        "gait_freq_hz": mean_td / duration,
        "stride_m": forward_m / mean_td if mean_td > 0 else np.nan,
        "duty_factor": float(np.mean(c)),
        "swing_s": float(np.mean(swings)) if swings else np.nan,
        "pause_ratio": float(np.mean(speed_xy < float(cfg["pause_speed_mps"]))),
        "roll_var": float(np.var(rpy[:, 0])),
        "pitch_var": float(np.var(rpy[:, 1])),
        "angvel_var": float(np.sum(np.var(gyro, axis=0))),
        "completed": int((not fell) and forward_m >= float(comp["min_forward_m"])
                         and abs(float(xt[-1])) <= float(comp["max_cross_track_m"])),
    }


def push_metrics(log: dict, ctx: dict, push_start_step: int, push_steps: int, window_s: float = 2.0) -> dict:
    """Push test extras. lateral = start-heading left axis; sign is the push direction.
    push_peak_lat_vel_mps   max |lateral trunk velocity| from push start to push start + window_s.
    push_lat_disp_m         |cross-track change| from push start to push start + window_s.
    push_heading_change_rad |wrap(yaw change)| over the same window.
    push_recovered          1 if no fall before the end of the window."""
    dt = float(ctx["dt"])
    h = np.asarray(ctx["heading"], float)
    left = np.array([-h[1], h[0]])
    n = len(log["power"])
    s0 = min(push_start_step, n - 1)
    s1 = min(push_start_step + int(round(window_s / dt)), n - 1)
    pos = np.asarray(log["pos"])[:, :2]
    vlat = np.asarray(log["vel"])[s0:s1 + 1, :2] @ left
    fell_in_window = bool(ctx["fell"]) and n - 1 <= push_start_step + int(round(window_s / dt))
    return {
        "push_peak_lat_vel_mps": float(np.max(np.abs(vlat))) if vlat.size else np.nan,
        "push_lat_disp_m": float(abs((pos[s1] - pos[s0]) @ left)),
        "push_heading_change_rad": float(abs(wrap(log["rpy"][s1][2] - log["rpy"][s0][2]))),
        "push_recovered": int(not fell_in_window and n > push_start_step),
    }

"""Frozen evaluation suite runner (WP6). Runs inside Webots (controllers/go1_eval), one launch
per world group, because terrains are separate world files and Go1Env reads its GO1_* vars once.

    run_world(world, model_path, make_env)

Env vars: GO1_EVAL_MODEL (SB3 .zip), GO1_EVAL_WORLD (key of eval_suite.json "worlds"),
GO1_EVAL_ACTIONS (deterministic | stochastic, default from the suite), GO1_EVAL_OUT (output dir;
default <run dir>/eval/<actions>), smoke only: GO1_EVAL_EPISODES (first k seeds),
GO1_EVAL_CONDITIONS (comma list).

Output per condition in <out>/<condition>/: episodes.csv (one row per episode, metrics.py),
steps.csv.gz (raw per-step log), summary.json (episode means, counts, suite hash, model hash).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from utils.eval.metrics import FOOT_ORDER, episode_metrics, push_metrics
from utils.experiment.config import CONFIG_DIR, REPO_ROOT, _load, _strip_notes, env_vars
from utils.experiment.run_record import RUNS_DIR, git_state, hardware_info
from utils.logging.progress_log import write_progress_event
from utils.experiment.seeding import evaluation_episode_seeds

SUITE_PATH = CONFIG_DIR / os.environ.get("GO1_EVAL_SUITE", "eval_suite.json")  # or a supplement (OI-43)
START_STATE_KEY = 6   # SeedSequence([episode_seed, 6]): start yaw, joint offsets, push sign
ACTION_KEY = 7        # SeedSequence([episode_seed, 7]): torch seed for stochastic actions

STEP_COLUMNS = (["episode_seed", "step", "t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw",
                 "gx", "gy", "gz"]
                + [f"{f}_foot_{a}" for f in FOOT_ORDER for a in "xyz"]
                + [f"{f}_contact" for f in FOOT_ORDER]
                + [f"{f}_slip_vel" for f in FOOT_ORDER]
                + [f"q{i}" for i in range(12)] + ["power_w", "env_slip_m", "env_intended_m"]
                + [f"a{i}" for i in range(12)] + ["push_fx", "push_fy"])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_suite(path: Path = SUITE_PATH) -> dict:
    return _strip_notes(_load(path))


def suite_hash(suite: dict) -> str:
    return hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()[:16]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def eval_env_vars(suite: dict) -> dict[str, str]:
    """base.json env + k_c (as the trainer passes it) + the suite's overrides."""
    base = _strip_notes(_load(CONFIG_DIR / "base.json"))
    env = dict(base["env"])
    k_c = base["k_c"]
    env.update(PENALTY_CURRICULUM_START=k_c["start"], PENALTY_CURRICULUM_END=k_c["end"],
               PENALTY_CURRICULUM_EPISODES=k_c["episodes"])
    env.update(suite["env_overrides"])
    return env_vars({"env": env})


def default_out_dir(model_path: Path, actions: str) -> Path:
    """runs/<id>/checkpoints/final/model.zip -> runs/<id>/eval/<actions>; else <model dir>/eval/<actions>."""
    p = Path(model_path).resolve()
    run_dir = next((a.parent for a in p.parents if a.name == "checkpoints"), p.parent)
    return run_dir / "eval" / actions


def conditions_for_world(suite: dict, world: str, only: list[str] | None = None) -> dict:
    conds = {k: v for k, v in suite["conditions"].items() if v["world"] == world}
    if only:
        unknown = set(only) - set(suite["conditions"])
        if unknown:
            raise ValueError(f"unknown conditions {sorted(unknown)}")
        conds = {k: v for k, v in conds.items() if k in only}
    return conds


def start_state(episode_seed: int, ss_cfg: dict) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([int(episode_seed), START_STATE_KEY]))
    yaw = float(rng.uniform(-ss_cfg["yaw_rad"], ss_cfg["yaw_rad"]))
    offsets = rng.uniform(-ss_cfg["joint_offset_rad"], ss_cfg["joint_offset_rad"], 12)
    push_sign = 1.0 if rng.random() < 0.5 else -1.0
    return {"full_reset": bool(ss_cfg["full_reset"]), "start_yaw": yaw, "joint_offsets": offsets,
            "push_sign": push_sign}


class ContactSlip:
    """Foot sliding at the contact (OI-36), net over each step like the other position metrics.
    At step t-1 the foot's contact point c (mean of its contact points) is stored in the foot's own
    frame; at step t that material point is mapped back to world with the foot's new pose. Its
    horizontal displacement / dt is the slip speed. Pure rolling moves the contact point but not
    the material point, so it gives zero. NaN unless the foot has contact points at t-1 and t.
    (An instantaneous v + w x r reading was tried first: contact chatter made it ~2x the net value.)"""

    def __init__(self, feet):
        self.feet = list(feet)
        self.local = [None] * len(self.feet)
        self.prev_c = [None] * len(self.feet)

    @staticmethod
    def _pose(foot):
        return np.asarray(foot.getOrientation(), float).reshape(3, 3), np.asarray(foot.getPosition(), float)

    def step(self, dt: float) -> list[float]:
        out = []
        for k, foot in enumerate(self.feet):
            cps = foot.getContactPoints(False) or foot.getContactPoints(True)
            R, p = self._pose(foot)
            v = np.nan
            if cps:
                c = np.mean([cp.point for cp in cps], axis=0)
                if self.local[k] is not None:
                    d = R @ self.local[k] + p - self.prev_c[k]
                    v = float(np.hypot(d[0], d[1]) / dt)
                self.local[k], self.prev_c[k] = R.T @ (c - p), c
            else:
                self.local[k] = None
            out.append(v)
        return out


def degradation_spec(cond: dict):
    from utils.envs.degradation import DegradationSpec
    extra = {"friction": cond["friction"]} if "friction" in cond else {}
    return DegradationSpec.for_condition(cond["degradation"], mode="fixed", **extra)


def run_episode(env, model, episode_seed: int, cond: dict, suite: dict, deterministic: bool,
                writer=None) -> dict:
    ss = start_state(episode_seed, suite["start_state"])
    if not deterministic:
        import torch
        torch.manual_seed(int(np.random.SeedSequence([int(episode_seed), ACTION_KEY]).generate_state(1)[0]))
    obs, info0 = env.reset(seed=int(episode_seed),
                           options={k: ss[k] for k in ("full_reset", "start_yaw", "joint_offsets")})
    dt = env.timestep / 1000.0
    horizon = int(round(float(cond.get("episode_seconds", suite["episode_seconds"])) / dt))
    push = cond.get("push")
    p0 = p1 = -1
    if push:
        p0 = int(round(push["start_s"] / dt))
        p1 = p0 + max(1, int(round(push["duration_s"] / dt)))
    h = np.asarray(env.initial_heading, float)
    left = np.array([-h[1], h[0]])
    start_xy = np.array(env.trunk_node.getPosition()[:2])
    start_yaw = float(env.imu.getRollPitchYaw()[2])
    keys = ("pos", "vel", "rpy", "gyro", "foot_pos", "contact", "slip_vel", "power", "env_slip", "env_intended")
    log = {k: [] for k in keys}
    fell, reason = False, "horizon"
    slipper = ContactSlip(env.foot_nodes) if env.foot_nodes else None
    if slipper:
        slipper.step(dt)   # store the contact points at the start state
    for step in range(horizon):
        action, _ = model.predict(obs, deterministic=deterministic)
        f_xy = np.zeros(2)
        if push and p0 <= step < p1:
            f_xy = float(push["force_n"]) * ss["push_sign"] * left
            env.trunk_node.addForce([float(f_xy[0]), float(f_xy[1]), 0.0], False)
        obs, _, term, trunc, info = env.step(action)
        pos = env.trunk_node.getPosition()
        vel = env.trunk_node.getVelocity()[:3]
        rpy = env.imu.getRollPitchYaw()
        gyro = env.gyro.getValues()
        feet = np.array([n.getPosition() for n in env.foot_nodes]) if env.foot_nodes else np.full((4, 3), np.nan)
        contact = info.get("foot_contact_vector") or [np.nan] * 4
        slip_vel = slipper.step(dt) if slipper else [np.nan] * 4
        q = [s.getValue() for s in env.joint_sensors]
        row = dict(pos=pos, vel=vel, rpy=rpy, gyro=gyro, foot_pos=feet, contact=contact, slip_vel=slip_vel,
                   power=float(info.get("step_mechanical_power_w", 0.0)),
                   env_slip=float(info.get("true_stance_slip_distance_step_m", np.nan)),
                   env_intended=float(info.get("true_stance_intended_distance_step_m", np.nan)))
        for k in keys:
            log[k].append(row[k])
        if writer is not None:
            writer.writerow([int(episode_seed), step, round((step + 1) * dt, 4), *pos, *vel, *rpy, *gyro,
                             *feet.ravel(), *contact, *slip_vel, *q, row["power"], row["env_slip"], row["env_intended"],
                             *np.asarray(action).ravel(), *f_xy])
        if term or trunc:
            reason = str(info.get("termination_reason", "unknown"))
            fell = reason == "fall"
            break
    log = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    ctx = {"start_xy": start_xy, "start_yaw": start_yaw, "heading": h, "fell": fell,
           "cmd_speed": float(env._current_speed_target()), "dt": dt, "horizon_steps": horizon,
           "cfg": suite["metrics"], "completion": suite["completion"]}
    m = {"episode_seed": int(episode_seed), "end_reason": reason, **episode_metrics(log, ctx)}
    if push:
        m.update(push_metrics(log, ctx, p0, p1 - p0), push_sign=ss["push_sign"])
    deg = info0.get("degradation", {})
    m.update(start_yaw_offset_rad=ss["start_yaw"],
             **{k: deg.get(k) for k in ("deg_torque_scale", "deg_latency_ms", "deg_imu_noise_std",
                                        "deg_imu_bias_roll", "deg_imu_bias_pitch", "deg_imu_bias_yaw",
                                        "deg_friction")})
    return m


def _summary(rows: list[dict]) -> dict:
    out = {"episodes": len(rows)}
    for k, v in rows[0].items():
        if k in ("episode_seed", "end_reason") or not isinstance(v, (int, float, np.floating, np.integer)) or v is None:
            continue
        arr = np.array([r[k] if r[k] is not None else np.nan for r in rows], dtype=float)
        out[f"mean_{k}"] = float(np.nanmean(arr)) if np.isfinite(arr).any() else None
    out["end_reasons"] = {r: sum(x["end_reason"] == r for x in rows) for r in {x["end_reason"] for x in rows}}
    return out


def eval_log_name(model_path: Path, world: str) -> str:
    """Progress-log name: the model's folder under runs/ (checkpoints/... dropped) + ':eval_<world>'."""
    p = Path(model_path).resolve()
    try:
        rel = p.parent.relative_to(Path(RUNS_DIR).resolve()).parts
    except ValueError:
        rel = p.parent.parts[-2:]
    rel = rel[: rel.index("checkpoints")] if "checkpoints" in rel else rel
    return f"{'/'.join(rel) or p.stem}:eval_{world}"


def run_world(world: str, model_path: Path, make_env: Callable[[], object], out_dir: Path | None = None,
              actions: str | None = None, episodes: int | None = None, only: list[str] | None = None) -> dict:
    from stable_baselines3 import PPO

    suite = load_suite()
    actions = actions or suite["actions"]
    if actions not in ("deterministic", "stochastic"):
        raise ValueError(f"actions must be deterministic or stochastic, got {actions!r}")
    conds = conditions_for_world(suite, world, only)
    if not conds:
        raise ValueError(f"no conditions for world {world!r} (filter {only})")
    model_path = Path(model_path).resolve()
    out_dir = Path(out_dir) if out_dir else default_out_dir(model_path, actions)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = evaluation_episode_seeds()[: int(episodes or suite["episodes"])]

    os.environ.update(eval_env_vars(suite))
    env = make_env()
    model = PPO.load(str(model_path), device="cpu")
    meta = {"model": str(model_path.relative_to(REPO_ROOT)) if model_path.is_relative_to(REPO_ROOT) else str(model_path),
            "model_sha256": file_hash(model_path), "suite_hash": suite_hash(suite),
            "suite_version": suite["suite_version"], "actions": actions, "world": world,
            "world_file": suite["worlds"][world], "episodes": len(seeds), "git": git_state(),
            "hardware": hardware_info(), "timestep_ms": env.timestep}
    log_name = eval_log_name(model_path, world)
    log = lambda event, **kw: write_progress_event(log_name, event, run_dir=out_dir, **kw)  # noqa: E731
    log("eval_start", world=world, n_conditions=len(conds), conditions=list(conds), episodes=len(seeds),
        actions=actions, model=meta["model"], suite_version=suite["suite_version"], out_dir=str(out_dir),
        host=meta["hardware"].get("host"), pid=os.getpid())
    t_world = time.perf_counter()
    results = {}
    try:
        _run_conditions(env, model, conds, seeds, suite, actions, out_dir, meta, results, log)
    except BaseException as e:
        log("eval_failed", world=world, conditions_done=len(results), n_conditions=len(conds),
            elapsed_s=round(time.perf_counter() - t_world, 1), error=repr(e)[:300])
        raise
    log("eval_end", world=world, conditions_done=len(results), n_conditions=len(conds),
        elapsed_s=round(time.perf_counter() - t_world, 1))
    return results


def _run_conditions(env, model, conds, seeds, suite, actions, out_dir, meta, results, log) -> None:
    for name, cond in conds.items():
        env.set_degradation_spec(degradation_spec(cond))
        cdir = out_dir / name
        cdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        rows = []
        with gzip.open(cdir / "steps.csv.gz", "wt", newline="") as fz:
            w = csv.writer(fz)
            w.writerow(STEP_COLUMNS)
            for s in seeds:
                rows.append(run_episode(env, model, s, cond, suite, actions == "deterministic", w))
                r = rows[-1]
                print(f"[eval] {name} seed {s}: {r['end_reason']} fwd {r['forward_m']:.2f} m "
                      f"xt {r['cross_track_final_m']:+.2f} m completed {r['completed']}", flush=True)
        with (cdir / "episodes.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        summ = {**meta, "condition": name, "condition_spec": cond, **_summary(rows),
                "wall_s": round(time.perf_counter() - t0, 1), "done_utc": _now()}
        (cdir / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
        results[name] = summ
        print(f"[eval] {name} done: survival {summ['mean_survival']:.2f} completed {summ['mean_completed']:.2f} "
              f"fwd {summ['mean_forward_m']:.2f} m ({summ['wall_s']} s)", flush=True)
        log("eval_cond", condition=name, index=len(results), n_conditions=len(conds),
            **{k: summ.get(k) for k in ("mean_survival", "mean_completed", "mean_forward_m", "wall_s")})

"""BC data and BC checkpoint per base seed (WP5).

    collect_and_train(seed, make_env)   Webots stage 1: collect the dataset, train BC
    rollout(seed, make_env)             Webots stage 2: BC-only rollout in the training env
    push_check(make_env)                Webots: does a push on the trunk / Robot node move the robot?

Output in runs/bc/bc_s<seed>/: trajectory_data.npz, go1_bc_policy.zip (+ .meta.json),
bc_record.json (recipe, hashes, seed streams, collection summary, training, rollout).
Each stage needs its own Webots process because Go1Env reads its GO1_* vars once.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from utils.experiment.config import CONFIG_DIR, REPO_ROOT, _load, _strip_notes, env_vars, ppo_kwargs
from utils.experiment.run_record import git_state, hardware_info
from utils.experiment.seeding import SeedStreams, evaluation_episode_seeds

BC_CONFIG = CONFIG_DIR / "bc.json"
DATASET_NAME = "trajectory_data.npz"
MODEL_NAME = "go1_bc_policy"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_bc_config(path: Path = BC_CONFIG) -> dict:
    """GO1_BC_EXPERT, GO1_BC_COLLECTION and GO1_BC_OUTPUT_DIR override the expert, collection values and output dir (trials only;
    both end up in the stored config and its hash)."""
    cfg = _strip_notes(_load(path))
    if os.environ.get("GO1_BC_EXPERT"):
        cfg["collection"]["expert"] = os.environ["GO1_BC_EXPERT"]
    if os.environ.get("GO1_BC_COLLECTION"):  # JSON, e.g. '{"per_reset_warmup_steps": 0}'
        cfg["collection"].update(json.loads(os.environ["GO1_BC_COLLECTION"]))
    if os.environ.get("GO1_BC_OUTPUT_DIR"):
        cfg["output_dir"] = os.environ["GO1_BC_OUTPUT_DIR"]
    return cfg


def bc_config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def bc_dir(seed: int, cfg: dict | None = None) -> Path:
    cfg = cfg or load_bc_config()
    d = Path(cfg["output_dir"].format(seed=int(seed)))
    return d if d.is_absolute() else REPO_ROOT / d


def _rel(p: Path) -> str:
    try:
        return str(Path(p).relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _set_env(vars_: dict) -> None:
    # Same formatting as the trainer (booleans as "1"/"0", which is what Go1Env parses).
    os.environ.update(env_vars({"env": vars_}))


def _update_record(path: Path, **fields) -> dict:
    rec = json.loads(path.read_text()) if path.exists() else {}
    rec.update(fields)
    path.write_text(json.dumps(rec, indent=2, default=str))
    return rec


def collect_and_train(seed: int, make_env: Callable[[], object], cfg: dict | None = None) -> dict:
    from utils.pipelines.bc_pipeline import collect_reference_trajectory, train_bc_from_dataset

    cfg = cfg or load_bc_config()
    base = _strip_notes(_load(CONFIG_DIR / "base.json"))
    streams = SeedStreams(seed)
    out = bc_dir(seed, cfg)
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "bc_record.json"
    _update_record(rec_path, seed=int(seed), bc_config=cfg, bc_config_hash=bc_config_hash(cfg),
                   seed_streams=streams.as_dict(), git=git_state(), hardware=hardware_info(), started_utc=_now())

    _set_env(cfg["collection_env"])
    env = make_env()
    t0 = time.perf_counter()
    dataset = collect_reference_trajectory(
        env, output_path=out / DATASET_NAME, rng=streams.generator("bc_data"),
        **cfg["trot"], **cfg["collection"],
    )
    collect_s = round(time.perf_counter() - t0, 1)
    summary = json.loads(str(np.load(dataset)["summary_json"]))
    ds_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()[:16]
    _update_record(rec_path, collection={**summary, "wall_s": collect_s, "dataset": _rel(dataset),
                                         "dataset_sha256": ds_hash})

    pk = ppo_kwargs({"ppo": base["ppo"]})["policy_kwargs"]
    tr = cfg["training"]
    model_path = out / MODEL_NAME
    train_bc_from_dataset(
        env, dataset_path=dataset, output_model_path=model_path,
        n_epochs=tr["n_epochs"], batch_size=tr["batch_size"], learning_rate=tr["learning_rate"],
        heldout_fraction=tr["heldout_fraction"], seed=streams.int_seed("bc_training"), policy_kwargs=pk,
        extra_meta={"bc_seed": int(seed), "dataset_sha256": ds_hash, "collection_wall_s": collect_s,
                    "bc_config_hash": bc_config_hash(cfg)},
    )
    meta = json.loads((out / f"{MODEL_NAME}.zip.meta.json").read_text())
    rec = _update_record(rec_path, training={k: v for k, v in meta.items() if k != "loss_history"},
                         checkpoint=_rel(out / f"{MODEL_NAME}.zip"),
                         collect_train_done_utc=_now())
    return rec


def _trunk_progress(env, start_xy) -> dict:
    """Trunk displacement along / across the start heading, and final yaw (OI-31: independent
    of the Robot node's position)."""
    d = np.array(env.trunk_node.getPosition()[:2]) - start_xy
    h = env.initial_heading
    return {"trunk_forward_m": float(d @ h), "trunk_lateral_m": float(h[0] * d[1] - h[1] * d[0]),
            "final_yaw_rad": float(env.imu.getRollPitchYaw()[2] - env.initial_yaw)}


def rollout(seed: int, make_env: Callable[[], object], cfg: dict | None = None) -> dict:
    """Clean, deterministic BC-only rollout in the training env (base.json env vars)."""
    from stable_baselines3 import PPO

    from utils.envs.degradation import DegradationSpec

    cfg = cfg or load_bc_config()
    base = _strip_notes(_load(CONFIG_DIR / "base.json"))
    out = bc_dir(seed, cfg)
    env_vars = dict(base["env"])
    # Diagnostics only: GO1_BC_ROLLOUT_ENV='{"RESIDUAL_MAX_RAD": 0.45}' overrides training env vars.
    overrides = json.loads(os.environ.get("GO1_BC_ROLLOUT_ENV", "") or "{}")
    env_vars.update(overrides)
    _set_env(env_vars)
    env = make_env()
    env.set_degradation_spec(DegradationSpec.for_condition("clean", mode="fixed"))
    model = PPO.load(str(out / f"{MODEL_NAME}.zip"), device="cpu")
    episodes = []
    for ep_seed in evaluation_episode_seeds()[: int(cfg["rollout"]["episodes"])]:
        obs, _ = env.reset(seed=int(ep_seed))
        start_xy = np.array(env.trunk_node.getPosition()[:2])
        steps, clip, done, info, term = 0, [], False, {}, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            clip.append(float(info.get("action_clip_ratio", 0.0)))
            steps += 1
            done = term or trunc
        episodes.append({
            "episode_seed": int(ep_seed), "steps": steps, "terminated": bool(term),
            "termination_reason": info.get("termination_reason"),
            "forward_distance_m": float(info.get("forward_distance", 0.0)),
            "mean_action_clip_ratio": float(np.mean(clip)),
            **_trunk_progress(env, start_xy),
        })
        print(f"[bc rollout] s{seed} ep {ep_seed}: {episodes[-1]}", flush=True)
    summary = {
        "env": "training env (configs/base.json), clean, deterministic",
        "env_overrides": overrides,
        "episodes": episodes,
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_forward_distance_m": float(np.mean([e["forward_distance_m"] for e in episodes])),
        "share_terminated": float(np.mean([e["terminated"] for e in episodes])),
        "mean_trunk_forward_m": float(np.mean([e["trunk_forward_m"] for e in episodes])),
        "done_utc": _now(),
    }
    _update_record(out / "bc_record.json", **{("rollout_" + "_".join(f"{k}{v}" for k, v in overrides.items()))
                                              if overrides else "rollout": summary})
    return summary


def push_check(make_env: Callable[[], object], forces=(12.0, 120.0, 400.0), steps: int = 2) -> dict:
    """Standing robot, default pose, clean: push the trunk or the Robot node forward for `steps`
    steps; report the trunk's peak forward velocity and displacement after 1 s, minus no push."""
    from utils.envs.degradation import DegradationSpec

    env = make_env()
    env.set_degradation_spec(DegradationSpec.for_condition("clean", mode="fixed"))
    zero = np.zeros(12)

    def trial(body_name: str | None, force: float) -> tuple[float, float]:
        env.reset(seed=0)
        for _ in range(30):
            env.step(zero)
        trunk = env.trunk_node
        x0 = trunk.getPosition()[0]
        body = {"trunk": env.trunk_node, "robot": env.robot_node}.get(body_name)
        vmax = 0.0
        for i in range(32):
            if body is not None and i < steps:
                body.addForce([force, 0.0, 0.0], False)
            env.step(zero)
            vmax = max(vmax, abs(trunk.getVelocity()[0]))
        return trunk.getPosition()[0] - x0, vmax

    res = {"push_steps": steps, "timestep_ms": env.timestep}
    for force in forces:
        dx0, v0 = trial(None, force)
        row = {"none": {"dx_m": dx0, "peak_vx": v0}}
        for name in ("trunk", "robot"):
            dx, v = trial(name, force)
            row[name] = {"dx_m": dx - dx0, "peak_vx": v}
        res[f"{force:g}N"] = row
    print(f"[bc push_check] {res}", flush=True)
    return res


def trace(seed: int, make_env: Callable[[], object], episode_seed: int, cfg: dict | None = None) -> Path:
    """Diagnostics: one clean deterministic BC episode in the training env; per-step trunk
    position, velocity, attitude, contacts and actions to <bc dir>/trace_<episode_seed>.npz."""
    from stable_baselines3 import PPO

    from utils.envs.degradation import DegradationSpec

    cfg = cfg or load_bc_config()
    base = _strip_notes(_load(CONFIG_DIR / "base.json"))
    out = bc_dir(seed, cfg)
    _set_env(base["env"])
    env = make_env()
    env.set_degradation_spec(DegradationSpec.for_condition("clean", mode="fixed"))
    model = PPO.load(str(out / f"{MODEL_NAME}.zip"), device="cpu")
    obs, _ = env.reset(seed=int(episode_seed))
    rows, done = [], False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        p = env.trunk_node.getPosition()
        v = env.trunk_node.getVelocity()
        rt = env.robot_node.getField("translation").getSFVec3f()
        rp = env.robot_node.getPosition()
        rows.append(np.r_[p, v[:3], obs[24:34], action, info.get("forward_distance", 0.0), rt, rp])
        done = term or trunc
    path = out / f"trace_{episode_seed}.npz"
    np.savez(path, data=np.array(rows), reason=str(info.get("termination_reason")),
             columns=np.array(["x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "gx", "gy", "gz",
                               "cFL", "cFR", "cRL", "cRR"] + [f"a{i}" for i in range(12)] + ["fwd", "rtx", "rty", "rtz", "rpx", "rpy", "rpz"]))
    print(f"[bc trace] {path} steps={len(rows)} reason={info.get('termination_reason')}", flush=True)
    return path


def play(seed: int, make_env: Callable[[], object], who: str = "expert", episodes: int = 20,
         cfg: dict | None = None) -> None:
    """Viewing only (Webots GUI, real time): play the expert trot or the BC policy in the
    training env, clean, with an on-screen label showing trunk vs Robot-node position (OI-31)."""
    from utils.envs.degradation import DegradationSpec
    from utils.pipelines.bc_pipeline import get_trot_reference, get_unitree_trot_reference, heading_turn, to_normalized_action

    cfg = cfg or load_bc_config()
    base = _strip_notes(_load(CONFIG_DIR / "base.json"))
    _set_env(base["env"])
    env = make_env()
    env.set_degradation_spec(DegradationSpec.for_condition("clean", mode="fixed"))
    model = None
    if who == "bc":
        from stable_baselines3 import PPO
        model = PPO.load(str(bc_dir(seed, cfg) / f"{MODEL_NAME}.zip"), device="cpu")
    expert = cfg["collection"].get("expert", "joint_sine")
    sup = env.supervisor

    def label(i, text):
        sup.setLabel(i, text, 0.01, 0.01 + 0.045 * i, 0.07, 0xFFFFFF, 0.0, "Arial")

    for ep in range(episodes):
        obs, _ = env.reset()
        start = np.array(env.trunk_node.getPosition()[:2])
        t, done, step = 0.0, False, 0
        while not done:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            elif expert == "unitree_foot":
                hc = dict(cfg["collection"].get("heading_correction") or {})
                turn = 0.0
                if hc.pop("enabled", False):
                    turn = heading_turn(float(obs[26]) - env.initial_yaw, float(obs[29]), **hc)
                action = to_normalized_action(env, get_unitree_trot_reference(
                    t, turn=turn, **cfg["collection"].get("unitree_foot", {})))
            else:
                action = to_normalized_action(env, get_trot_reference(t, **cfg["trot"]))
            obs, _, term, trunc, info = env.step(action)
            t += env.timestep / 1000.0
            step += 1
            done = term or trunc
            tp, rp = np.array(env.trunk_node.getPosition()), np.array(env.robot_node.getPosition())
            d = tp[:2] - start
            label(0, f"{'BC policy s' + str(seed) if model else 'Expert: ' + expert}   episode {ep + 1}   t = {step * env.timestep / 1000:5.1f} s")
            label(1, f"trunk  x {tp[0]:6.2f}  y {tp[1]:6.2f}  z {tp[2]:5.3f} m")
            label(2, f"Robot node  x {rp[0]:6.2f}  y {rp[1]:6.2f}  z {rp[2]:5.3f} m   gap {1000 * np.linalg.norm(tp - rp):6.1f} mm")
            label(3, f"forward {d @ env.initial_heading:5.2f} m   env forward_distance {info.get('forward_distance', 0):5.2f} m   "
                     f"yaw {np.degrees(env.imu.getRollPitchYaw()[2] - env.initial_yaw):5.1f} deg")
        label(4, f"last episode: {info.get('termination_reason')} after {step} steps")

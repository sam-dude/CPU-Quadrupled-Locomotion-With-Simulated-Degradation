"""WP5 offline check: BC data fields, trajectory split, held-out loss, seeding, trainer compatibility.

Stand-in env with Go1Env's interface (34-D observation, residual clip, executed_action, trunk
push). No Webots. Usage: .venv/bin/python scripts/check_bc.py   -> PASS / FAIL lines.
"""
from __future__ import annotations

import inspect
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from utils.envs.observation import OBS_DIM, OBS_LABELS  # noqa: E402
from utils.experiment import bc  # noqa: E402
from utils.experiment.config import _strip_notes, ppo_kwargs  # noqa: E402
from utils.experiment.trainer import policy_hash  # noqa: E402
from utils.pipelines import bc_pipeline as P  # noqa: E402

FAILS: list[str] = []
TMP = Path(tempfile.mkdtemp(prefix="check_bc_"))


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


class Node:
    def __init__(self):
        self.forces = []

    def addForce(self, f, rel):
        self.forces.append(list(f))

    def getPosition(self):
        return [0.0, 0.0, 0.3]


class FakeGo1(gym.Env):
    timestep = 32

    def __init__(self, residual_max_rad=0.45, episode_len=400):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.default_pose_array = np.array([0.0, 0.8, -1.5] * 4)
        self.action_scale = 0.6
        self.residual_action_max = min(1.0, residual_max_rad / self.action_scale)
        self.trunk_node, self.robot_node = Node(), Node()
        self.episode_len, self.n, self.x = episode_len, 0, 0.0
        self.rng = np.random.default_rng(0)
        self.initial_heading = np.array([1.0, 0.0])

    def _obs(self):
        return self.rng.normal(size=OBS_DIM).astype(np.float32)

    def reset(self, seed=None, options=None):
        self.n, self.x = 0, 0.0
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        b = np.clip(a, -self.residual_action_max, self.residual_action_max)
        self.n += 1
        self.x += 0.01
        info = {"forward_distance": self.x, "action_clip_ratio": float(np.mean(np.abs(a - b))),
                "executed_action": b.tolist()}
        return self._obs(), 0.0, False, self.n >= self.episode_len, info


SMALL = dict(n_steps=1500, recording_warmup_steps=20, per_reset_warmup_steps=10, skip_initial_episodes=0,
             push_start_after_steps=0, sanity_forward_check_steps=40, sanity_min_forward_m=0.03,
             enable_random_pushes=True, push_interval_seconds=0.5, push_duration_steps=2,
             push_force_min_n=6.0, push_force_max_n=12.0, push_forward_bias=1.0, push_lateral_ratio=0.0,
             push_target="trunk", executed_diff_threshold=1e-6)


def collect(path, seed, residual=0.45, **over):
    env = FakeGo1(residual)
    cfg = bc.load_bc_config()
    P.collect_reference_trajectory(env, output_path=path, rng=np.random.default_rng(seed),
                                   **cfg["trot"], **{**SMALL, **over})
    return env, np.load(path)


def t_config():
    cfg = bc.load_bc_config()
    sig = inspect.signature(P.collect_reference_trajectory).parameters
    unknown = [k for k in {**cfg["trot"], **cfg["collection"]} if k not in sig]
    check(not unknown, f"bc.json trot/collection keys are collect_reference_trajectory args {unknown or ''}")
    tsig = inspect.signature(P.train_bc_from_dataset).parameters
    check(all(k in tsig for k in cfg["training"]), "bc.json training keys are train_bc_from_dataset args")
    check(bc.bc_dir(2) == REPO / "runs/bc/bc_s2", "output dir runs/bc/bc_s<seed> (matches base.json bc_init)")
    base = json.loads((REPO / "configs/base.json").read_text())
    check(base["bc_init"]["checkpoint"] == "runs/bc/bc_s{seed}/go1_bc_policy.zip", "base.json bc_init path matches")


def t_collection():
    env, d = collect(TMP / "a.npz", 1)
    n = len(d["observations"])
    fields = ["observations", "actions", "executed_actions", "push_flag", "push_magnitude_n",
              "time_since_push_s", "episode_id", "step_in_episode", "action_clip_ratio"]
    check(n == SMALL["n_steps"], f"recorded {n} steps")
    check(all(f in d.files and len(d[f]) == n for f in fields), "every per-step field saved, same length")
    check(tuple(d["obs_labels"].tolist()) == OBS_LABELS, "obs labels saved")
    pf, pm, ts = d["push_flag"].astype(bool), d["push_magnitude_n"], d["time_since_push_s"]
    check(pf.any() and np.all((pm[pf] >= 6) & (pm[pf] <= 12)) and np.all(pm[~pf] == 0),
          f"push flag/magnitude consistent ({int(pf.sum())} pushed steps, 6-12 N)")
    check(len(env.trunk_node.forces) > 0 and not env.robot_node.forces, "pushes go to the trunk, not the Robot node")
    check(np.all(ts[pf] < 0.07) and np.all((ts == -1) | (ts >= 0)), "time since push: 0..1 step when pushed, -1 before first")
    new_ep = np.r_[True, np.diff(d["episode_id"]) != 0]
    check(np.all(d["step_in_episode"][~new_ep] == d["step_in_episode"][np.r_[False, ~new_ep[1:]].nonzero()[0] - 1] + 1)
          if (~new_ep).any() else True, "step_in_episode increments within an episode")
    check(len(np.unique(d["episode_id"])) >= 3, f"{len(np.unique(d['episode_id']))} trajectories")
    s = json.loads(str(d["summary_json"]))
    diff = np.max(np.abs(d["executed_actions"] - d["actions"]), axis=1) > 1e-6
    check(abs(s["share_steps_executed_differs"] - diff.mean()) < 1e-9
          and abs(s["share_pushed_steps_executed_differs"] - diff[pf].mean()) < 1e-9,
          f"executed≠reference share: all {s['share_steps_executed_differs']:.3f}, pushed {s['share_pushed_steps_executed_differs']:.3f}")
    _, d2 = collect(TMP / "b.npz", 1)
    _, d3 = collect(TMP / "c.npz", 2)
    check(np.array_equal(d["push_magnitude_n"], d2["push_magnitude_n"]), "same bc_data seed -> same pushes")
    check(not np.array_equal(d["push_magnitude_n"], d3["push_magnitude_n"]), "other seed -> other pushes")
    _, d4 = collect(TMP / "d.npz", 1, residual=0.3)
    s4 = json.loads(str(d4["summary_json"]))
    check(s4["share_steps_executed_differs"] > s["share_steps_executed_differs"],
          f"tighter residual clip -> more executed≠reference ({s4['share_steps_executed_differs']:.3f})")
    _, d5 = collect(TMP / "e.npz", 1, push_target="robot")
    check(str(d5["random_push_target"][0]) == "robot" and not d5["push_flag"].sum() == 0, "push_target robot pushes the Robot node")


def t_env_vars():
    import os
    base = _strip_notes(json.loads((REPO / "configs/base.json").read_text()))
    bc._set_env(base["env"])
    check(os.environ["GO1_CONTACT_SENSORS"] == "1" and os.environ["GO1_DIRECTION_COMMAND_MODE"] == "1"
          and os.environ["GO1_HEADING_FLIP"] == "0", "rollout env flags written as 1/0 (what Go1Env parses)")


def t_disturbance():
    d0 = collect(TMP / "n0.npz", 1, expert="unitree_foot")[1]
    d1 = collect(TMP / "n1.npz", 1, expert="unitree_foot",
                 disturbance={"enabled": True, "turn_noise_std": 0.3, "action_noise_std": 0.05, "tau_s": 0.5})[1]
    diff0 = np.abs(d0["executed_actions"] - d0["actions"]).max(1).mean()
    diff1 = np.abs(d1["executed_actions"] - d1["actions"]).max(1).mean()
    s1 = json.loads(str(d1["summary_json"]))
    check(diff1 > diff0 + 0.01 and s1["disturbance"]["enabled"],
          f"disturbance changes the executed action only (mean max diff {diff0:.3f} -> {diff1:.3f})")
    check(np.allclose(d0["actions"][:50], d1["actions"][:50], atol=0.2), "labels stay the expert's clean action")


def t_split():
    ep = np.repeat(np.arange(8), 50)
    tr, he, held = P.split_by_trajectory(ep, 0.2, np.random.default_rng(0))
    check(len(held) == 2 and not set(ep[tr]) & set(ep[he]) and (tr | he).all(), f"split by trajectory, held out {held}")
    _, _, h2 = P.split_by_trajectory(np.zeros(10), 0.2, np.random.default_rng(0))
    check(h2 == [], "single trajectory: nothing held out")


def t_training():
    env = FakeGo1()
    base = _strip_notes(json.loads((REPO / "configs/base.json").read_text()))
    pk = ppo_kwargs({"ppo": base["ppo"]})["policy_kwargs"]
    out = []
    for name, seed in (("m1", 7), ("m2", 7), ("m3", 8)):
        p = TMP / name / "go1_bc_policy"
        P.train_bc_from_dataset(env, TMP / "a.npz", p, n_epochs=3, heldout_fraction=0.2, seed=seed, policy_kwargs=pk)
        out.append((PPO.load(str(p) + ".zip", device="cpu"),
                    json.loads((TMP / name / "go1_bc_policy.zip.meta.json").read_text())))
    meta = out[0][1]
    check(meta["heldout_samples"] > 0 and meta["train_samples"] + meta["heldout_samples"] == meta["samples"],
          f"meta: train {meta['train_samples']}, held-out {meta['heldout_samples']} ({meta['heldout_episodes']})")
    check(all(h["heldout_loss"] is not None for h in meta["loss_history"]) and len(meta["loss_history"]) == 3,
          "held-out loss logged every epoch")
    check(policy_hash(out[0][0]) == policy_hash(out[1][0]), "same bc_training seed -> identical BC weights")
    check(policy_hash(out[0][0]) != policy_hash(out[2][0]), "other seed -> other weights")
    m = PPO("MlpPolicy", env, device="cpu", seed=None, **ppo_kwargs({"ppo": base["ppo"]}))
    m.policy.load_state_dict(out[0][0].policy.state_dict())
    check(policy_hash(m) == policy_hash(out[0][0]), "BC weights load strictly into the trainer's PPO (base.json)")


def t_collect_and_train():
    cfg = bc.load_bc_config()
    cfg["collection"].update(SMALL)
    cfg["training"]["n_epochs"] = 2
    cfg["output_dir"] = str(TMP / "runs/bc/bc_s{seed}")
    rec = bc.collect_and_train(3, lambda: FakeGo1(), cfg)
    out = TMP / "runs/bc/bc_s3"
    check((out / "go1_bc_policy.zip").exists() and (out / "trajectory_data.npz").exists(), "collect_and_train writes dataset + checkpoint")
    check(all(k in rec for k in ("collection", "training", "seed_streams", "bc_config_hash", "git", "hardware")),
          "bc_record.json has collection, training, streams, config hash, git, hardware")
    check(rec["training"]["seed"] == rec["seed_streams"]["streams"]["bc_training"], "BC training seed = bc_training stream")


def main():
    try:
        for t in (t_config, t_env_vars, t_collection, t_disturbance, t_split, t_training, t_collect_and_train):
            t()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("RESULT:", "FAIL" if FAILS else "PASS", f"({len(FAILS)} failed)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

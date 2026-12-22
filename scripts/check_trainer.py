"""WP4 check: unified trainer, offline (stand-in env), ~1-2 min.

    .venv/bin/python scripts/check_trainer.py

Checks
  1. configs: every condition x init resolves; PPO/k_c/env/training identical across runs;
     factors match degradation.CONDITIONS; run-id parsing.
  2. base.json PPO values equal the installed SB3 defaults (attributes, network shapes,
     activation, initial weights under the same seed): PP-01..PP-13 recheck (OI-15).
  3. scratch run to a target that is not a multiple of n_steps stops at exactly the target;
     checkpoints/final/ written; last update at the last full rollout; k_c reach step recorded.
  4. target on a rollout boundary: the last rollout is still used for an update.
  5. BC init: the PPO policy equals the BC checkpoint's weights; BC time read from the sidecar.
  6. paired init: same seed -> same initial weights across conditions; different seed -> different.
  7. reopening a completed run trains nothing.
Outputs go to a temporary folder (runs, manifest, progress log), not the repo's.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
TMP = Path(tempfile.mkdtemp(prefix="check_trainer_"))
os.environ["GO1_PROGRESS_LOG_DIR"] = str(TMP / "progress")

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from utils.envs.degradation import CONDITIONS  # noqa: E402
from utils.experiment import config as C  # noqa: E402
from utils.experiment.run_record import config_hash  # noqa: E402
from utils.experiment.trainer import policy_hash, run_training  # noqa: E402

FAILS: list[str] = []
DATE = "20261218"


def check(ok: bool, msg: str) -> None:
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


class StandIn(gym.Wrapper):
    """Pendulum (continuous actions) with Go1Env's resume hooks and k_c info key."""

    def __init__(self, spec=None):
        super().__init__(gym.make("Pendulum-v1"))
        self.spec_ = spec
        self.degradation_rng = np.random.default_rng()
        self.episode_count = 0
        self.k0 = float(os.environ["GO1_PENALTY_CURRICULUM_START"])
        self.k1 = float(os.environ["GO1_PENALTY_CURRICULUM_END"])
        self.n = int(os.environ["GO1_PENALTY_CURRICULUM_EPISODES"])

    def set_degradation_rng(self, rng):
        self.degradation_rng = rng

    def get_resume_state(self):
        return {"episode_count": self.episode_count, "degradation_rng": self.degradation_rng.bit_generator.state}

    def set_resume_state(self, s):
        self.episode_count = s["episode_count"]
        self.degradation_rng.bit_generator.state = s["degradation_rng"]

    def reset(self, **kw):
        self.episode_count += 1
        return self.env.reset(**kw)

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        alpha = np.clip((self.episode_count - 1) / max(self.n - 1, 1), 0, 1)
        info["penalty_curriculum_factor"] = self.k0 + alpha * (self.k1 - self.k0)
        return obs, r, term, trunc, info


def test_config_dir(total: int, every: int = 4096, kc_episodes: int = 5) -> Path:
    d = TMP / f"configs_{total}"
    if not d.exists():
        shutil.copytree(REPO / "configs", d, ignore=shutil.ignore_patterns("training"))
        base = json.loads((d / "base.json").read_text())
        base["training"].update(total_timesteps=total, checkpoint_every=every, progress_log_every=2048)
        base["k_c"]["episodes"] = kc_episodes
        (d / "base.json").write_text(json.dumps(base))
    return d


def run(run_id: str, cfg_dir: Path):
    return run_training(run_id, StandIn, config_dir=cfg_dir, runs_dir=TMP / "runs",
                        manifest_path=TMP / "RUN_MANIFEST.csv")


def record(run_id: str) -> dict:
    return json.loads((TMP / "runs" / run_id / "run_record.json").read_text())


# ---- 1. configs --------------------------------------------------------------------------
def t_configs():
    cfgs = [C.resolve_config(f"{c}_{i}_s1_{DATE}", environ={}) for c in CONDITIONS for i in C.INITS]
    check(len(cfgs) == 24, f"24 run configs resolve ({len(cfgs)})")
    shared = {json.dumps({k: c[k] for k in ("env", "k_c", "ppo", "training")}, sort_keys=True) for c in cfgs}
    check(len(shared) == 1, "env, k_c, PPO and training sections identical across conditions and inits")
    ok = all({f for f, on in c["degradation"]["enabled"].items() if on} == CONDITIONS[c["condition"]] for c in cfgs)
    check(ok, "degradation factors match degradation.CONDITIONS")
    check(len({config_hash(c) for c in cfgs}) == 24, "config hash differs for every run")
    env = C.env_vars(cfgs[0])
    check(env["GO1_SPEED_TARGET_START"] == env["GO1_SPEED_TARGET_END"] == env["GO1_CMD_VX"] == "0.8",
          "speed target fixed at command vx 0.8 (OI-12)")
    check(env["GO1_PENALTY_CURRICULUM_START"] == "0.25" and env["GO1_PENALTY_CURRICULUM_EPISODES"] == "500",
          "k_c 0.25 -> 1.0 over 500 episodes passed to env")
    check(not any(k.startswith("GO1_DEGRADATION") for k in env), "no legacy degradation env vars")
    check(C.parse_run_id(f"no_T_bc_s3_{DATE}")["condition"] == "no_T", "run id with underscores parses")
    try:
        C.parse_run_id("clean_s1")
        check(False, "bad run id rejected")
    except ValueError:
        check(True, "bad run id rejected")
    bc = C.resolve_config(f"clean_bc_s2_{DATE}", environ={})
    check(bc["init_model"]["checkpoint"] == "runs/bc/bc_s2/go1_bc_policy.zip", "BC checkpoint path per seed")


# ---- 2. PPO values vs SB3 defaults -------------------------------------------------------
def t_ppo_defaults():
    os.environ.update(C.env_vars(C.resolve_config(f"clean_scratch_s1_{DATE}", environ={})))
    kw = C.ppo_kwargs(C.resolve_config(f"clean_scratch_s1_{DATE}", environ={}))
    env = StandIn()
    torch.manual_seed(0)
    d = PPO("MlpPolicy", env, device="cpu")
    torch.manual_seed(0)
    e = PPO("MlpPolicy", env, device="cpu", **kw)
    attrs = ["learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "normalize_advantage",
             "ent_coef", "vf_coef", "max_grad_norm", "use_sde", "sde_sample_freq", "target_kl", "clip_range_vf"]
    diff = [a for a in attrs if getattr(d, a) != getattr(e, a)]
    diff += ["clip_range"] if d.clip_range(1.0) != e.clip_range(1.0) else []
    check(not diff, f"PPO hyperparameters equal SB3 defaults (diff: {diff})")
    sd, se = d.policy.state_dict(), e.policy.state_dict()
    check({k: v.shape for k, v in sd.items()} == {k: v.shape for k, v in se.items()}, "network shapes equal")
    check(type(d.policy.activation_fn) is type(e.policy.activation_fn) or d.policy.activation_fn is e.policy.activation_fn,
          "activation equal (Tanh)")
    check(policy_hash(d) == policy_hash(e), "initial weights equal under the same seed (ortho init, log_std 0)")
    print(f"     net_arch={e.policy.net_arch} activation={e.policy.activation_fn.__name__} "
          f"log_std={float(e.policy.log_std.detach().mean()):.1f}")


# ---- 3-7. training runs ------------------------------------------------------------------
def t_scratch_exact():
    rid = f"clean_scratch_s1_{DATE}"
    res = run(rid, test_config_dir(10_000))
    r = record(rid)
    check(res["steps"] == 10_000, f"stops at exactly 10 000 steps ({res['steps']})")
    check((res["run_dir"] / "checkpoints" / "final" / "model.zip").exists(), "checkpoints/final/model.zip written")
    check(r["final"]["last_update_step"] == 8192, f"last update at 8192 ({r['final']['last_update_step']})")
    check(res["model"]._n_updates == 4 * 10, f"4 updates x 10 epochs ({res['model']._n_updates})")
    final = PPO.load(str(res["run_dir"] / "checkpoints" / "final" / "model.zip"), device="cpu")
    check(int(final.num_timesteps) == 10_000 and policy_hash(final) == r["final"]["policy_hash"],
          "final model has 10 000 steps and the recorded weights")
    kc = r.get("kc_reached_end") or {}
    check(kc.get("episode") == 5 and kc.get("step", 0) > 0, f"k_c reach recorded: {kc}")
    check(r["status"] == "completed", "status completed")


def t_boundary():
    rid = f"combined_scratch_s1_{DATE}"
    res = run(rid, test_config_dir(8192))
    check(res["steps"] == 8192 and res["model"]._n_updates == 40,
          f"boundary target 8192: last rollout updated ({res['model']._n_updates} = 40)")


def t_bc():
    cfg_dir = test_config_dir(4096)
    os.environ.update(C.env_vars(C.resolve_config(f"clean_bc_s1_{DATE}", cfg_dir, environ={})))
    kw = C.ppo_kwargs(C.resolve_config(f"clean_bc_s1_{DATE}", cfg_dir, environ={}))
    bc = PPO("MlpPolicy", StandIn(), device="cpu", **kw)
    with torch.no_grad():
        for p in bc.policy.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    bc_path = TMP / "bc" / "go1_bc_policy.zip"
    bc.save(str(bc_path))
    bc_path.with_name(bc_path.name + ".meta.json").write_text(json.dumps({"elapsed_s": 12.3}))
    os.environ["GO1_BC_CHECKPOINT"] = str(bc_path)
    try:
        rid = f"clean_bc_s1_{DATE}"
        run(rid, cfg_dir)
        st = record(rid)["bc_stage"]
        check(st["policy_hash_after_init"] == st["bc_policy_hash"] == policy_hash(bc),
              "PPO policy after BC init equals the BC weights")
        check(st["policy_hash_after_init"] != record(rid)["policy_hash_fresh"], "BC weights replaced the fresh init")
        check(st["bc_training_wall_s"] == 12.3 and st["load_wall_s"] >= 0, "BC stage time recorded separately")
        cfg = json.loads((TMP / "runs" / rid / "config.json").read_text())["config"]
        check(cfg["init_model"]["checkpoint_overridden"] is True, "BC path override recorded in config")
        row = [l for l in (TMP / "RUN_MANIFEST.csv").read_text().splitlines() if l.startswith(rid)]
        check(bool(row) and ",12.3," in row[0], "manifest has bc_stage_s")
    finally:
        os.environ.pop("GO1_BC_CHECKPOINT", None)


def t_paired_and_reopen():
    a = record(f"clean_scratch_s1_{DATE}")["policy_hash_fresh"]
    b = record(f"combined_scratch_s1_{DATE}")["policy_hash_fresh"]
    check(a == b, "same seed -> same initial weights across conditions")
    rid = f"clean_scratch_s2_{DATE}"
    run(rid, test_config_dir(4096))
    check(record(rid)["policy_hash_fresh"] != a, "different seed -> different initial weights")
    rid = f"clean_scratch_s1_{DATE}"
    before = len(record(rid)["segments"])
    res = run(rid, test_config_dir(10_000))
    r = record(rid)
    check(res["steps"] == 10_000 and r["segments"][-1]["steps_trained"] == 0 and len(r["segments"]) == before + 1,
          "reopening a completed run trains nothing")


def main():
    for t in (t_configs, t_ppo_defaults, t_scratch_exact, t_boundary, t_bc, t_paired_and_reopen):
        print(f"--- {t.__name__}", flush=True)
        t()
    print(f"outputs: {TMP}")
    print("RESULT:", "PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

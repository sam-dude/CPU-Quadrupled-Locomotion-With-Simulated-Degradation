"""Unified trainer (WP4): one entry point for every condition, BC-initialised or from scratch.

    run_training(run_id, make_env)

- Resolves the config from the run id (utils/experiment/config.py) and sets the GO1_* env vars.
- PPO is built with every hyperparameter passed explicitly from configs/base.json, identical
  for both inits. BC init copies the BC checkpoint's policy weights into that model, so the
  optimiser and hyperparameters never come from the BC file.
- Training stops at exactly total_timesteps environment steps: with n_steps 2048 the last
  rollout is cut short (2 500 000 = 1220 full rollouts + 1440 steps). Those 1440 steps are
  collected but not used for an update; the weights saved at 2 500 000 are those of the last
  update (2 498 560). runs/<id>/checkpoints/final/ holds that model and is the one evaluated.
- k_c: the scaled terms are in config.json; the step and episode at which k_c first reaches
  its end value are written to run_record.json (key kc_reached_end) and the progress log.
- BC-initialised runs record the BC stage separately (run_record.json key bc_stage): the BC
  checkpoint, its hash, its training wall time (from the sidecar written by BC training) and
  the time to load it.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from utils.envs.degradation import DegradationSpec
from utils.experiment.config import CONFIG_DIR, REPO_ROOT, env_vars, ppo_kwargs, resolve_config
from utils.experiment.resume import save_checkpoint, train_resumable
from utils.experiment.run_record import RunRecord
from utils.experiment.seeding import SeedStreams
from utils.logging.progress_log import write_progress_event
from utils.pipelines.bc_pipeline import build_ppo_callbacks, make_monitored_env


def policy_hash(model) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.policy.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().numpy().astype(np.float64).tobytes())
    return h.hexdigest()[:16]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class StopAtStepsCallback(BaseCallback):
    """End learn() at exactly `target` env steps, even mid-rollout. If `target` falls on a
    rollout boundary the rollout is completed and its update runs as usual."""

    def __init__(self, target: int, n_steps: int):
        super().__init__()
        self.target = int(target)
        self.n_steps = int(n_steps)

    def _on_step(self) -> bool:
        return self.num_timesteps < self.target or self.num_timesteps % self.n_steps == 0


class KcCallback(BaseCallback):
    """Record the first step at which k_c (penalty_curriculum_factor) reaches its end value."""

    def __init__(self, run_record: RunRecord, end_value: float):
        super().__init__()
        self.rec = run_record
        self.end_value = float(end_value)
        self.done = "kc_reached_end" in run_record.record

    def _on_step(self) -> bool:
        if self.done:
            return True
        for i, info in enumerate(self.locals.get("infos", [])):
            k = info.get("penalty_curriculum_factor")
            if k is not None and float(k) >= self.end_value - 1e-9:
                try:
                    episode = int(self.training_env.get_attr("episode_count", indices=[i])[0])
                except Exception:
                    episode = None
                entry = {"step": int(self.num_timesteps), "episode": episode, "value": float(k)}
                self.rec.set_field("kc_reached_end", entry)
                write_progress_event(self.rec.run_id, "kc_reached_end", run_dir=self.rec.run_dir, **entry)
                self.done = True
                break
        return True


def _bc_stage(ckpt: Path, load_s: float, model) -> dict:
    meta_path = ckpt.with_name(ckpt.name + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return {
        "checkpoint": str(ckpt),
        "checkpoint_sha256": file_sha256(ckpt),
        "bc_training_wall_s": meta.get("elapsed_s"),
        "bc_meta": meta or None,
        "bc_meta_missing": not meta_path.exists(),
        "load_wall_s": round(load_s, 3),
        "policy_hash_after_init": policy_hash(model),
    }


def run_training(
    run_id: str,
    make_env: Callable[[DegradationSpec], object],
    *,
    config_dir: Path = CONFIG_DIR,
    runs_dir: Path | None = None,
    manifest_path: Path | None = None,
    verbose: int = 0,
) -> dict:
    """make_env(spec) builds the base env (Go1Env in Webots) after the GO1_* vars are set."""
    config = resolve_config(run_id, config_dir)
    os.environ.update(env_vars(config))
    rec = RunRecord(run_id, config, runs_dir=runs_dir, manifest_path=manifest_path)
    streams = SeedStreams(config["seed"])
    train = config["training"]
    target = int(train["total_timesteps"])
    device = train.get("device", "cpu")
    rec.set_field("seed_streams", streams.as_dict())

    spec = DegradationSpec.from_dict(config["degradation"])
    base = make_env(spec)
    base.set_degradation_rng(streams.generator("env_randomisation"))
    env = make_monitored_env(base, rec.run_dir, resume=rec.resumed)

    kw = ppo_kwargs(config)

    def build_model(e):
        model = PPO("MlpPolicy", e, device=device, verbose=verbose, seed=None,
                    tensorboard_log=str(rec.run_dir / "tensorboard"), **kw)
        rec.set_field("policy_hash_fresh", policy_hash(model))
        if config["init"] == "bc":
            ckpt = Path(config["init_model"]["checkpoint"])
            ckpt = ckpt if ckpt.is_absolute() else REPO_ROOT / ckpt
            if not ckpt.exists():
                raise FileNotFoundError(f"BC checkpoint {ckpt} not found (run WP5 BC for seed {config['seed']})")
            t0 = time.perf_counter()
            bc = PPO.load(str(ckpt), device=device)
            if bc.observation_space.shape != e.observation_space.shape or bc.action_space.shape != e.action_space.shape:
                raise ValueError(f"BC checkpoint spaces {bc.observation_space}/{bc.action_space} "
                                 f"differ from env {e.observation_space}/{e.action_space}")
            model.policy.load_state_dict(bc.policy.state_dict())  # strict: architecture must match
            stage = _bc_stage(ckpt, time.perf_counter() - t0, model)
            stage["bc_policy_hash"] = policy_hash(bc)
            rec.set_field("bc_stage", stage)
            write_progress_event(run_id, "bc_init", run_dir=rec.run_dir, **{
                k: stage[k] for k in ("checkpoint", "checkpoint_sha256", "bc_training_wall_s", "load_wall_s")})
            del bc
        return model

    cbs = list(build_ppo_callbacks(rec.run_dir, condition=config["condition"],
                                   progress_log_every=int(train.get("progress_log_every", 10_000)),
                                   sb3_checkpoints=False, run_name=run_id).callbacks)
    cbs += [KcCallback(rec, config["k_c"]["end"]), StopAtStepsCallback(target, config["ppo"]["n_steps"])]

    model = train_resumable(
        run_record=rec, env=env, build_model=build_model, total_timesteps=target,
        checkpoint_every=int(train["checkpoint_every"]), streams=streams, callbacks=cbs,
        tb_log_name=run_id, device=device,
    )
    steps = int(model.num_timesteps)
    result = {"run_id": run_id, "run_dir": rec.run_dir, "steps": steps, "target": target,
              "env": base, "model": model, "record": rec}
    if steps != target:
        raise RuntimeError(f"{run_id}: stopped at {steps} steps, expected exactly {target}")
    final = rec.run_dir / "checkpoints" / "final"
    if not (final / "model.zip").exists():
        save_checkpoint(model, rec.run_dir, tag="final")
    rec.set_field("final", {"dir": "checkpoints/final", "steps": steps, "policy_hash": policy_hash(model),
                            "last_update_step": steps - steps % int(config["ppo"]["n_steps"])})
    write_progress_event(run_id, "final", run_dir=rec.run_dir, steps=steps, checkpoint=str(final))
    return result

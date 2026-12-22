"""Resumable training (WP3).

A checkpoint is runs/<run_id>/checkpoints/step_<steps>/ with
    model.zip            policy, optimiser, num_timesteps
    vecnormalize.pkl     only if the env is wrapped in VecNormalize (not used now, PP-14)
    rng_state.pkl        python/numpy/torch global RNG + each env's get_resume_state()
                         (degradation RNG, episode_count that drives the curricula)
    meta.json            steps, time
and checkpoints/latest.json points at the newest complete one (written last, atomically).

Checkpoints are taken at rollout start, i.e. right after a PPO update: the saved weights,
step count and RNG states belong together and no half-filled rollout is lost. With
n_steps=2048 the interval is rounded up to the next rollout boundary.

On resume the episode that was running is not continued: the env is reset, so a resumed run
is statistically equivalent to, but not bit-identical with, an uninterrupted one.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import VecNormalize

from utils.experiment.seeding import (
    SeedStreams,
    capture_global_rng_state,
    restore_global_rng_state,
    seed_globals,
)


def _ckpt_root(run_dir: Path) -> Path:
    return Path(run_dir) / "checkpoints"


def latest_checkpoint(run_dir: Path) -> Path | None:
    pointer = _ckpt_root(run_dir) / "latest.json"
    if not pointer.exists():
        return None
    path = _ckpt_root(run_dir) / json.loads(pointer.read_text())["dir"]
    return path if (path / "model.zip").exists() and (path / "rng_state.pkl").exists() else None


def _env_states(vec_env) -> list:
    try:
        return vec_env.env_method("get_resume_state")
    except AttributeError:
        return []


def save_checkpoint(model, run_dir: Path, tag: str | None = None) -> Path:
    steps = int(model.num_timesteps)
    root = _ckpt_root(run_dir)
    name = tag or f"step_{steps:09d}"
    out = root / name
    tmp = root / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    model.save(str(tmp / "model.zip"))
    vn = model.get_vec_normalize_env()
    if vn is not None:
        vn.save(str(tmp / "vecnormalize.pkl"))
    with (tmp / "rng_state.pkl").open("wb") as f:
        pickle.dump({"globals": capture_global_rng_state(), "envs": _env_states(model.get_env())}, f)
    (tmp / "meta.json").write_text(json.dumps({
        "steps": steps, "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    pointer_tmp = root / "latest.json.tmp"
    pointer_tmp.write_text(json.dumps({"dir": name, "steps": steps}))
    os.replace(pointer_tmp, root / "latest.json")
    return out


def load_checkpoint(ckpt: Path, env, algo=PPO, device: str = "cpu", **load_kwargs):
    """Load model + RNG + env state. `env` is the (vec) env to train on; if the checkpoint has
    vecnormalize.pkl, `env` must be the un-normalised VecEnv and is wrapped here."""
    ckpt = Path(ckpt)
    vn_path = ckpt / "vecnormalize.pkl"
    if vn_path.exists():
        env = VecNormalize.load(str(vn_path), env)
    model = algo.load(str(ckpt / "model.zip"), env=env, device=device, **load_kwargs)
    with (ckpt / "rng_state.pkl").open("rb") as f:
        state = pickle.load(f)
    venv = model.get_env()
    for i, s in enumerate(state.get("envs", [])):
        venv.env_method("set_resume_state", s, indices=[i])
    restore_global_rng_state(state["globals"])  # last: loading may consume torch RNG
    return model


class ResumableCheckpointCallback(BaseCallback):
    def __init__(self, run_dir: Path, every_steps: int, run_record=None, keep_last: int | None = None,
                 verbose: int = 0):
        super().__init__(verbose)
        self.run_dir = Path(run_dir)
        self.every_steps = max(1, int(every_steps))
        self.run_record = run_record
        self.keep_last = keep_last
        self.last_saved = 0

    def _on_training_start(self) -> None:
        self.last_saved = int(self.num_timesteps)

    def _on_rollout_start(self) -> None:
        steps = int(self.num_timesteps)
        if self.run_record is not None:
            self.run_record.update_steps(steps)
        if steps - self.last_saved >= self.every_steps:
            self._save()

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        if self.run_record is not None:
            self.run_record.update_steps(int(self.num_timesteps))
        if int(self.num_timesteps) > self.last_saved:
            self._save()

    def _save(self) -> None:
        path = save_checkpoint(self.model, self.run_dir)
        self.last_saved = int(self.num_timesteps)
        if self.verbose:
            print(f"[resume] checkpoint {path}", flush=True)
        if self.keep_last:
            olds = sorted(p for p in _ckpt_root(self.run_dir).glob("step_*") if p.is_dir())
            for p in olds[: -self.keep_last]:
                shutil.rmtree(p, ignore_errors=True)


def train_resumable(
    *,
    run_record,
    env,
    build_model: Callable[[object], object],
    total_timesteps: int,
    checkpoint_every: int,
    streams: SeedStreams,
    callbacks: list[BaseCallback] | None = None,
    tb_log_name: str | None = None,
    device: str = "cpu",
):
    """Start or resume a run in run_record.run_dir. build_model(env) creates a fresh model
    (scratch PPO or BC-initialised) and must not pass seed= to SB3."""
    run_dir = run_record.run_dir
    ckpt = latest_checkpoint(run_dir)
    if ckpt is not None:
        model = load_checkpoint(ckpt, env, device=device)
        resumed_from = ckpt.name
    else:
        seed_globals(streams.int_seed("network_init"))
        model = build_model(env)
        seed_globals(streams.int_seed("ppo_sampling"))
        resumed_from = None

    start = int(model.num_timesteps)
    remaining = int(total_timesteps) - start
    run_record.begin_segment(start_steps=start, target_steps=total_timesteps, resumed_from=resumed_from)
    if remaining <= 0:
        run_record.end_segment(start, status="completed", reason="already at target")
        return model

    ckpt_cb = ResumableCheckpointCallback(run_dir, checkpoint_every, run_record=run_record)
    model.learn(
        total_timesteps=remaining,
        callback=CallbackList([*(callbacks or []), ckpt_cb]),
        reset_num_timesteps=resumed_from is None,
        tb_log_name=tb_log_name or run_record.run_id,
    )
    steps = int(model.num_timesteps)
    done = steps >= total_timesteps
    run_record.end_segment(steps, status="completed" if done else "interrupted",
                           reason="" if done else "learn() returned early")
    return model

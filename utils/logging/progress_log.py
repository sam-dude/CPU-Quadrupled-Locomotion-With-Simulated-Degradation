"""Training progress log, kept separately from the metric CSVs.

Every training run appends events to two places:
    <run_dir>/progress.jsonl                     this run only
    training_logs/training_progress.jsonl        all runs, one line per event (machine-readable)
    training_logs/training_progress.txt          all runs, same events as readable lines

Events: start, progress (every `log_every_steps`), end, interrupted.
Override the central folder with GO1_PROGRESS_LOG_DIR.
"""
from __future__ import annotations

import atexit
import json
import os
import platform
import signal
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CENTRAL_DIR = REPO_ROOT / "training_logs"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt_duration(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def _finite(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def central_log_dir() -> Path:
    env_dir = os.getenv("GO1_PROGRESS_LOG_DIR", "").strip()
    return Path(env_dir) if env_dir else DEFAULT_CENTRAL_DIR


def write_progress_event(
    run_name: str,
    event: str,
    run_dir: Path | None = None,
    central_dir: Path | None = None,
    **fields,
) -> None:
    """Append one event to the central progress log (and the run's own progress.jsonl if run_dir given)."""
    record = {"time_utc": _now(), "run": run_name, "event": event, **fields}
    line = json.dumps(record, default=str)
    central = Path(central_dir) if central_dir else central_log_dir()
    central.mkdir(parents=True, exist_ok=True)
    if run_dir is not None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        with (Path(run_dir) / "progress.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    with (central / "training_progress.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    with (central / "training_progress.txt").open("a", encoding="utf-8") as f:
        f.write(_readable(record) + "\n")


def _readable(r: dict) -> str:
    head = f"{r['time_utc']}  {r['run']:<40} {r['event'].upper():<11}"
    ev = r["event"]
    if ev == "start":
        return (f"{head} target={r.get('total_timesteps')} steps, resumed_at={r.get('start_steps')}, "
                f"condition={r.get('condition')}, host={r.get('host')}, pid={r.get('pid')}")
    if ev == "progress":
        rew = r.get("ep_rew_mean")
        ln = r.get("ep_len_mean")
        return (f"{head} {r['steps']}/{r.get('total_timesteps')} ({r.get('percent', 0):.1f}%), "
                f"{r.get('steps_per_s', 0):.1f} steps/s, elapsed {_fmt_duration(r.get('elapsed_s', 0))}, "
                f"ETA {_fmt_duration(float('nan') if r.get('eta_s') is None else r['eta_s'])}, episodes={r.get('episodes')}, "
                f"ep_rew_mean={'?' if rew is None else f'{rew:.2f}'}, "
                f"ep_len_mean={'?' if ln is None else f'{ln:.0f}'}")
    if ev == "bc_epoch":
        return f"{head} epoch {r.get('epoch')}/{r.get('n_epochs')}, loss={r.get('loss', float('nan')):.6f}"
    if ev in ("end", "interrupted"):
        return (f"{head} steps={r.get('steps')}, elapsed {_fmt_duration(r.get('elapsed_s', 0))}, "
                f"mean {r.get('steps_per_s', 0):.1f} steps/s, reason={r.get('reason', 'completed')}")
    if ev == "eval_start":
        return (f"{head} world={r.get('world')}, {r.get('n_conditions')} conditions x {r.get('episodes')} episodes, "
                f"actions={r.get('actions')}, host={r.get('host')}, pid={r.get('pid')}, out={r.get('out_dir')}")
    if ev == "eval_cond":
        return (f"{head} {r.get('condition')}: survival {r.get('mean_survival', 0):.2f}, "
                f"completed {r.get('mean_completed', 0):.2f}, fwd {r.get('mean_forward_m', 0):.2f} m, "
                f"{r.get('wall_s', 0):.0f} s ({r.get('index')}/{r.get('n_conditions')})")
    if ev in ("eval_end", "eval_failed"):
        return (f"{head} world={r.get('world')}, conditions {r.get('conditions_done')}/{r.get('n_conditions')}, "
                f"elapsed {_fmt_duration(r.get('elapsed_s', 0))}" + (f", error={r.get('error')}" if r.get("error") else ""))
    return f"{head} {json.dumps({k: v for k, v in r.items() if k not in ('time_utc', 'run', 'event')})}"


class ProgressLogCallback(BaseCallback):
    def __init__(
        self,
        run_dir: Path,
        run_name: str | None = None,
        log_every_steps: int = 10_000,
        extra: dict | None = None,
        central_dir: Path | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.run_dir = Path(run_dir)
        self.run_name = run_name or self.run_dir.name
        self.log_every_steps = max(1, int(log_every_steps))
        self.extra = dict(extra or {})
        self.central_dir = Path(central_dir) if central_dir else central_log_dir()
        self.total_timesteps: int | None = None
        self.start_time = 0.0
        self.start_steps = 0
        self.last_logged_steps = 0
        self._finished = False
        self._started = False
        self.episodes_done = 0

    def _write(self, event: str, **fields) -> None:
        write_progress_event(self.run_name, event, run_dir=self.run_dir, central_dir=self.central_dir, **fields)

    # ---- helpers -------------------------------------------------------------
    def _rates(self) -> dict:
        elapsed = time.perf_counter() - self.start_time
        done = int(self.num_timesteps) - self.start_steps
        sps = done / max(elapsed, 1e-9)
        out = {"steps": int(self.num_timesteps), "elapsed_s": round(elapsed, 1), "steps_per_s": round(sps, 2)}
        if self.total_timesteps:
            remaining = max(0, self.total_timesteps - int(self.num_timesteps))
            out["total_timesteps"] = self.total_timesteps
            out["percent"] = round(100.0 * int(self.num_timesteps) / self.total_timesteps, 2)
            out["eta_s"] = round(remaining / sps, 0) if sps > 0 else None
        return out

    def _episode_stats(self) -> dict:
        buf = getattr(self.model, "ep_info_buffer", None) or []
        rewards = [e["r"] for e in buf if "r" in e]
        lengths = [e["l"] for e in buf if "l" in e]
        values = self.model.logger.name_to_value if self.model is not None else {}
        return {
            "episodes": int(self.episodes_done),
            "ep_rew_mean": _finite(np.mean(rewards)) if rewards else None,
            "ep_len_mean": _finite(np.mean(lengths)) if lengths else None,
            "policy_gradient_loss": _finite(values.get("train/policy_gradient_loss")),
            "value_loss": _finite(values.get("train/value_loss")),
            "entropy_loss": _finite(values.get("train/entropy_loss")),
            "approx_kl": _finite(values.get("train/approx_kl")),
        }

    def _on_exit(self, reason: str) -> None:
        if self._started and not self._finished:
            self._finished = True
            try:
                self._write("interrupted", reason=reason, **self._rates())
            except Exception:
                pass

    # ---- SB3 hooks -----------------------------------------------------------
    def _on_training_start(self) -> None:
        total = self.locals.get("total_timesteps") if isinstance(self.locals, dict) else None
        self.total_timesteps = int(total) if total else None
        self.start_time = time.perf_counter()
        self.start_steps = int(self.num_timesteps)
        self.last_logged_steps = self.start_steps
        self._started = True

        condition = self.extra.pop("condition", None)
        if condition is None:
            try:
                from utils.envs.degradation import DegradationSpec
                condition = DegradationSpec.from_env().condition
            except Exception:
                condition = "unknown"
        self._write(
            "start",
            total_timesteps=self.total_timesteps,
            start_steps=self.start_steps,
            condition=condition,
            host=socket.gethostname(),
            pid=os.getpid(),
            python=platform.python_version(),
            run_path=str(self.run_dir),
            **self.extra,
        )

        atexit.register(self._on_exit, "process exit before training end")
        try:
            previous = signal.getsignal(signal.SIGTERM)

            def _handler(signum, frame):
                self._on_exit("SIGTERM")
                if callable(previous):
                    previous(signum, frame)
                else:
                    raise SystemExit(128 + signum)

            signal.signal(signal.SIGTERM, _handler)
        except (ValueError, OSError):
            pass  # not in the main thread

    def _on_step(self) -> bool:
        dones = self.locals.get("dones") if isinstance(self.locals, dict) else None
        if dones is not None:
            self.episodes_done += int(np.sum(dones))
        if int(self.num_timesteps) - self.last_logged_steps >= self.log_every_steps:
            self.last_logged_steps = int(self.num_timesteps)
            self._write("progress", **self._rates(), **self._episode_stats())
        return True

    def _on_training_end(self) -> None:
        if self._finished:
            return
        self._finished = True
        reached = self.total_timesteps is None or int(self.num_timesteps) >= self.total_timesteps
        self._write(
            "end" if reached else "interrupted",
            reason="completed" if reached else "learn() returned early",
            **self._rates(),
            **self._episode_stats(),
        )

"""Smoke test 2 (WP3): kill a 20k-step run with SIGKILL, resume it, check the record.

    python scripts/smoke_resume.py            stand-in env (CartPole with Go1Env's resume hooks), ~1 min
    python scripts/smoke_resume.py --webots   real Go1Env in Webots (worlds/smoke_resume.wbt)

Pass criteria
    - the resumed segment starts at the last checkpoint's step count (> 0), not 0
    - the run ends at >= target steps, with status completed
    - segment 0 is closed as interrupted (detected at restart); progress log has interrupted + resumed
    - RUN_MANIFEST row: completed, 2 segments, 1 interruption
    - env episode_count (curricula) and degradation RNG carried across the resume
Outputs go to a temporary runs dir and manifest, not the repo's.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

TARGET = 20_000
KILL_AFTER = 8_192  # SIGKILL once a checkpoint at or past this step exists
CKPT_EVERY = 4_096


# ---- stand-in env worker -----------------------------------------------------------------
def worker(run_id: str) -> None:
    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO

    from utils.experiment.resume import train_resumable
    from utils.experiment.run_record import RunRecord
    from utils.experiment.seeding import SeedStreams
    from utils.pipelines.bc_pipeline import build_ppo_callbacks, make_monitored_env

    class StandIn(gym.Wrapper):
        """CartPole plus the same resume hooks and RNG use as Go1Env."""

        def __init__(self):
            super().__init__(gym.make("CartPole-v1"))
            self.degradation_rng = np.random.default_rng()
            self.episode_count = 0
            self.first_reset_logged = False

        def set_degradation_rng(self, rng):
            self.degradation_rng = rng

        def get_resume_state(self):
            return {"episode_count": self.episode_count, "degradation_rng": self.degradation_rng.bit_generator.state}

        def set_resume_state(self, s):
            self.episode_count = s["episode_count"]
            self.degradation_rng.bit_generator.state = s["degradation_rng"]

        def reset(self, **kw):
            self.episode_count += 1
            draw = float(self.degradation_rng.uniform())
            if not self.first_reset_logged:
                self.first_reset_logged = True
                print(json.dumps({"first_reset": {"episode_count": self.episode_count, "draw": draw}}), flush=True)
            return self.env.reset(**kw)

    config = {"condition": "smoke", "init": "scratch", "seed": 1, "total_timesteps": TARGET}
    rec = RunRecord(run_id, config)
    streams = SeedStreams(1)
    base = StandIn()
    base.set_degradation_rng(streams.generator("env_randomisation"))
    env = make_monitored_env(base, rec.run_dir, resume=rec.resumed)
    cbs = list(build_ppo_callbacks(rec.run_dir, condition="smoke", progress_log_every=2_048,
                                   sb3_checkpoints=False, run_name=run_id).callbacks)
    train_resumable(
        run_record=rec, env=env, streams=streams, total_timesteps=TARGET, checkpoint_every=CKPT_EVERY,
        callbacks=cbs, build_model=lambda e: PPO("MlpPolicy", e, device="cpu", verbose=0,
                                               tensorboard_log=str(rec.run_dir / "tensorboard")),
    )


# ---- driver ------------------------------------------------------------------------------
def _latest_steps(run_dir: Path) -> int:
    p = run_dir / "checkpoints" / "latest.json"
    try:
        return int(json.loads(p.read_text())["steps"])
    except Exception:
        return 0


def _wait_and_kill(proc, run_dir: Path, pid_of_trainer, timeout_s: float) -> int:
    t0 = time.time()
    while _latest_steps(run_dir) < KILL_AFTER:
        if proc.poll() is not None:
            raise SystemExit(f"FAIL: trainer exited early (code {proc.returncode})")
        if time.time() - t0 > timeout_s:
            proc.kill()
            raise SystemExit("FAIL: no checkpoint before timeout")
        time.sleep(0.5)
    os.kill(pid_of_trainer(), signal.SIGKILL)
    return _latest_steps(run_dir)


def _first_reset(stdout: str) -> dict | None:
    for line in stdout.splitlines():
        if line.startswith('{"first_reset"'):
            return json.loads(line)["first_reset"]
    return None


def check(run_dir: Path, manifest: Path, killed_at_ckpt: int, run_id: str) -> list[str]:
    import csv
    import pickle

    errors = []
    rec = json.loads((run_dir / "run_record.json").read_text())
    segs = rec["segments"]
    if len(segs) != 2:
        errors.append(f"expected 2 segments, got {len(segs)}")
    else:
        if segs[0]["status"] != "interrupted":
            errors.append(f"segment 0 status {segs[0]['status']}")
        if segs[1]["start_steps"] != killed_at_ckpt or killed_at_ckpt <= 0:
            errors.append(f"resumed at {segs[1]['start_steps']}, last checkpoint was {killed_at_ckpt}")
        if not segs[1].get("resumed_from"):
            errors.append("segment 1 has no resumed_from")
    if rec["status"] != "completed" or rec["steps"] < TARGET:
        errors.append(f"run status {rec['status']} at {rec['steps']} steps")
    events = [json.loads(l)["event"] for l in (run_dir / "progress.jsonl").read_text().splitlines()]
    for ev in ("interrupted", "resumed", "end"):
        if ev not in events:
            errors.append(f"progress.jsonl lacks {ev!r}")
    with manifest.open() as f:
        rows = [r for r in csv.DictReader(f) if r["run_id"] == run_id]
    if not rows or rows[0]["status"] != "completed" or rows[0]["interruptions"] != "1":
        errors.append(f"manifest row wrong: {rows}")
    for name in ("config.json", "hardware.json"):
        if not (run_dir / name).exists():
            errors.append(f"missing {name}")
    final = sorted((run_dir / "checkpoints").glob("step_*"))[-1]
    with (final / "rng_state.pkl").open("rb") as f:
        st = pickle.load(f)
    if not st["envs"] or st["envs"][0]["episode_count"] <= 0:
        errors.append("env state missing from checkpoint")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--webots", action="store_true")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    a = ap.parse_args()
    if a.worker:
        worker(a.worker)
        return

    tmp = Path(tempfile.mkdtemp(prefix="smoke_resume_"))
    run_id = "smoke_scratch_s1_test"
    env = {**os.environ, "GO1_RUNS_DIR": str(tmp / "runs"), "GO1_MANIFEST_PATH": str(tmp / "RUN_MANIFEST.csv"),
           "GO1_PROGRESS_LOG_DIR": str(tmp / "training_logs"), "GO1_RUN_ID": run_id,
           "GO1_SMOKE_STEPS": str(TARGET), "GO1_SMOKE_CKPT_EVERY": str(CKPT_EVERY)}
    run_dir = tmp / "runs" / run_id

    if a.webots:
        home = os.getenv("WEBOTS_HOME", "/Applications/Webots.app")
        exe = str(Path(home) / "Contents/MacOS/webots") if sys.platform == "darwin" else "webots"
        cmd = [exe, "--batch", "--mode=fast", "--minimize", "--no-rendering", "--stdout", "--stderr",
               str(REPO / "worlds" / "smoke_resume.wbt")]
        env["WEBOTS_HOME"] = home
        timeout_s = 3600
    else:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", run_id]
        timeout_s = 600

    def trainer_pid() -> int:
        return json.loads((run_dir / "run_record.json").read_text())["segments"][-1]["pid"]

    out1 = tmp / "seg0.log"
    with out1.open("w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
        killed_at = _wait_and_kill(p, run_dir, trainer_pid, timeout_s)
        if a.webots:
            p.terminate()
        p.wait(timeout=60)
    print(f"killed trainer (SIGKILL); last checkpoint at {killed_at} steps")

    out2 = tmp / "seg1.log"
    with out2.open("w") as log:
        p = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, timeout=timeout_s)
    errors = check(run_dir, tmp / "RUN_MANIFEST.csv", killed_at, run_id)
    if not a.webots:
        r0, r1 = _first_reset(out1.read_text()), _first_reset(out2.read_text())
        if not r1 or r1["episode_count"] <= 1:
            errors.append(f"episode_count not restored on resume: {r1}")
        print(f"first reset: run start {r0}, after resume {r1}")
    print(json.dumps(json.loads((run_dir / "run_record.json").read_text())["segments"], indent=1))
    print("folder:", tmp)
    if errors:
        print("FAIL\n- " + "\n- ".join(errors))
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()

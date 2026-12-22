#!/usr/bin/env python3
"""WP8 evaluation queue: run the frozen suite (scripts/run_eval.sh) on every completed training run.

Picks runs whose run_record.json says completed and whose final checkpoint exists, tier order first
(tier 1 clean/combined, then 2, 3, 4), seed order second. A run is done when every suite condition has a
summary.json in runs/<id>/eval/<actions>/. Keeps polling so runs that finish later are evaluated too;
stops when nothing is left and no training run is still running (or with --once).

  python3 scripts/eval_queue.py -n 2              # deterministic pass, 2 parallel evals
  GO1_EVAL_ACTIONS=stochastic python3 scripts/eval_queue.py -n 1 --only clean combined
Starts an evaluation only while fewer than --max-webots Webots instances (training + eval) run on this
machine, so evaluation fills slots the training queue leaves free.
Log: training_logs/eval_queue.out
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
SUITE_FILE = os.environ.get("GO1_EVAL_SUITE", "eval_suite.json")  # run_eval.sh inherits it
SUITE = json.loads((REPO / "configs" / SUITE_FILE).read_text())
WORLDS = [w for w in SUITE["worlds"] if any(c["world"] == w for c in SUITE["conditions"].values())]
TIERS = json.loads((REPO / "configs" / "tiers.json").read_text())["condition_order"]
ORDER = [c for t in sorted(TIERS, key=int) for c in TIERS[t]]
TAG = "" if SUITE_FILE == "eval_suite.json" else "_" + Path(SUITE_FILE).stem
LOG = REPO / "training_logs" / f"eval_queue{TAG}.out"


def log(msg: str) -> None:
    line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def record(run_dir: Path) -> dict:
    p = run_dir / "run_record.json"
    return json.loads(p.read_text()) if p.exists() else {}


def final_model(run_dir: Path, rec: dict) -> Path | None:
    tgt = rec.get("target_steps")
    if not tgt:
        return None
    p = run_dir / "checkpoints" / f"step_{int(tgt):09d}" / "model.zip"
    return p if p.exists() else None


def eval_done(run_dir: Path, actions: str) -> bool:
    out = run_dir / "eval" / actions
    return all((out / c / "summary.json").exists() for c in SUITE["conditions"])


def webots_running() -> int:
    r = subprocess.run(["pgrep", "-f", r"webots .*\.wbt"], capture_output=True, text=True)
    return len(r.stdout.split())


def candidates(actions: str, only: list[str] | None) -> tuple[list[tuple[str, Path]], int]:
    todo, running = [], 0
    for d in RUNS.iterdir():
        rec = record(d)
        if not rec or d.name.count("_") < 3:
            continue
        cond = d.name.rsplit("_", 3)[0]  # <cond>_<init>_s<seed>_<date>
        if cond not in ORDER or (only and cond not in only):
            continue
        if rec.get("status") != "completed":
            running += rec.get("status") in ("running", "new", "interrupted")
            continue
        m = final_model(d, rec)
        if m and not eval_done(d, actions):
            todo.append((d.name, m))
    def key(item):
        name = item[0]
        cond, init, seed, _ = name.rsplit("_", 3)
        return (ORDER.index(cond), seed, init)
    return sorted(todo, key=key), running


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=2, help="parallel evaluations")
    ap.add_argument("--only", nargs="*", help="training conditions to include")
    ap.add_argument("--once", action="store_true", help="do not wait for runs still training")
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--max-webots", type=int, default=4, help="start an eval only below this many Webots instances")
    a = ap.parse_args()
    actions = os.environ.get("GO1_EVAL_ACTIONS", "deterministic")
    active: dict[str, subprocess.Popen] = {}
    failed: set[str] = set()
    log(f"eval queue start suite={SUITE_FILE} actions={actions} n={a.n} episodes={SUITE['episodes']} max_webots={a.max_webots}")
    while True:
        for rid, p in list(active.items()):
            if p.poll() is not None:
                ok = p.returncode == 0 and eval_done(RUNS / rid, actions)
                log(f"done {rid} rc={p.returncode} {'OK' if ok else 'FAILED'}")
                if not ok:
                    failed.add(rid)
                del active[rid]
        todo, running = candidates(actions, a.only)
        todo = [t for t in todo if t[0] not in active and t[0] not in failed]
        while todo and len(active) < a.n and webots_running() < a.max_webots:
            rid, model = todo.pop(0)
            elog = open(RUNS / rid / f"eval_queue_{actions}{TAG}.log", "a")
            active[rid] = subprocess.Popen(["nice", "-n", "5", "bash", str(REPO / "scripts" / "run_eval.sh"), str(model), *WORLDS],
                                           stdout=elog, stderr=subprocess.STDOUT, cwd=REPO)
            time.sleep(20)  # let Webots appear in the process list before counting again
            log(f"start {rid} ({len(todo)} more waiting, {running} still training)")
        if not active and not todo and (a.once or running == 0):
            log(f"eval queue end; failed: {sorted(failed) or 'none'}")
            return 1 if failed else 0
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())

"""WP7: run training runs across N parallel headless Webots instances.

    python scripts/run_queue.py run --tiers 1 -n 2               tier 1: clean/combined x bc/scratch x seeds 1-3
    python scripts/run_queue.py run --tiers 2 3 4 -n 4
    python scripts/run_queue.py run --runs clean_bc_s1_20261219  explicit run ids
    python scripts/run_queue.py run --tiers 1 2 --seeds 3 -n 2   only seed 3 (e.g. on Colab)
    python scripts/run_queue.py run --tiers 1 --dry-run          list the runs and their state, launch nothing
    python scripts/run_queue.py throughput --parallel 1 2 4      steps/s at 1, 2, 4 instances (temp dirs)

Run ids: for each (condition, init, seed) an existing runs/<condition>_<init>_s<seed>_<date> folder is
reused (latest date), so a re-queued run resumes; otherwise today's UTC date (or --date).
A run is done when runs/<id>/run_record.json has status "completed"; done runs are skipped.
A launch that exits non-zero or leaves the run incomplete is relaunched at the front of the queue (the
trainer resumes from the last checkpoint) up to --retries times (default 20). Runs whose launch_run.sh is
already alive (started by an earlier queue) are adopted and watched, not started twice. Each launch is scripts/launch_run.sh <run_id>.
(Named run_queue.py, not queue.py, so it does not shadow the stdlib queue module.)
Queue log: training_logs/queue_<UTC time>.log (also printed).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.experiment.run_record import make_run_id  # noqa: E402

LAUNCH = REPO / "scripts" / "launch_run.sh"
CONFIGS = REPO / "configs"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Log:
    def __init__(self, path: Path | None):
        self.f = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = path.open("a")

    def __call__(self, msg: str) -> None:
        line = f"[{_now()}] {msg}"
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()


def _launch_alive(rid: str) -> bool:
    """True if a launch_run.sh for this run id is running (e.g. started by an earlier queue)."""
    r = subprocess.run(["pgrep", "-f", f"launch_run.sh {rid}$"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def runs_dir(env: dict | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("GO1_RUNS_DIR", "").strip() or REPO / "runs")


def run_state(run_id: str, rdir: Path) -> dict:
    p = rdir / run_id / "run_record.json"
    if not p.exists():
        return {"status": "new", "steps": 0, "target": None}
    r = json.loads(p.read_text())
    return {"status": r.get("status", "?"), "steps": r.get("steps", 0), "target": r.get("target_steps")}


def tier_runs(tiers: list[int], date: str | None, rdir: Path, only_seeds: list[int] | None = None) -> list[str]:
    plan = json.loads((CONFIGS / "tiers.json").read_text())
    seeds = json.loads((CONFIGS / "seeds.json").read_text())["training_seeds"]
    have = {json.loads(p.read_text())["condition"]: json.loads(p.read_text()).get("tier")
            for p in (CONFIGS / "conditions").glob("*.json")}
    out = []
    for t in tiers:
        conds = plan["condition_order"][str(t)]
        for c in conds:
            if have.get(c) != t:
                raise SystemExit(f"configs/conditions/{c}.json: tier {have.get(c)}, tiers.json says {t}")
        missing = sorted(c for c, ct in have.items() if ct == t and c not in conds)
        if missing:
            raise SystemExit(f"tier {t}: conditions {missing} are not in tiers.json condition_order")
        for seed in seeds["tier_5" if t == 5 else "tiers_1_4"]:
            if only_seeds and seed not in only_seeds:
                continue
            for c in conds:
                for init in plan["inits"][str(t)]:
                    prefix = f"{c}_{init}_s{seed}_"
                    existing = sorted(p.name for p in rdir.glob(prefix + "*")
                                      if p.name[len(prefix):].isdigit() and len(p.name) == len(prefix) + 8)
                    out.append(make_run_id(c, init, seed, date) if date or not existing else existing[-1])
    return out


def run_queue(run_ids: list[str], n: int, retries: int, env: dict, log: Log, poll_s: float = 5.0) -> dict:
    rdir = runs_dir(env)
    pending = []
    for rid in run_ids:
        s = run_state(rid, rdir)
        if s["status"] == "completed":
            log(f"skip {rid}: completed ({s['steps']} steps)")
        else:
            pending.append(rid)
    attempts = {rid: 0 for rid in pending}
    running: dict[str, tuple[subprocess.Popen | None, float]] = {}
    result = {}
    # adopt runs already being trained by an earlier queue (its launch_run.sh is still alive):
    # watch them instead of starting a second copy; they count towards the n slots
    for rid in list(pending):
        if _launch_alive(rid):
            pending.remove(rid)
            attempts[rid] = 1
            running[rid] = (None, time.time())
            log(f"adopt {rid}: already running ({run_state(rid, rdir)['steps']} steps in record)")
    last_disk = 0.0
    while pending or running:
        while pending and len(running) < n:
            rid = pending.pop(0)
            attempts[rid] += 1
            s = run_state(rid, rdir)
            log(f"start {rid} (attempt {attempts[rid]}, from {s['steps']} steps)")
            p = subprocess.Popen(["bash", str(LAUNCH), rid], env=env, cwd=REPO,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running[rid] = (p, time.time())
        time.sleep(poll_s)
        if time.time() - last_disk > 600:  # disk space every 10 min (two crashes coincided with ENOSPC)
            last_disk = time.time()
            free_gb = shutil.disk_usage(rdir).free / 1e9
            if free_gb < 5:
                log(f"WARNING low disk space: {free_gb:.1f} GB free")
        for rid, (p, t0) in list(running.items()):
            if p is None:
                if _launch_alive(rid):
                    continue
                rc = 0  # adopted: exit code unknown, judged by the run record
            else:
                rc = p.poll()
                if rc is None:
                    continue
            del running[rid]
            s = run_state(rid, rdir)
            wall = time.time() - t0
            if s["status"] == "completed" and rc == 0:
                log(f"done {rid}: {s['steps']} steps, {wall / 60:.1f} min this launch")
                result[rid] = "completed"
            elif attempts[rid] <= retries:
                # resume straight away (front of the queue) from the last checkpoint
                log(f"FAIL {rid}: exit {rc}, status {s['status']} at {s['steps']} steps; relaunching next")
                pending.insert(0, rid)
            else:
                log(f"GIVE UP {rid}: exit {rc}, status {s['status']} at {s['steps']} steps "
                    f"after {attempts[rid]} launches")
                result[rid] = f"failed ({s['status']})"
    return result


def cmd_run(a) -> int:
    rdir = runs_dir()
    ids = list(a.runs or []) + (tier_runs(a.tiers, a.date, rdir, a.seeds) if a.tiers else [])
    if not ids:
        raise SystemExit("give --tiers and/or --runs")
    if a.dry_run:
        for rid in ids:
            s = run_state(rid, rdir)
            print(f"{rid:40s} {s['status']:12s} {s['steps']}/{s['target'] or '?'}")
        return 0
    log = Log(REPO / "training_logs" / f"queue_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.log")
    log(f"queue: {len(ids)} runs, {a.n} parallel, {a.retries} retries")
    res = run_queue(ids, a.n, a.retries, dict(os.environ), log)
    failed = [r for r, v in res.items() if v != "completed"]
    log(f"queue finished: {len(res) - len(failed)} completed, {len(failed)} failed {failed}")
    return 1 if failed else 0


def cmd_throughput(a) -> int:
    """k instances of a short run (temp config/runs/manifest/log dirs) for each k; report steps/s."""
    tmp = Path(tempfile.mkdtemp(prefix="go1_throughput_"))
    cfg = tmp / "configs"
    shutil.copytree(CONFIGS, cfg)
    base = json.loads((cfg / "base.json").read_text())
    base["training"].update(total_timesteps=a.steps, checkpoint_every=a.steps)
    (cfg / "base.json").write_text(json.dumps(base, indent=2))
    log = Log(REPO / "training_logs" / f"throughput_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.log")
    log(f"throughput: {a.condition}_{a.init}, {a.steps} steps per run, parallel {a.parallel}, tmp {tmp}")
    rows = []
    for k in a.parallel:
        env = {**os.environ, "GO1_CONFIG_DIR": str(cfg), "GO1_RUNS_DIR": str(tmp / f"p{k}" / "runs"),
               "GO1_MANIFEST_PATH": str(tmp / f"p{k}" / "RUN_MANIFEST.csv"),
               "GO1_PROGRESS_LOG_DIR": str(tmp / f"p{k}" / "logs"),
               # seeds 1..k need not all have a BC checkpoint; every instance loads seed 1's
               "GO1_BC_CHECKPOINT": str(REPO / "runs" / "bc" / "bc_s1" / "go1_bc_policy.zip")}
        ids = [make_run_id(a.condition, a.init, s) for s in range(1, k + 1)]
        t0 = time.time()
        run_queue(ids, k, 0, env, log)
        wall = time.time() - t0
        sps = []
        for rid in ids:
            p = Path(env["GO1_RUNS_DIR"]) / rid / "run_record.json"
            segs = json.loads(p.read_text())["segments"] if p.exists() else []
            sps.append(segs[-1].get("steps_per_s") if segs and segs[-1].get("steps_per_s") else 0.0)
        ok = sum(1 for x in sps if x)
        rows.append((k, ok, sum(sps) / max(ok, 1), sum(sps), wall))
        log(f"parallel {k}: {ok}/{k} ok, per instance {[round(x, 1) for x in sps]} steps/s, "
            f"aggregate {sum(sps):.1f} steps/s, wall {wall:.0f} s (incl. startup)")
    log("parallel | ok | steps/s per instance | aggregate steps/s | wall s")
    for k, ok, per, agg, wall in rows:
        log(f"{k:8d} | {ok}/{k} | {per:20.1f} | {agg:17.1f} | {wall:.0f}")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if all(r[1] == r[0] for r in rows) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tiers", type=int, nargs="+")
    r.add_argument("--runs", nargs="+")
    r.add_argument("--seeds", type=int, nargs="+", help="only these base seeds (split machines by seed)")
    r.add_argument("-n", type=int, default=1, help="parallel Webots instances")
    r.add_argument("--retries", type=int, default=20, help="relaunches per run (each resumes from its last checkpoint)")
    r.add_argument("--date", help="YYYYMMDD for new run ids (default: reuse existing folder, else today UTC)")
    r.add_argument("--dry-run", action="store_true")
    t = sub.add_parser("throughput")
    t.add_argument("--parallel", type=int, nargs="+", default=[1, 2, 4])
    t.add_argument("--steps", type=int, default=20480, help="steps per run (10 PPO rollouts)")
    t.add_argument("--condition", default="combined")
    t.add_argument("--init", default="bc")
    t.add_argument("--keep", action="store_true", help="keep the temp dir")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_throughput(a)


if __name__ == "__main__":
    sys.exit(main())

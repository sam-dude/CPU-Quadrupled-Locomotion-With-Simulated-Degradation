"""Run id, run folder, config.json, hardware.json and the RUN_MANIFEST.csv row (WP3).

Layout
    runs/<run_id>/config.json        resolved config + config_hash (checked on resume)
    runs/<run_id>/hardware.json      machine, versions, peak RSS of the latest segment
    runs/<run_id>/run_record.json    status and one entry per training segment (start, resume, ...)
    RUN_MANIFEST.csv                 one row per run, rewritten in place on every status change

A segment is one process lifetime. A segment that ends without a clean exit (SIGKILL, crash,
power loss) is found still "running" by the next open() and closed as interrupted then.
Peak RSS is the controller process only; Webots itself runs in a separate process.
"""
from __future__ import annotations

import atexit
import csv
import fcntl
import hashlib
import json
import os
import platform
import plistlib
import resource
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from utils.logging.progress_log import write_progress_event

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path(os.getenv("GO1_RUNS_DIR", "").strip() or REPO_ROOT / "runs")
MANIFEST_PATH = Path(os.getenv("GO1_MANIFEST_PATH", "").strip() or REPO_ROOT / "RUN_MANIFEST.csv")
PACKAGES = ("numpy", "torch", "stable-baselines3", "gymnasium", "pandas", "matplotlib")
MANIFEST_COLUMNS = (
    "run_id", "condition", "init", "seed", "status", "steps", "target_steps",
    "start_utc", "end_utc", "wall_s", "steps_per_s", "segments", "interruptions",
    "bc_stage_s", "host", "machine_id", "headless", "webots", "python", "config_hash", "git_commit", "git_dirty", "run_dir",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_run_id(condition: str, init: str, seed: int, date: str | None = None) -> str:
    """`<condition>_<init>_s<seed>_<YYYYMMDD>`; date defaults to today (UTC)."""
    date = date or datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{condition}_{init}_s{int(seed)}_{date}"


def config_hash(config: dict) -> str:
    canon = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


# ---- hardware and versions ---------------------------------------------------------------
def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def _cpu_and_ram() -> dict:
    out = {"cpu": platform.processor() or platform.machine(), "logical_cores": os.cpu_count(),
           "physical_cores": None, "ram_gb": None}
    if sys.platform == "darwin":
        out["cpu"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or out["cpu"]
        pc, mem = _run(["sysctl", "-n", "hw.physicalcpu"]), _run(["sysctl", "-n", "hw.memsize"])
        out["physical_cores"] = int(pc) if pc.isdigit() else None
        out["ram_gb"] = round(int(mem) / 2**30, 1) if mem.isdigit() else None
    elif sys.platform.startswith("linux"):
        try:
            info = Path("/proc/cpuinfo").read_text()
            names = [l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")]
            out["cpu"] = names[0] if names else out["cpu"]
            pairs, phys = set(), None  # distinct (socket, core) pairs
            for line in info.splitlines():
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    pairs.add((phys, line.split(":")[1].strip()))
            out["physical_cores"] = len(pairs) or None
            mem = [l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal")]
            out["ram_gb"] = round(int(mem[0].split()[1]) / 2**20, 1) if mem else None
        except OSError:
            pass
    return out


def _machine_id() -> str:
    """Hashed, so the raw hardware UUID never lands in the repo."""
    raw = ""
    if sys.platform == "darwin":
        for line in _run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"]).splitlines():
            if "IOPlatformUUID" in line:
                raw = line.split("=")[-1].strip().strip('"')
    else:
        for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                raw = Path(p).read_text().strip()
                break
            except OSError:
                continue
    raw = raw or socket.gethostname()
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def webots_version() -> str | None:
    home = os.getenv("WEBOTS_HOME", "").strip()
    candidates = [Path(home)] if home else []
    candidates += [Path("/Applications/Webots.app"), Path("/usr/local/webots")]
    for h in candidates:
        plist = h / "Contents" / "Info.plist"
        if plist.exists():
            try:
                return plistlib.loads(plist.read_bytes()).get("CFBundleShortVersionString")
            except Exception:
                pass
        for txt in (h / "resources" / "version.txt", h / "Contents" / "Resources" / "version.txt"):
            if txt.exists():
                return txt.read_text().strip()
    return None


def _headless() -> bool | None:
    flag = os.getenv("GO1_HEADLESS", "").strip()
    if flag:
        return flag == "1"
    if sys.platform.startswith("linux"):
        return not os.getenv("DISPLAY")
    return None  # unknown; the launcher (WP7) sets GO1_HEADLESS


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 2**20 if sys.platform == "darwin" else rss / 2**10, 1)  # bytes on macOS, KiB on Linux


def git_state() -> dict:
    commit = _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])
    dirty = bool(_run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"]))
    return {"commit": commit or None, "dirty": dirty}


def hardware_info() -> dict:
    pkgs = {}
    for p in PACKAGES:
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pkgs[p] = None
    return {
        "recorded_utc": _now(),
        **_cpu_and_ram(),
        "os": platform.platform(),
        "host": socket.gethostname(),
        "machine_id": _machine_id(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "webots": webots_version(),
        "webots_home": os.getenv("WEBOTS_HOME") or None,
        "headless": _headless(),
        "packages": pkgs,
        "git": git_state(),
        "pid": os.getpid(),
        "peak_rss_mb": peak_rss_mb(),
    }


# ---- manifest ----------------------------------------------------------------------------
@contextmanager
def _locked(path: Path):
    lock = path.with_suffix(path.suffix + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def upsert_manifest_row(row: dict, path: Path | None = None) -> None:
    """Insert or replace the row for row['run_id']; safe across parallel runs (file lock)."""
    path = Path(path or MANIFEST_PATH)
    with _locked(path):
        rows = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r.get("run_id") != row["run_id"]]
        rows.append({k: row.get(k, "") for k in MANIFEST_COLUMNS})
        rows.sort(key=lambda r: r["run_id"])
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)


# ---- run record --------------------------------------------------------------------------
class RunRecord:
    """Create or reopen runs/<run_id>/. Use begin_segment() / end_segment() around training."""

    def __init__(self, run_id: str, config: dict, runs_dir: Path | None = None,
                 manifest_path: Path | None = None):
        self.run_id = run_id
        self.run_dir = Path(runs_dir or RUNS_DIR) / run_id
        self.manifest_path = Path(manifest_path or MANIFEST_PATH)
        self.config = config
        self.config_hash = config_hash(config)
        self.record_path = self.run_dir / "run_record.json"
        self._segment_open = False
        self._t0 = 0.0
        self.resumed = self.record_path.exists()

        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.run_dir / "config.json"
        if cfg_path.exists():
            saved = json.loads(cfg_path.read_text())
            if saved.get("config_hash") != self.config_hash:
                raise RuntimeError(
                    f"{run_id}: resolved config differs from the one the run started with "
                    f"({saved.get('config_hash')} vs {self.config_hash}); refusing to resume"
                )
        else:
            self._write_json(cfg_path, {"run_id": run_id, "config_hash": self.config_hash, "config": config})

        self.record = (json.loads(self.record_path.read_text()) if self.resumed else {
            "run_id": run_id, "status": "created", "created_utc": _now(), "config_hash": self.config_hash,
            "target_steps": None, "steps": 0, "segments": [],
        })
        self._close_stale_segment()

    # -- helpers --
    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str))
        os.replace(tmp, path)

    def _save(self) -> None:
        self._write_json(self.record_path, self.record)
        self._write_manifest()

    def _close_stale_segment(self) -> None:
        segs = self.record["segments"]
        if segs and segs[-1].get("status") == "running":
            seg = segs[-1]
            seg.update(status="interrupted", end_utc=None,
                       reason="no clean exit (killed or crashed); detected at the next start")
            self.record["status"] = "interrupted"
            write_progress_event(self.run_id, "interrupted", run_dir=self.run_dir,
                                 reason=seg["reason"], steps=self.record.get("steps"),
                                 detected_utc=_now())
            self._save()

    def _write_manifest(self) -> None:
        segs = self.record["segments"]
        hw = self.record.get("hardware", {})
        done = [s for s in segs if s.get("wall_s")]
        wall = sum(s["wall_s"] for s in done)
        trained = sum(s.get("steps_trained", 0) for s in done)
        cfg = self.config
        upsert_manifest_row({
            "run_id": self.run_id,
            "condition": cfg.get("condition", ""),
            "init": cfg.get("init", ""),
            "seed": cfg.get("seed", ""),
            "status": self.record["status"],
            "steps": self.record.get("steps", 0),
            "target_steps": self.record.get("target_steps") or "",
            "start_utc": segs[0]["start_utc"] if segs else "",
            "end_utc": self.record.get("end_utc") or "",
            "wall_s": round(wall, 1) if done else "",
            "steps_per_s": round(trained / wall, 2) if wall > 0 else "",
            "segments": len(segs),
            "interruptions": sum(1 for s in segs if s.get("status") == "interrupted"),
            "bc_stage_s": (self.record.get("bc_stage") or {}).get("bc_training_wall_s") or "",
            "host": hw.get("host", ""),
            "machine_id": hw.get("machine_id", ""),
            "headless": hw.get("headless", ""),
            "webots": hw.get("webots", ""),
            "python": hw.get("python", ""),
            "config_hash": self.config_hash,
            "git_commit": (hw.get("git") or {}).get("commit", ""),
            "git_dirty": (hw.get("git") or {}).get("dirty", ""),
            "run_dir": str(self.run_dir.relative_to(REPO_ROOT)) if self.run_dir.is_relative_to(REPO_ROOT) else str(self.run_dir),
        }, self.manifest_path)

    # -- segments --
    def begin_segment(self, start_steps: int, target_steps: int, resumed_from: str | None = None) -> None:
        hw = hardware_info()
        self._write_json(self.run_dir / "hardware.json", hw)
        self.record["hardware"] = {k: hw[k] for k in ("host", "machine_id", "headless", "webots", "python", "git")}
        self.record["target_steps"] = int(target_steps)
        self.record["steps"] = int(start_steps)
        self.record["status"] = "running"
        self.record["segments"].append({
            "index": len(self.record["segments"]), "status": "running", "start_utc": _now(),
            "start_steps": int(start_steps), "resumed_from": resumed_from,
            "host": hw["host"], "machine_id": hw["machine_id"], "pid": hw["pid"],
        })
        self._t0 = time.perf_counter()
        self._segment_open = True
        self._save()
        if resumed_from:
            write_progress_event(self.run_id, "resumed", run_dir=self.run_dir,
                                 steps=int(start_steps), checkpoint=resumed_from)
        atexit.register(self._atexit)

    def set_field(self, key: str, value) -> None:
        """Store an extra entry in run_record.json (e.g. bc_stage, kc_reached_end, final)."""
        self.record[key] = value
        self._save()

    def update_steps(self, steps: int) -> None:
        self.record["steps"] = int(steps)

    def end_segment(self, steps: int, status: str = "completed", reason: str = "") -> None:
        if not self._segment_open:
            return
        self._segment_open = False
        wall = time.perf_counter() - self._t0
        seg = self.record["segments"][-1]
        trained = int(steps) - seg["start_steps"]
        seg.update(status=status, end_utc=_now(), end_steps=int(steps), steps_trained=trained,
                   wall_s=round(wall, 1), steps_per_s=round(trained / max(wall, 1e-9), 2),
                   peak_rss_mb=peak_rss_mb(), reason=reason)
        self.record["steps"] = int(steps)
        self.record["status"] = status
        if status == "completed":
            self.record["end_utc"] = seg["end_utc"]
        hw_path = self.run_dir / "hardware.json"
        if hw_path.exists():
            hw = json.loads(hw_path.read_text())
            hw["peak_rss_mb"] = seg["peak_rss_mb"]
            self._write_json(hw_path, hw)
        self._save()

    def _atexit(self) -> None:
        if self._segment_open:
            try:
                self.end_segment(self.record.get("steps", 0), status="interrupted",
                                 reason="process exit before training end")
            except Exception:
                pass

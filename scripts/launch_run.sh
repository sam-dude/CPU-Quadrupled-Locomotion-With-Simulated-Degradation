#!/usr/bin/env bash
# WP7: one headless Webots training run (worlds/train.wbt, controller go1_train).
# Usage: scripts/launch_run.sh <run_id>          e.g. clean_bc_s1_20261219
# The trainer resumes from runs/<run_id>/checkpoints if present, so relaunching continues a run.
# Env: RUN_TIMEOUT_S (default 172800 = 48 h), WEBOTS_HOME / WEBOTS, GO1_RUNS_DIR, GO1_CONFIG_DIR,
#      GO1_MANIFEST_PATH, GO1_PROGRESS_LOG_DIR (all passed through to the controller).
# Log: <runs dir>/<run_id>/webots_<UTC time>.log (one per launch). Exit code = Webots exit code
# (0 = trained to target; 142 = timeout).
# macOS: /Applications/Webots.app, --minimize. Linux: webots on PATH, under xvfb-run -a when no DISPLAY.
# Writes controllers/{go1_train,go1_eval,go1_bc}/runtime.ini so Webots runs the repo's .venv Python
# (OI-24); the file holds an absolute path, so it is per machine and gitignored.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_ID="${1:?usage: launch_run.sh <run_id>}"
LIMIT="${RUN_TIMEOUT_S:-172800}"
RUNS_DIR="${GO1_RUNS_DIR:-$ROOT/runs}"
PY="$ROOT/.venv/bin/python3"
[ -x "$PY" ] || { echo "missing $PY (create the .venv from requirements.lock.txt)"; exit 2; }

for c in go1_train go1_eval go1_bc; do
  printf '; written by scripts/launch_run.sh (machine-specific)\n[python]\nCOMMAND = %s\n' "$PY" \
    > "$ROOT/controllers/$c/runtime.ini"
done

case "$(uname)" in
  Darwin)
    WEBOTS_HOME="${WEBOTS_HOME:-/Applications/Webots.app}"
    WEBOTS="${WEBOTS:-$WEBOTS_HOME/Contents/MacOS/webots}"
    CMD=("$WEBOTS" --batch --mode=fast --minimize --no-rendering --stdout --stderr) ;;
  *)
    WEBOTS="${WEBOTS:-webots}"
    CMD=("$WEBOTS" --batch --mode=fast --no-rendering --stdout --stderr)
    if [ -z "${DISPLAY:-}" ]; then
      command -v xvfb-run >/dev/null || { echo "no DISPLAY and no xvfb-run (apt install xvfb)"; exit 2; }
      CMD=(xvfb-run -a "${CMD[@]}")
    fi ;;
esac
export WEBOTS_HOME="${WEBOTS_HOME:-}" PATH="$ROOT/.venv/bin:$PATH" GO1_RUN_ID="$RUN_ID"

mkdir -p "$RUNS_DIR/$RUN_ID"
LOG="$RUNS_DIR/$RUN_ID/webots_$(date -u +%Y%m%dT%H%M%SZ).log"
echo "launch $RUN_ID -> $LOG"
perl -e "alarm $LIMIT; exec @ARGV" "${CMD[@]}" "$ROOT/worlds/train.wbt" > "$LOG" 2>&1
rc=$?
echo "run $RUN_ID exit $rc"
exit $rc

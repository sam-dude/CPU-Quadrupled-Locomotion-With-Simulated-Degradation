#!/usr/bin/env bash
# WP6: frozen evaluation suite for one policy, one headless Webots launch per world group.
# Usage: scripts/run_eval.sh <model.zip> [world ...]        (worlds: flat laterite debris uneven; default all; flat includes the 30/60 s tests)
# Env: GO1_EVAL_ACTIONS=stochastic, GO1_EVAL_OUT=<dir>, smoke: GO1_EVAL_EPISODES=2 GO1_EVAL_CONDITIONS=E0_clean,...
# Logs: <out>/<world>_<UTC time>.log, one per launch (out defaults to <run dir>/eval/<actions>);
#       events (start, each condition, end/failed) in training_logs/training_progress.{txt,jsonl} and <out>/progress.jsonl.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEBOTS_HOME="${WEBOTS_HOME:-/Applications/Webots.app}"
WEBOTS="${WEBOTS:-$WEBOTS_HOME/Contents/MacOS/webots}"
export WEBOTS_HOME PATH="$ROOT/.venv/bin:$PATH"
LIMIT="${EVAL_WORLD_TIMEOUT_S:-7200}"
MODEL="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; shift
WORLDS=("$@"); [ ${#WORLDS[@]} -gt 0 ] || WORLDS=(flat laterite debris uneven)
ACTIONS="${GO1_EVAL_ACTIONS:-deterministic}"
OUT="${GO1_EVAL_OUT:-$(python3 -c "import sys; sys.path.insert(0, '$ROOT'); from utils.eval.suite import default_out_dir; print(default_out_dir('$MODEL', '$ACTIONS'))")}"
mkdir -p "$OUT"
fail=0
for w in "${WORLDS[@]}"; do
  log="$OUT/${w}_$(date -u +%Y%m%dT%H%M%SZ).log"
  GO1_EVAL_MODEL="$MODEL" GO1_EVAL_WORLD="$w" GO1_EVAL_OUT="$OUT" GO1_EVAL_ACTIONS="$ACTIONS" \
    perl -e "alarm $LIMIT; exec @ARGV" \
    "$WEBOTS" --batch --mode=fast --minimize --no-rendering --stdout --stderr "$ROOT/worlds/eval_$w.wbt" > "$log" 2>&1
  rc=$?; echo "eval $w exit $rc ($log)"; [ $rc -eq 0 ] || fail=1
done
exit $fail

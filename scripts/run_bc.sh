#!/usr/bin/env bash
# WP5: BC dataset + checkpoint + BC-only rollout for each base seed, headless Webots.
# Usage: scripts/run_bc.sh 1 2 3        (or: scripts/run_bc.sh push_check)
# Logs: runs/bc/bc_s<seed>/<stage>.log. Trials: GO1_BC_EXPERT=unitree_foot GO1_BC_OUTPUT_DIR='runs/bc_trial/x_s{seed}'
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEBOTS_HOME="${WEBOTS_HOME:-/Applications/Webots.app}"
WEBOTS="${WEBOTS:-$WEBOTS_HOME/Contents/MacOS/webots}"
export WEBOTS_HOME PATH="$ROOT/.venv/bin:$PATH"
WORLD="${BC_WORLD:-$ROOT/worlds/bc.wbt}"
LIMIT="${BC_STAGE_TIMEOUT_S:-3600}"

launch() {  # stage seed log
  GO1_BC_STAGE="$1" GO1_BC_SEED="$2" perl -e "alarm $LIMIT; exec @ARGV" \
    "$WEBOTS" --batch --mode=fast --minimize --no-rendering --stdout --stderr "$WORLD" > "$3" 2>&1
}

if [ "${1:-}" = "push_check" ]; then
  mkdir -p "$ROOT/training_logs"
  launch push_check 0 "$ROOT/training_logs/bc_push_check.log"; echo "push_check exit $?"
  exit 0
fi

for seed in "$@"; do
  tmpl="${GO1_BC_OUTPUT_DIR:-runs/bc/bc_s{seed}}"; dir="${tmpl//\{seed\}/$seed}"
  case "$dir" in /*) ;; *) dir="$ROOT/$dir";; esac; mkdir -p "$dir"
  for stage in collect_train rollout; do
    launch "$stage" "$seed" "$dir/$stage.log"; rc=$?
    echo "seed $seed $stage exit $rc"
    [ $rc -eq 0 ] || { echo "see $dir/$stage.log"; break; }
  done
done

#!/usr/bin/env bash
# Rendered frames of one policy on the three terrains, for the paper figure (not an evaluation).
# Usage: scripts/snapshot_terrains.sh <run_id> <out_dir> "<cond>:<seed> ..."   (conditions from configs/eval_suite_terrain_hw.json)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEBOTS_HOME="${WEBOTS_HOME:-/Applications/Webots.app}"; WEBOTS="${WEBOTS:-$WEBOTS_HOME/Contents/MacOS/webots}"
export WEBOTS_HOME PATH="$ROOT/.venv/bin:$PATH" GO1_EVAL_SUITE=eval_suite_terrain_hw.json
RUN="$1"; OUT="$2"; shift 2
mkdir -p "$OUT"
for pair in $1; do
  cond="${pair%%:*}"; seed="${pair##*:}"
  world=$(python3 -c "import json; print(json.load(open('$ROOT/configs/eval_suite_terrain_hw.json'))['conditions']['$cond']['world'])")
  tmp="$ROOT/worlds/.snapshot_$world.wbt"
  sed 's/controller "go1_eval"/controller "go1_snapshot"/' "$ROOT/worlds/eval_$world.wbt" > "$tmp"
  # hide the robot's camera overlays in the 3D view (field 2 of renderingDevicePerspectives = shown)
  sed -E 's/^(renderingDevicePerspectives: [^;]+);1;/\1;0;/' "$ROOT/worlds/.eval_$world.wbproj" > "$ROOT/worlds/..snapshot_$world.wbproj"
  GO1_SNAP_MODEL="$ROOT/runs/$RUN/checkpoints/final/model.zip" GO1_SNAP_COND="$cond" GO1_SNAP_SEED="$seed" GO1_SNAP_OUT="$OUT" \
    perl -e 'alarm 600; exec @ARGV' "$WEBOTS" --batch --mode=fast --stdout --stderr "$tmp" > "$OUT/${cond}.log" 2>&1
  echo "$cond exit $? ($OUT/${cond}.log)"
  rm -f "$tmp" "$ROOT/worlds/..snapshot_$world.wbproj"
done

#!/usr/bin/env bash
# WP2: re-save every world with the installed Webots (R2027a) so all runs use identical files.
# For each world: copy it with the robot's controller swapped for go1_save_world, let Webots
# save it before the first step, restore the controller name, and write it to <out_dir>.
# Usage: scripts/upgrade_worlds.sh <out_dir>   (then diff <out_dir> against worlds/ and copy)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:?usage: upgrade_worlds.sh <out_dir>}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
WEBOTS_HOME="${WEBOTS_HOME:-/Applications/Webots.app}"
WEBOTS="${WEBOTS:-$WEBOTS_HOME/Contents/MacOS/webots}"
export WEBOTS_HOME PATH="$ROOT/.venv/bin:$PATH"

for world in "$ROOT"/worlds/*.wbt; do
  name="$(basename "$world" .wbt)"
  ctrl="$(grep -o 'controller "[^"]*"' "$world" | head -1 | sed 's/controller "\(.*\)"/\1/')"
  tmp="$ROOT/worlds/.save_tmp_${name}.wbt"
  sed "s/controller \"$ctrl\"/controller \"go1_save_world\"/" "$world" > "$tmp"
  GO1_SAVE_WORLD_TARGET="$OUT/${name}.wbt" perl -e 'alarm 60; exec @ARGV' \
    "$WEBOTS" --batch --mode=fast --minimize --no-rendering --stdout --stderr "$tmp" \
    > "$OUT/${name}.log" 2>&1 || echo "webots exit $? for $name (see $OUT/${name}.log)"
  rm -f "$tmp" "$ROOT/worlds/..save_tmp_${name}.wbproj"
  if [ -f "$OUT/${name}.wbt" ]; then
    sed -i '' "s/controller \"go1_save_world\"/controller \"$ctrl\"/" "$OUT/${name}.wbt"
    # Webots omits default fields on save; keep the timestep explicit (WP2).
    grep -q basicTimeStep "$OUT/${name}.wbt" || sed -i "" "s/^WorldInfo {$/WorldInfo {\\
  basicTimeStep 32/" "$OUT/${name}.wbt"
    echo "saved $name (controller $ctrl)"
  else
    echo "FAILED $name"
  fi
done

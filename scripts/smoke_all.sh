#!/usr/bin/env bash
# WP9: HANDOVER §10 smoke tests 1-9 in order, plus the plan's extra checks. Gates tier 1 training.
# Usage: scripts/smoke_all.sh            (~25-35 min on the Mac; Webots headless)
# Writes nothing to runs/ or RUN_MANIFEST.csv: BC, PPO and eval outputs go to training_logs/smoke_<UTC>/.
# Summary: training_logs/smoke_<UTC>/SUMMARY.txt (one PASS/FAIL line per test). Exit 1 if any test fails.
#   1  webots --version / --sysinfo; a headless world (check_observation) runs and exits 0
#   2+9 steps/s of one headless training instance vs the reference 150.5 / 129.0 (TP-01)
#   3  open-loop expert trot walks forward (BC collection's sanity check, from test 5's log)
#   4  degradation values, 12 conditions x sample/fixed (scripts/smoke_degradation.py)
#   5+6 fresh BC dataset + BC training + 5-episode BC rollout (seed 1, into the smoke folder)
#   7  20k-step PPO in Webots, killed and resumed; logging and record checks (smoke_resume.py --webots)
#   8  frozen eval suite, 5 episodes per condition, all four worlds, on test 6's BC policy
#   +  offline checks: observation (WP2), trainer (WP4), BC data (WP5), metrics (WP6)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
WEBOTS_HOME="${WEBOTS_HOME:-/Applications/Webots.app}"
WEBOTS="${WEBOTS:-$WEBOTS_HOME/Contents/MacOS/webots}"
export WEBOTS_HOME PATH="$ROOT/.venv/bin:$PATH"
OUT="$ROOT/training_logs/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
SUM="$OUT/SUMMARY.txt"
fail=0
result() {  # name rc note
  local s=PASS; [ "$2" -eq 0 ] || { s=FAIL; fail=1; }
  printf '%-4s %-34s %s\n' "$s" "$1" "$3" | tee -a "$SUM"
}
run() {  # name log cmd...   (rc of cmd)
  local name="$1" log="$2"; shift 2
  echo "== $name  (log: $log)"
  "$@" > "$log" 2>&1
}

# 1. Webots version, sysinfo, a headless world
{ "$WEBOTS" --version; "$WEBOTS" --sysinfo; } > "$OUT/t1_webots.log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
  perl -e 'alarm 600; exec @ARGV' "$WEBOTS" --batch --mode=fast --minimize --no-rendering --stdout --stderr \
    "$ROOT/worlds/check_observation.wbt" >> "$OUT/t1_webots.log" 2>&1; rc=$?
fi
result "1 webots + headless world" $rc "$(head -1 "$OUT/t1_webots.log")"

# 2 + 9. steps/s, one instance, vs reference 150.5 / 129.0
run "2+9 throughput" "$OUT/t2_throughput.log" "$PY" scripts/run_queue.py throughput --parallel 1 --steps 10240
rc=$?
sps=$(grep -Eo 'aggregate [0-9.]+ steps/s' "$OUT/t2_throughput.log" | tail -1 | grep -Eo '[0-9.]+')
[ -n "$sps" ] || rc=1
result "2+9 Go1 world steps/s" $rc "${sps:-?} steps/s (reference 150.5 / 129.0)"

# 4. degradation
run "4 degradation" "$OUT/t4_degradation.log" "$PY" scripts/smoke_degradation.py
result "4 degradation per factor" $? "$(tail -1 "$OUT/t4_degradation.log")"

# 5 + 6 (and 3). fresh BC dataset, training, rollout for seed 1
BCDIR="$OUT/bc_s1"
GO1_BC_OUTPUT_DIR="$BCDIR" run "5+6 BC" "$OUT/t5_bc.log" bash scripts/run_bc.sh 1
rc=$?
grep -q "exit [1-9]" "$OUT/t5_bc.log" && rc=1
# read results from bc_record.json (Webots stage logs are not kept in this output folder)
REC="$BCDIR/bc_record.json"
fwd=$("$PY" -c "import json;print(json.load(open('$REC'))['collection']['sanity_forward_distance_m'])" 2>/dev/null)
[ -n "$fwd" ] && awk -v f="$fwd" 'BEGIN{exit !(f>0.03)}'
result "3 open-loop trot forward" $? "forward ${fwd:-?} m (expert sanity check, 180 steps = 5.8 s)"
[ -f "$BCDIR/go1_bc_policy.zip" ] && [ -f "$BCDIR/trajectory_data.npz" ] || rc=1
read -r eps falls hl < <("$PY" -c "import json;r=json.load(open('$REC'));e=r['rollout']['episodes'];print(len(e),sum(x['terminated'] for x in e),r['training']['final_heldout_loss'])" 2>/dev/null)
[ "${eps:-0}" -ge 5 ] && [ "${falls:-1}" -eq 0 ] || rc=1
result "5+6 BC data, training, rollout" $rc "held-out loss ${hl:-?}, rollout ${eps:-0} eps, ${falls:-?} falls; $BCDIR"

# 7. 20k PPO in Webots with kill + resume
run "7 PPO 20k + resume" "$OUT/t7_ppo_resume.log" "$PY" scripts/smoke_resume.py --webots
result "7 PPO 20k, logging, resume" $? "$(tail -1 "$OUT/t7_ppo_resume.log")"

# 8. eval suite, 5 episodes per condition, on the fresh BC policy
if [ -f "$BCDIR/go1_bc_policy.zip" ]; then
  GO1_EVAL_EPISODES=5 GO1_EVAL_OUT="$OUT/eval" run "8 eval" "$OUT/t8_eval.log" \
    bash scripts/run_eval.sh "$BCDIR/go1_bc_policy.zip"
  rc=$?
else rc=1; fi
result "8 eval suite, 5 eps/condition" $rc "$OUT/eval"

# offline checks
for c in check_observation check_trainer check_bc check_metrics; do
  run "$c" "$OUT/x_$c.log" "$PY" "scripts/$c.py"
  result "+ $c" $? "$(tail -1 "$OUT/x_$c.log")"
done

echo; echo "summary: $SUM"; cat "$SUM"
exit $fail

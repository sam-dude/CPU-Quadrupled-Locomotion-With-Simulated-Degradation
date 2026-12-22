#!/usr/bin/env bash
# BC-only policies on the degraded-hardware terrains; starts only while fewer than 2 Webots run, so it cannot push the total past 4.
cd /Users/bunmiakinremi/Documents/GitHub/DLI-26-Research-Quadrupled-Locomotion
n(){ pgrep -f 'webots .*\.wbt' | wc -l; }
for s in 1 2 3; do
  for w in laterite debris uneven; do
    while :; do [ "$(n)" -lt 2 ] && sleep 8 && [ "$(n)" -lt 2 ] && break; sleep 10; done
    GO1_EVAL_SUITE=eval_suite_terrain_hw.json nice -n 5 bash scripts/run_eval.sh runs/bc/bc_s$s/go1_bc_policy.zip $w
  done
done

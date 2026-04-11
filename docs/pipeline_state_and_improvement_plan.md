# Go1 Pipeline Tiny State and Improvement Plan

Last updated: 2026-04-09

## Tiny Current State (now)

The current loop is:

1. collect trajectory
   - controller: controllers/go1_collect_trajectory/go1_collect_trajectory.py
   - output: training*runs/run_traj*\*/trajectory_data.npz

2. train BC policy
   - controller: controllers/go1_train_bc/go1_train_bc.py
   - output: training*runs/run_bc*\*/go1_bc_policy.zip

3. train PPO from stage config
   - controller: controllers/go1_train_ppo_from_bc/go1_train_ppo_from_bc.py
   - stage source order: GO1_TRAIN_STAGE, then configs/training/active_stage.json, then default
   - output: training*runs/run*\*/go1_ppo_final.zip and run_config.json

4. evaluate policy
   - canonical paper eval: controllers/go1_eval_paper_metrics/go1_eval_paper_metrics.py
   - clean wrapper: controllers/go1_eval_paper_metrics_clean/go1_eval_paper_metrics_clean.py
   - outputs: evaluation*paper_summary*\*.json, per-episode CSV, TensorBoard

## Fixes Applied

1. Canonical runbook command set added (train/eval/report)
   - see docs/pipeline_runbook_commands.md

2. Auto leaderboard report script added
   - script: scripts/generate_experiment_leaderboard.py
   - input: training*runs/run*_/evaluation*paper_summary*_.json
   - output: markdown table ranked by success, distance, velocity error, and power

3. Degraded-first robustness experiment configs created
   - configs/training/degraded/experiments/deg_r1_baseline_no_history.json
   - configs/training/degraded/experiments/deg_r2_history_stack3.json
   - configs/training/degraded/experiments/deg_r3_history_stack3_power2x.json

4. Webots-in-world evaluation workflow support added
   - controllers/go1_eval_paper_metrics/go1_eval_paper_metrics.py now reads env-backed defaults:
     - GO1_EVAL_RUN_FOLDER
     - GO1_EVAL_CHECKPOINT
     - GO1_EVAL_CONDITION
     - GO1_EVAL_FORCE_CLEAN_ENV
     - GO1_EVAL_FORCE_DEGRADED_ENV
     - GO1_EVAL_EPISODES
     - GO1_EVAL_MAX_STEPS
   - GO1_EVAL_OBS_HISTORY_FRAMES
   - GO1_EVAL_MECHANICAL_POWER_PENALTY_WEIGHT
   - GO1_EVAL_MECHANICAL_POWER_SCALE
   - this lets you stay in a world/controller flow while selecting policy and condition without editing constants each time

5. Degraded robustness core improvements implemented
   - Observation history stacking via GO1_OBS_HISTORY_FRAMES
   - Mechanical power penalty scaling via GO1_MECHANICAL_POWER_PENALTY_WEIGHT
   - Observation-shape compatibility guardrails for both training and evaluation

## Current Risks (still relevant)

1. latest-artifact auto-pick can still hide provenance when run_folder_name is null
2. multiple eval entrypoints still exist (wrapper + canonical script), so keep canonical command usage for reporting
3. Any observation-history change (k value) requires policy checkpoints trained with the same input shape

## Immediate Launch Plan (Degraded Robustness R1/R2/R3)

1. run R1 degraded baseline and capture summary json
2. run R2 with observation history stack and compare against R1
3. run R3 with history stack and stronger power penalty and compare against R2
4. generate leaderboard markdown with scripts/generate_experiment_leaderboard.py
5. fill docs/experiment_scorecard_template.md for promotion/rejection decision

If R3 (or R2) provides robust gains in degraded conditions, then port the same combination to clean-environment experiments as the next stage.

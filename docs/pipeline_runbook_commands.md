# Canonical Pipeline Runbook Commands

Use these commands as the single source of truth for train/eval/report.

## 1) Train

Run one stage config by path (recommended for experiments):

```powershell
$env:GO1_TRAIN_STAGE = "configs/training/degraded/experiments/deg_r1_baseline_no_history.json"
python controllers/go1_train_ppo_from_bc/go1_train_ppo_from_bc.py
Remove-Item Env:GO1_TRAIN_STAGE
```

Swap stage path for the degraded robustness series:

- configs/training/degraded/experiments/deg_r2_history_stack3.json
- configs/training/degraded/experiments/deg_r3_history_stack3_power2x.json

## 2) Evaluate (canonical paper metrics)

CLI mode (explicit run folder):

```powershell
python controllers/go1_eval_paper_metrics/go1_eval_paper_metrics.py `
  --run-folder run_deg_robust_r1_YYYYMMDD_HHMMSS `
  --condition degraded `
  --force-degraded-env `
  --episodes 50
```

Webots-in-world mode (no script constant edits required):

```powershell
$env:GO1_EVAL_RUN_FOLDER = "run_deg_robust_r1_YYYYMMDD_HHMMSS"
$env:GO1_EVAL_CONDITION = "degraded"
$env:GO1_EVAL_FORCE_CLEAN_ENV = "0"
$env:GO1_EVAL_FORCE_DEGRADED_ENV = "1"
$env:GO1_EVAL_EPISODES = "50"

# Launch/run controller in Webots world as usual.
# The eval controller reads these env-backed defaults.

# Optional eval-time overrides (only if you need to force them manually):
# $env:GO1_EVAL_OBS_HISTORY_FRAMES = "3"
# $env:GO1_EVAL_MECHANICAL_POWER_PENALTY_WEIGHT = "2.0"

Remove-Item Env:GO1_EVAL_RUN_FOLDER
Remove-Item Env:GO1_EVAL_CONDITION
Remove-Item Env:GO1_EVAL_FORCE_CLEAN_ENV
Remove-Item Env:GO1_EVAL_FORCE_DEGRADED_ENV
Remove-Item Env:GO1_EVAL_EPISODES
if (Test-Path Env:GO1_EVAL_OBS_HISTORY_FRAMES) { Remove-Item Env:GO1_EVAL_OBS_HISTORY_FRAMES }
if (Test-Path Env:GO1_EVAL_MECHANICAL_POWER_PENALTY_WEIGHT) { Remove-Item Env:GO1_EVAL_MECHANICAL_POWER_PENALTY_WEIGHT }
```

If you want to evaluate a direct checkpoint path instead of run folder:

```powershell
$env:GO1_EVAL_CHECKPOINT = "training_runs/run_xxx/go1_ppo_final.zip"
python controllers/go1_eval_paper_metrics/go1_eval_paper_metrics.py --condition degraded --force-degraded-env
Remove-Item Env:GO1_EVAL_CHECKPOINT
```

## 3) Report (auto leaderboard)

Print leaderboard to terminal:

```powershell
python scripts/generate_experiment_leaderboard.py --condition degraded --run-folder-contains deg_robust --limit 20
```

Write leaderboard markdown file:

```powershell
python scripts/generate_experiment_leaderboard.py `
  --condition degraded `
  --run-folder-contains deg_robust `
  --limit 20 `
  --output docs/leaderboards/degraded_robustness_leaderboard_latest.md
```

## 4) One-pass Degraded Robustness Checklist

1. train R1 baseline (no history, power-aware alpha=1.25)
2. train R2 history stack (k=3, same alpha=1.25)
3. train R3 history stack plus stronger power penalty (alpha=2.0)
4. run leaderboard script
5. fill docs/experiment_scorecard_template.md

## 5) Promotion Rule

Promote the degraded configuration only if success rate stays non-decreasing and either mean velocity tracking error or mean distance improves, while mean mechanical power remains within your accepted regression bound.

If R3 wins in degraded, copy the same pattern into clean-environment configs as the next phase.

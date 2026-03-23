# Stage A/B Training Reproducibility

This project now uses explicit stage presets in `configs/training`.

- `stage_a.json`: starts PPO from BC model (`run_bc_*/go1_bc_policy.zip`), mobility-first constraints.
- `stage_b.json`: resumes PPO from Stage A (`run_ppo_stage_a_*/go1_ppo_final.zip`), tighter hardware-reality constraints.

## File layout

- `controllers/go1_train_ppo_from_bc/go1_train_ppo_from_bc.py`:
  - loads active stage from `configs/training/active_stage.json`
  - optionally overrides stage from `GO1_TRAIN_STAGE`
  - applies GO1 environment parameters from JSON
  - resolves initialization artifact (`bc` or `ppo`)
  - writes `run_config.json` for full provenance
- `configs/training/active_stage.json`
- `configs/training/stage_a.json`
- `configs/training/stage_b.json`

Every new run writes:

- `training_runs/<run_name>/run_config.json`
- `training_runs/<run_name>/monitor.csv`
- `training_runs/<run_name>/episode_metrics_clean.csv`
- `training_runs/<run_name>/rollout_metrics_clean.csv`
- `training_runs/<run_name>/go1_ppo_final.zip`

## Reproducible sequence

Set your active stage once (recommended for Webots workflow):

```powershell
# Edit configs/training/active_stage.json
{
  "stage": "stage_a"
}
```

Run from workspace root:

```powershell
python controllers/go1_train_ppo_from_bc/go1_train_ppo_from_bc.py
```

Then evaluate Stage A model and verify it satisfies your gate metrics.

```powershell
# Example: set the run folder in go1_eval_policy.py then execute
python controllers/go1_eval_policy/go1_eval_policy.py
```

Then launch Stage B (will auto-pick latest `run_ppo_stage_a_*` unless `run_folder_name` is set in `stage_b.json`).

```powershell
python controllers/go1_train_ppo_from_bc/go1_train_ppo_from_bc.py
```

Optional one-off override (does not change `active_stage.json`):

```powershell
$env:GO1_TRAIN_STAGE = "stage_b"
python controllers/go1_train_ppo_from_bc/go1_train_ppo_from_bc.py
Remove-Item Env:GO1_TRAIN_STAGE
```

## Freezing an exact artifact

For strict reproducibility across machines/people, set explicit source run names:

- In `stage_a.json` set `init_model.run_folder_name` to a specific BC run.
- In `stage_b.json` set `init_model.run_folder_name` to a specific Stage A run.

This prevents "latest run" drift.

## Notes

- Stage resolution order: `GO1_TRAIN_STAGE` env override -> `active_stage.json` -> default `stage_b`.
- Reward formula is printed at start and copied into `run_config.json`.

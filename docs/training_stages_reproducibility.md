# Training Stages Reproducibility

This project now uses explicit stage presets in `configs/training`.

Recommended structure is grouped by environment regime:

- `configs/training/clean/` for non-degraded training (`stage_a`, `stage_b`, `clean_policy`, `clean_policy_from_bc`)
- `configs/training/degraded/` for degraded-environment training (`degraded_policy`, `degraded_policy_from_bc`)

- `stage_a.json`: starts PPO from BC model (`run_bc_*/go1_bc_policy.zip`), mobility-first constraints.
- `stage_b.json`: resumes PPO from Stage A (`run_ppo_stage_a_*/go1_ppo_final.zip`), tighter hardware-reality constraints.
- `clean/clean_policy.json`: clean-dynamics paper baseline using simple survival-centric reward.
- `clean/clean_policy_from_bc.json`: retrain clean policy from BC with simple direction-command reward.
- `degraded/degraded_policy.json`: follow-up degraded-policy stage initialized from clean-policy outputs.
- `degraded/degraded_policy_from_bc.json`: retrain degraded policy directly from BC with simple direction-command reward.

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
- `configs/training/clean/clean_policy.json`
- `configs/training/clean/clean_policy_from_bc.json`
- `configs/training/degraded/degraded_policy.json`
- `configs/training/degraded/degraded_policy_from_bc.json`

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
  "stage": "clean/stage_a"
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

Then launch Stage B (will auto-pick latest `run_clean_stage_a_*` unless `run_folder_name` is set in `clean/stage_b.json`).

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

- In `clean/stage_a.json` set `init_model.run_folder_name` to a specific BC run.
- In `clean/stage_b.json` set `init_model.run_folder_name` to a specific Stage A run.

This prevents "latest run" drift.

## Notes

- Stage resolution order: `GO1_TRAIN_STAGE` env override -> `active_stage.json` -> default `stage_b`.
- Reward formula is printed at start and copied into `run_config.json`.

## Research naming

- Use `clean/clean_policy` as the documented non-degraded baseline stage.
- Keep `degraded/degraded_policy` as the later robustness/degradation stage for subsequent experiments.

## BC re-initialized variants

- Use `clean/clean_policy_from_bc` to retrain $\pi_C$ from $\pi_{BC}$ with simple direction-command reward.
- Use `degraded/degraded_policy_from_bc` to retrain $\pi_D$ from $\pi_{BC}$ with the same reward, while enabling degradation in runtime environment setup.

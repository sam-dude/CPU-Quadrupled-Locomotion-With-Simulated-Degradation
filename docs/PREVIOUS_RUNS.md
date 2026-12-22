# Previous training runs (`training_runs/`, added 2026-12-19)

85 run folders (1.2 GB) from the original experiments, Feb–May 2026, trained on a Windows machine
(`C:\Users\USER\Robotics\R1 Training`), single seed 42. They predate every fix in this repo
(OI-11 friction no-op, OI-27 robot mass 25.1 kg, OI-31 root body 353 m below the trunk), so they
document what the paper reports but are **not** comparable with new runs. The paper reports one
experiment only: either these runs or the new pipeline, never both. If the new pipeline is used, nothing
here appears in the paper; these runs only inform parameter choices (e.g. the tier 5 penalty).

## 1. What is there

| Group | Folders | Content |
| --- | --- | --- |
| `run_traj_*` | 27 | BC datasets (`trajectory_data.npz`, some `_window3`) |
| `run_bc_*` | 9 | BC policies (`go1_bc_policy.zip`); configs from 2026-03-28 on |
| `run_*`, `run_ppo_base_*`, `run_ppo_from_bc_*`, `run_ppo_stage_a/b_*`, `run_clean_policy*` | 37 | development runs, 50k–500k steps, many aborted after 0–60k |
| `baseline_pi_C_20260324` | 1 | an earlier π_C (from stage B, 400k steps) with a clean evaluation |
| **Paper runs** (below) | 4 | 2.5M steps each, final model, monitor, per-episode and per-rollout metrics, evaluation CSV/JSON |
| other degraded / `deg_robust_r3` | 7 | shorter degraded attempts (15k–500k), r3 stopped at 400k |

## 2. The paper's runs

All four: PPO from `run_bc_20260328_160926` (dataset `run_traj_20260328_153244`, 7 120 samples),
seed 42, 2.5M steps, checkpoint every 5 000, direction mode, cmd vx 0.8, k_c 0.25 → 1.0 over 500
episodes, residual 0.3 rad. Speed target not set, so the code default 0.7 → 1.0 over 300 episodes
applied (ENV-21). BC trot parameters match TT-01–TT-08; pushes forward-only (BD-13).

| Paper name | Folder | Differences |
| --- | --- | --- |
| π_C (EXP-005B) | `run_clean_policy_from_bc_20260328_162902` | clean |
| π_D (EXP-006B) | `run_degraded_policy_from_bc_20260402_221943` | degradation on: torque U(0.6, 0.8), latency U(15, 40) ms, IMU noise 0.05, IMU bias ±0.05, friction U(0.2, 1.0) (a no-op then, OI-11) |
| Reward exploitation, first 2.5M (DEG-R1) | `run_deg_robust_r1_20260409_175127` | as π_D, plus `REWARD_MECHANICAL_POWER` 0.16 (default 0.06), `REWARD_TORQUE_EFFORT` 0.035 (default 0.012), `MECHANICAL_POWER_PENALTY_WEIGHT` 1.0, `OBS_HISTORY_FRAMES` 1 |
| Reward exploitation, 2.5M → 5M | `run_deg_robust_r1_resume_20260410_020019` | resumed from DEG-R1's 2.5M checkpoint, same settings |

Those four reward variables do not exist in this repo's code (HEAD or working tree): the runs used
a newer version of `go1_reward.py` that was not committed. Tier 5 needs them added (OI-25).

Training throughput (from the evaluation JSONs): π_C 150.5 steps/s, 5.22 h; π_D 129.0 steps/s,
5.73 h; DEG-R1 171.1 steps/s, 4.33 h; resume 163.5 steps/s, 4.58 h.

## 3. Which evaluation file each paper number comes from

All old evaluations: 50 episodes (DEG-R1: 25), 1000-step horizon (32 s, confirms OI-21),
deterministic, degraded = training ranges resampled (EV-09). No world name is stored in the
summaries; terrain is inferred from the matching numbers and dates.

| Paper table / text | π_C file (`run_clean_policy_from_bc_…/evaluation_paper_summary_…`) | π_D file (`run_degraded_policy_from_bc_…/…`) |
| --- | --- | --- |
| Clean 18.17 m | `clean_20260330_185546` (18.172 m) | – |
| Cross-condition (Table cross) | `degraded_20260403_105422` (7.445 m) | `degraded_20260403_103009` (9.500 m) |
| Laterite | `degraded_20260405_145728` (5.374 m) | `degraded_20260405_153457` (6.427 m) |
| Debris | **mixed, see below** | `degraded_20260408_125619` (9.784 m) |
| Uneven | `degraded_20260408_203800` (5.203 m) | `degraded_20260408_210131` (7.584 m) |
| Exploitation 4.59 m, 39.35 W, FCR 0.974, 40 transitions | `run_deg_robust_r1_resume_…/…_degraded_20260410_071626` | – |

## 4. Problems found in the paper's numbers

1. **π_C debris row is the uneven row.** Every π_C debris value (5.20 m, 1.35 %, 0.569 m/s,
   98.98 W, 35.1 %) equals the uneven file `degraded_20260408_203800`, except contact transitions
   (474.7), which come from `degraded_20260408_124551`. That file, from the same session as the
   π_D debris run, is most likely the real π_C debris result: 7.69 m, slip 1.84, 0.495 m/s,
   100.58 W, full contact 45.7 %, 474.7 transitions. With it, π_D's debris gain is +27 %, not +88 %.
2. **Slip is a ratio, not a percent.** `mean_true_slip_ratio` is stance slip distance / intended
   distance: 1.45 means 145 %, but the paper prints "1.45 %". The values above 1 also show the
   old foot-centre measure counting rolling (OI-36).
3. **Collapse comparison mixes runs.** "Contact transitions collapsed from 675 to 40" compares
   π_D (675) with the exploitation run at 5M (40); the same run at 2.5M had 663.
4. **Evaluation spread.** Repeat degraded evaluations of the same π_C model give 5.2–8.6 m,
   and of π_D 6.4–9.8 m, depending on the date (code changes and resampled degradation). The
   cross-condition gap (+27.6 %) is within this spread.
5. Single seed, so no interval can be given for any old result.

## 5. Old paper runs vs the new pipeline (2026-12-19)

**Same:** PPO from a BC checkpoint, PPO hyperparameters (SB3 defaults, pi/vf [64, 64], tanh), 2.5M
steps (5M for exploitation), direction mode, cmd vx 0.8, every reward weight (RW-*), exploitation
weights 0.16 / 0.035, k_c 0.25 → 1.0 over 500 episodes, residual 0.3 rad, 1000-step training
episodes, no-progress patience 1500, contact settings, target settings, degradation training
ranges (torque U(0.6, 0.8), latency U(15, 40) ms, IMU noise 0.05, bias ±0.05, friction
U(0.2, 1.0)), BC training (50 epochs, batch 64, lr 1e-3), trot parameters TT-01–TT-08, forward-only
BC pushes U(6, 12) N.

**Different, bug fixes (cannot be matched without the bug):** robot mass 25.1 → 13.1 kg (OI-27);
root body 353 m below the trunk (OI-31); friction randomisation had no effect (OI-11); gyro
perturbed (OI-22); BC rollout flag bug (WP5).

**Different, design choices that could be set back to the old value:**

| Item | Old runs | New pipeline | Source |
| --- | --- | --- | --- |
| Speed target (reward, tracking) | 0.7 → 1.0 over 300 episodes (code default) | 0.8 fixed | OI-12, ENV-21 |
| Nominal friction, training world | unset → Webots default 1.0 | 0.8 | OI-10, TR-01 |
| BC expert | joint-sine trot, open loop, 7 120 samples | Unitree-style foot trot, heading hold, command noise, 10 000 samples, 20 % held out | OI-30, WP5 |
| Seeds | one, 42 | 1, 2, 3 | SD-03 |
| Training floor | 25 m (20.7 m ahead) | 100 m | OI-34 |
| Evaluation horizon | 1000 steps (32 s) | 10 s (paper text) | OI-21, EV-06 |
| Degraded evaluation | training ranges resampled each episode | fixed values E1–E3 | OI-06, EV-02–04 |
| Evaluation start state | same pose, chained episodes | full reset, seeded yaw ±0.1 and joint offsets | OI-33, EV-12 |

Decision 2026-12-19 (Bunmi): nothing goes back to the old value (the 1000-step horizon was tried and dropped: keep the paper's 10 s); speed target, nominal friction, BC expert, seeds (1, 2, 3), floor length and evaluation method stay as in the new pipeline.

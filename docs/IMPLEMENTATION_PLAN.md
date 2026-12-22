# Implementation plan for the GUIDELINE.md experiments

Drafted 2026-12-17 from `handover/GUIDELINE.md`, `handover/HANDOVER.md` and the code in this repository (commit `2d3d251`). Status: draft for review. No training has been started.

## 1. What the existing code gives us

| Area | Existing piece | Reusable? |
| --- | --- | --- |
| Environment | `utils/envs/go1_env.py` (`Go1Env`, gym API, supervisor-based, env-var configured) | Yes, with changes below |
| Reward | `utils/rewards/go1_reward.py`, notes in `docs/reward_design_notes.md` | Yes, frozen as is; source of reward-term definitions for the paper |
| Expert trot + BC | `utils/pipelines/bc_pipeline.py`, `controllers/go1_collect_trajectory`, `controllers/go1_train_bc` | Yes; extend saved fields |
| PPO from BC | `controllers/go1_train_ppo_from_bc` (stage JSON → env vars, writes `run_config.json`) | Yes; becomes the single training entry point |
| PPO from scratch | `controllers/go1_train_ppo_base` (hard-coded settings, no stage config) | Merge into the main trainer as `init_model.source: "scratch"` |
| Evaluation | `controllers/go1_eval_paper_metrics` (50 episodes, clean/degraded overrides, per-step CSV) | Yes; rebuild around a frozen suite |
| Worlds | `world.wbt`, `world_laterite`, `world_debris`, `world_uneven`, plus `world_curb`, `world_pothole`, `world_ng_composite` | Yes (R2025a files; all runs use Webots R2027a, OI-23) |
| Configs | `configs/training/{clean,degraded}/*.json`, `active_stage.json` | Yes; generate one per run |
| Callbacks / logging | `utils/callbacks/training_callbacks.py`, `utils/logging/paper_metrics.py` | Yes; add hardware log and run id |

## 2. Gaps and conflicts found in the code (go to OPEN_ITEMS.md)

These must be settled before tier 1, because they change what every run means.

1. **Observation is 34-D, not 52-D.** `Go1Env.observation_space` is `(34,)`: joint positions 12, joint velocities 12, roll/pitch/yaw 3, gyro 3, foot contacts 4. The manuscript lists 52 (base linear velocity, projected gravity, velocity command and previous action are absent; RPY is used instead of projected gravity). Decide: implement the 52-D observation as in the paper, or keep 34-D and correct the paper. Either way all new runs use one observation.
2. **Simulation timestep is probably 32 ms.** No `basicTimeStep` is set in `worlds/*.wbt`, so Webots uses its default. Latency is converted with `round(ms / timestep)`, so 15–40 ms becomes 0 or 1 step and is not interpolated. Confirm the timestep at runtime; then either lower it (e.g. 8 ms with a fixed control decimation) or implement interpolation as the manuscript describes.
3. **Latency delays observations only.** Actions are not delayed. State this in the paper or add action delay.
4. **One switch for all degradation.** `GO1_DEGRADATION_MODEL_ACTIVE` gates torque, latency, IMU noise, IMU bias and friction together, so the attribution set cannot be run. Friction is only applied when this flag is on.
5. **Unseeded environment randomness.** Degradation sampling uses the global `np.random`; there are no separate streams for env randomisation, PPO sampling, BC data and evaluation. Evaluation episodes are not seed-matched across policies.
6. **Degraded evaluation samples ranges.** `_apply_degraded_environment_override` reuses the training ranges, not fixed evaluation values. GUIDELINE requires frozen E1–E3 values.
7. **IMU noise/bias values come from the degraded stage config** (`IMU_NOISE_STD = 0.05`, `IMU_BIAS_RANGE = 0.05`, uniform ±0.05; code defaults are 0.0), applied to RPY and gyro alike. Recorded in the register as config-sourced, unit rad and rad/s, illustrative.
8. **PPO settings are SB3 defaults.** `PPO("MlpPolicy")` with no kwargs (64-64 tanh, lr 3e-4, n_steps 2048, batch 64, 10 epochs, γ 0.99, λ 0.95, clip 0.2). BC trains that same policy (50 epochs, batch 64, lr 1e-3). Record the resolved values from the installed SB3 version, not from memory.
9. **Push settings differ between files.** `bc_pipeline.py` defaults 12–24 N; the collect controller overrides 6–12 N, forward-only, every 3 s for 2 steps. The controller values are the ones used; record them.
10. **Clean-eval friction is 1.0** in the override, while world friction may differ (curb 0.9, others 0.8). Fix the nominal friction once.

## 3. Target code layout

Keep the Webots controller structure (it must stay under `controllers/`), but move logic into `utils/` so controllers become thin launchers.

```
configs/
  base.json                  frozen recipe: env, reward, PPO, BC, k_c, timestep, budget
  conditions/*.json          one file per training condition (only degradation factors differ)
  eval_suite.json            frozen E0–E3, T1–T3, push and long-episode settings
  seeds.json                 training seeds and the 50 evaluation episode seeds
utils/
  experiment/config.py       merge base + condition + seed → resolved run config; config hash
  experiment/seeding.py      one base seed → named RNG streams
  experiment/run_record.py   run id, hardware.json, RUN_MANIFEST.csv row, resume state
  envs/degradation.py        per-factor degradation model (T, L, N, B, F)
  eval/suite.py              runs one frozen policy over the suite
  eval/metrics.py            all metric definitions in one place
  analysis/aggregate.py      per-seed means → mean, SD, t-CI, Welch, bootstrap, Holm
controllers/
  go1_train/                 single trainer: BC-init or scratch, any condition
  go1_eval_suite/            single evaluator
  go1_collect_trajectory/, go1_train_bc/   kept, extended
scripts/
  launch_run.sh              headless webots per run (xvfb-run, --batch --mode=fast)
  queue.py                   runs a list of run ids across N parallel Webots instances
runs/<run_id>/               config.json, hardware.json, train.log, checkpoints/, eval/*.csv
results/                     aggregated tables and figures
RUN_MANIFEST.csv, PARAMETER_REGISTER.md, OPEN_ITEMS.md
```

Old configs and controllers stay in place (read-only reference) until the new path passes the smoke tests.

## 4. Work packages

Ordered by dependency. Estimates are developer time, not compute.

### WP0. Register and open items (0.5 day)
- Create `PARAMETER_REGISTER.md` with every value found in section 2, each with file path and commit `2d3d251`.
- Create `OPEN_ITEMS.md` with the conflicts in section 2 and the decisions in HANDOVER §13.
- Done when: every number in `configs/base.json` has a register row.

### WP1. Per-factor degradation model (0.5 day)
- New `utils/envs/degradation.py` with five independent switches and ranges: `torque`, `latency`, `imu_noise`, `imu_bias`, `friction`. Each has a `train` range and an `eval` fixed value.
- `Go1Env` takes a degradation spec object instead of one env-var flag. Friction is applied whenever the friction factor is on, independent of the others.
- Two modes: `sample` (training, uniform per episode) and `fixed` (evaluation, register values).
- Latency per WP2 decision (interpolated buffer or step delay at a finer timestep).
- Logged per episode: every sampled value.
- Done when: smoke test 4 prints per-factor values for all 12 attribution conditions and they match the table in GUIDELINE.

### WP2. Observation and timestep (0.5–1 day, depends on decision 2.1 and 2.2)
- Read `basicTimeStep` at runtime and record it; set it explicitly in every world file.
- Open and save every world in Webots R2027a once and commit the upgraded files, so all runs use identical worlds.
- If the 52-D observation is chosen: add base linear velocity (supervisor, noted as ground truth), projected gravity from IMU quaternion, command, previous action; residual joint positions and contacts. Update BC pipeline to the same observation.
- Write the observation-to-sensor mapping table (GUIDELINE §Mapping) from the code.
- Done when: observation shape, order and source are documented and asserted in a unit check.

### WP3. Seeding and run records (0.5 day)
- `seeding.py`: base seed → streams for network init, PPO sampling, env randomisation, BC data, evaluation. Env uses its own `np.random.Generator`, not the global one.
- `run_record.py`: run id `<condition>_<init>_s<seed>_<date>`; writes `config.json` (resolved), `hardware.json` (CPU, cores, RAM, peak RSS, OS, Webots/Python/package versions, headless flag, machine id), manifest row, start/end times, steps/s.
- Resumable training: checkpoint model + VecNormalize (if used) + RNG states + step count every N steps; trainer resumes from the latest.
- Done when: killing and resuming a 20k-step run continues the step count and logs the interruption.

### WP4. Unified trainer (0.5 day)
- One controller reads `GO1_RUN_ID` (env var set by the launcher), loads the resolved config, and trains with `init: bc | scratch`.
- PPO hyperparameters passed explicitly from `base.json` (no reliance on library defaults), identical for both inits.
- k_c curriculum unchanged; log what it scales and the step at which it reaches 1.0.
- Final checkpoint at exactly 2.5M steps is the evaluated one.
- Records BC-stage time separately for BC-initialised runs.

### WP5. BC data and BC variants (0.5 day)
- Collection saves per step: observation, reference trot action, executed action, push flag, push magnitude, time since push.
- Report share of pushed steps where executed ≠ reference (threshold in register).
- BC training splits by trajectory; logs held-out loss; BC-only rollout on the eval suite.
- One BC dataset and one BC checkpoint per BC seed, shared by every BC-initialised condition with that seed.
- Cloning target: the open-loop reference action only (executed-action variant dropped, decision 7). Record the action clip ratio.

### WP6. Frozen evaluation suite and metrics (1 day)
- `eval_suite.json`: E0 clean, E1 hardware-only, E2 friction-only (sweep values plus 0.1 below the training minimum), E3 combined, T1–T3 terrains; fixed values from the register.
- Same 50 evaluation episode seeds for every policy; deterministic (mean) actions. Second pass with stochastic actions on the core four policies (tier 1) as a check.
- Terrains need separate Webots worlds, so the evaluator is launched once per world; non-terrain conditions run in `world.wbt`.
- Extra tests: push recovery (fixed magnitude, timing, direction), 30 s and 60 s episodes.
- Metrics in one module, each with a written definition: survival, fall (and time to first fall), forward distance, tracking error, mechanical power, cost of transport, foot slippage, stance slip distance, full contact ratio, contact transitions (debounced), stride length, gait frequency, duty factor, swing time, pause time, angular-velocity and orientation variance, cross-track deviation, heading error, completion rate.
- Raw per-step CSV (foot positions, contacts, body velocity, joint angles) and per-episode CSV saved for every evaluation.
- Reuse the slip and contact logic from `go1_eval_paper_metrics.py` where it matches the definitions.

### WP7. Launcher and parallel queue (0.5 day)
- `launch_run.sh`: `xvfb-run -a webots --batch --mode=fast --no-rendering --stdout --stderr <world>` with `GO1_RUN_ID` set.
- `queue.py`: reads a tier list, runs up to N Webots instances in parallel, one per run, restarts failed runs from checkpoint.
- Measure steps/s at 1, 2, 4 parallel instances before choosing N.

### WP8. Aggregation and figures (0.5 day)
- Episode → per-seed mean → mean, SD, 95% t-CI (n−1 df), per-seed values.
- Pairwise: Welch interval for differences; bootstrap over seeds for percentage gains; Holm if p-values are shown.
- Attribution: gain over clean, single-factor share, marginal contribution, sum-of-singles vs combined check.
- Representative sequences: median-distance episode per policy and condition, matched evaluation seed.

### WP9. Smoke tests (0.5 day, gates all training)
Follow HANDOVER §10 in order, plus: per-factor degradation check, resume check, eval on 5 episodes per condition, and steps/s compared with 150.5 / 129.0.

## 5. Training conditions to configure

All share `base.json`; each condition file only sets degradation switches (and `init`).

| Tier | Condition ids | Init | Seeds (3-day window) |
| --- | --- | --- | --- |
| 1 | `clean`, `combined` | BC and scratch | 3 |
| 2 | `hw_only` (T+L+N+B), `fric_only` (F) | BC | 3 |
| 3 | `T`, `L`, `N`, `B` | BC | 3 |
| 4 | `no_T`, `no_L`, `no_N`, `no_B` | BC | 3 |
| 5 | `exploit_duration`, `exploit_penalty` (duration 5M; penalty 0.16 power / 0.035 torque from the original run, OI-25; condition `exploit`) | BC | 1 |
| Later | `std_randomization` baseline; sweeps (latency to 80 ms, friction 0.2–0.6, roughness); reduced sensing; recurrent policy | BC | as time allows |

The standard-randomization baseline needs a definition first (which parameters are randomised independently, and over what ranges).

## 6. Schedule against the 3-day window

| When | Work |
| --- | --- |
| Day 0 (before the clock starts) | WP0–WP4, WP9 smoke tests 1–7. Decisions from section 2 and HANDOVER §13 |
| Day 1, morning | WP5 BC datasets for 3 seeds; WP6 evaluator; launch tier 1 |
| Day 1–2 | WP7 queue fills spare machines with tiers 2–4; WP8 aggregation built on early results |
| Day 3 | Evaluate all finished policies on the frozen suite; aggregate; update run log and GUIDELINE plan table |

Development (about 5–6 days of WP work if done serially) must be finished before the 72-hour compute window, or tier 1 will not finish. If it cannot be, run tier 1 only and mark everything else as not run.

## 7. Decisions (updated 2026-12-17)

| # | Item | Decision | Status |
| --- | --- | --- | --- |
| 1 | Observation | Keep the code's 34-D observation; the paper's 52-D description is corrected later | Decided |
| 2 | Latency handling | Interpolate between buffered observations (see 7.1). The paper's Methods must state that latency is modelled by interpolating stored observations, and name this as an approximation | Decided |
| 3 | Action delay | No. Latency delays observations only; stated as a limitation in the paper | Decided |
| 4 | E1 to E3 evaluation values | Values in 7.2 | Decided |
| 5 | Action mode at evaluation | Deterministic (mean action) for every policy and condition. Design choice matching deployment practice; literature is mixed (supporting: arXiv 2605.09595, Oregon State Go2 thesis, Truly PPO arXiv 1903.07940; against: arXiv 2608.24488, 2111.02202), all CHECK before citing. Stochastic evaluation of the core four policies as a robustness check (no extra training) | Decided |
| 6 | Machines | Own machine now; Colab CPU as extra capacity after a headless Webots test | Decided |
| 7 | Executed-action BC variant | Dropped. Cloning target is the open-loop reference action; record the clip ratio and state this in the paper (see 7.3) | Decided |

### 7.1 Latency: Webots step delay versus interpolation

The current code converts latency to whole simulation steps with `round(latency_ms / timestep)` and returns the observation from that many steps ago. If the timestep is the Webots default of 32 ms, then 15 to 16 ms becomes 0 steps and 17 to 40 ms becomes 1 step (32 ms). The sampled latency then has almost no effect beyond a fixed one-step delay.

Interpolation keeps the same buffer but blends the two stored observations around the exact delay. For 27 ms at 32 ms steps: 27/32 = 0.84, so the policy receives 0.16 x the current observation + 0.84 x the previous one. The delay seen by the policy varies continuously with the sample, at no extra simulation cost. It is an approximation (a blend of readings, not a reading taken 27 ms ago), which the paper states.

The alternative is a finer timestep (for example 8 ms, giving 2 to 5 steps of delay). It is more faithful but makes each control step cost several simulation steps, so training slows down.

### 7.2 Proposed frozen evaluation conditions

E0 to E3 are the evaluation conditions in GUIDELINE (Evaluation setup). Each uses fixed values instead of random ranges, so every policy is tested on identical settings.

| Condition | Torque scale | Latency | IMU noise std | IMU bias | Friction |
| --- | --- | --- | --- | --- | --- |
| E0 clean | 1.0 | 0 ms | 0 | 0 | nominal 0.8 |
| E1 hardware-only | 0.7 | 27.5 ms | 0.05 | magnitude 0.05, sign from the evaluation seed | nominal 0.8 |
| E2 friction-only | 1.0 | 0 ms | 0 | 0 | 0.6, 0.4, 0.2 and 0.1 (below training range) |
| E3 combined | 0.7 | 27.5 ms | 0.05 | as E1 | 0.4 |

Hardware values are the midpoints of the training ranges; 0.05 is the code's own value (rad, rad/s). Nominal friction 0.8 matches most world files. All are design choices and go into the register.

### 7.3 Executed-action BC variant

GUIDELINE proposed training a second BC policy on the action actually executed instead of the reference trot action, in case the two differ after a push. The code (`utils/pipelines/bc_pipeline.py`) stores `reference_action` and sends that same action to `env.step`, so the two are identical except where the environment clips it. The open-loop expert never corrects after a push, so the variant would learn almost the same thing. Proposed: drop it, record the clip ratio, and state in the paper that the cloning target is the open-loop reference action.

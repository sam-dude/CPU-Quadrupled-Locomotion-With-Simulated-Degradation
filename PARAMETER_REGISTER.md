# Parameter register

Every value used by the experiments, with where it comes from. All code sources refer to commit `2d3d251`. Created 2026-12-17 (WP0).

**Source types:** `code` = hard-coded in the repository; `config` = set in a stage JSON; `default` = env-var fallback in code, overridden by configs; `lib` = library default (resolved from the installed version, not from memory); `design` = chosen for this study, not measured; `paper` = taken from the manuscript, not yet in code.

**Status:** `frozen` = goes into `configs/base.json` as is; `open` = see the OPEN_ITEMS.md entry named; `superseded` = old value, kept for traceability.

No degradation value here is calibrated to real hardware. They are illustrative design choices.

## 1. Simulation and environment

| ID | Parameter | Value | Unit | Source | Type | Status |
| --- | --- | --- | --- | --- | --- | --- |
| ENV-01 | Webots version | R2027a for all runs (decided 2026-12-17, OI-23); world files still carry R2025a headers until re-saved in WP2 | – | decision | design | frozen |
| ENV-02 | `basicTimeStep` | 32 (Webots default, confirmed at runtime 2026-12-17; to be set explicitly in WP2) | ms | `worlds/*.wbt` (absent); read at runtime `utils/envs/go1_env.py:25` | default | frozen |
| ENV-03 | Control decimation | 1 (one action per sim step) | steps | `utils/envs/go1_env.py` step loop | code | open: OI-02 |
| ENV-04 | Observation size | 34 (q 12, dq 12, RPY 3, gyro 3, contacts 4) | – | `Go1Env.observation_space` | code | frozen (decision 1) |
| ENV-05 | Default pose (hip, thigh, calf) × 4 legs | 0.0, 0.8, −1.5 | rad | `utils/envs/go1_env.py:53` | code | frozen |
| ENV-06 | `action_scale` | 0.6 | rad | `utils/envs/go1_env.py:60` | code | frozen |
| ENV-07 | `RESIDUAL_MAX_RAD` (training) | 0.3 (code default 0.25) | rad | `configs/training/*/..._from_bc.json`; `go1_env.py:61` | config | frozen |
| ENV-08 | Residual action limit | `clip(RESIDUAL_MAX_RAD / action_scale, 0, 1)` = 0.5 | normalised | `go1_env.py:62` | code | frozen |
| ENV-09 | `max_joint_velocity` | 8.0 | rad/s | `go1_env.py:65` | code | frozen |
| ENV-10 | `MAX_EPISODE_STEPS` | 1000 | steps | `go1_env.py:85` | default | frozen |
| ENV-11 | `NO_PROGRESS_PATIENCE_STEPS` | 1500 | steps | `*_from_bc.json` | config | frozen |
| ENV-12 | `NO_PROGRESS_EPS_M` | 0.08 | m | `*_from_bc.json` | config | frozen |
| ENV-13 | `NO_PROGRESS_PENALTY` | 3.0 | reward | `*_from_bc.json` | config | frozen |
| ENV-14 | Velocity command (vx, vy, wz) | 0.8, 0.0, 0.0 | m/s, m/s, rad/s | `*_from_bc.json` | config | frozen |
| ENV-15 | `DIRECTION_COMMAND_MODE` | true | – | `*_from_bc.json` | config | frozen |
| ENV-16 | `REWARD_MODE` | advanced (code default; not set in `_from_bc` configs) | – | `go1_env.py:75` | default | frozen |
| ENV-17 | `USE_TARGET_GUIDANCE` | true | – | `go1_env.py:86` | default | frozen |
| ENV-18 | `TARGET_DISTANCE_M` | 5.0 | m | `go1_env.py:87` | default | frozen |
| ENV-19 | `TARGET_SUCCESS_RADIUS_M` | 0.35 | m | `go1_env.py:88` | default | frozen |
| ENV-20 | `TARGET_SUCCESS_BONUS` | 12.0 | reward | `go1_env.py:89` | default | frozen |
| ENV-21 | Speed target (reward and tracking metric) | 0.8 fixed (`SPEED_TARGET_START = SPEED_TARGET_END = 0.8`), equal to the command vx | m/s | design (OI-12); was 0.7 → 1.0 over 300 episodes, `go1_env.py:94-96` | design | frozen |
| ENV-22 | `CONTACT_SENSORS` | true | – | `*_from_bc.json` | config | frozen |
| ENV-23 | `CONTACT_SOURCE` | auto | – | `go1_env.py:164` | default | frozen |
| ENV-24 | `CONTACT_STALE_STEPS` | 120 | steps | `*_from_bc.json` | config | frozen |
| ENV-25 | `CONTACT_THRESHOLD` | 1e-5 | N (touch value) | `*_from_bc.json` | config | frozen |
| ENV-26 | `CONTACT_AUTO_TOUCH_GRACE_STEPS` | 40 | steps | `go1_env.py:168` | default | frozen |
| ENV-27 | `HEADING_FLIP` | false | – | `*_from_bc.json` | config | frozen |

## 2. Reward (`utils/rewards/go1_reward.py`, `advanced` mode)

Weights are frozen as in the code. Term definitions are in `docs/reward_design_notes.md`.

| ID | Parameter | Value | Line | Status |
| --- | --- | --- | --- | --- |
| RW-01 | base | 0.25 | 10 | frozen |
| RW-02 | alive_penalty | 0.01 | 11 | frozen |
| RW-03 | upright / height / pose | 1.2 / 0.6 / 0.6 | 12-14 | frozen |
| RW-04 | forward_scale / forward_clip_max | 1.5 / 1.5 | 16-17 | frozen |
| RW-05 | heading / yaw_rate | 0.3 / 0.05 | 19-20 | frozen |
| RW-06 | action_magnitude / action_smoothness / action_jerk | 0.03 / 0.03 / 0.015 | 21-23 | frozen |
| RW-07 | joint_velocity_delta / vertical_velocity | 2.5e-4 / 2.0 | 24-25 | frozen |
| RW-08 | feet_gait / joint_mirror / feet_air_time_variance | 0.5 / 0.05 / 2.5 | 27-29 | frozen |
| RW-09 | target_progress / speed_tracking | 8.0 / 0.8 | 30-31 | frozen |
| RW-10 | stride_amplitude / hind_engagement / foot_clearance | 0.35 / 0.4 / 0.45 | 32-34 | frozen |
| RW-11 | foot_slip / torque_effort / mechanical_power | 0.25 / 0.012 / 0.06 | 35-37 | frozen |
| RW-12 | speed_target / speed_tracking_sigma | 0.85 (overridden by ENV-21 in advanced mode, so unused) / 0.35 | 39-40 | frozen |
| RW-13 | target_progress_clip | 0.15 | 41 | frozen |
| RW-14 | stride_amplitude_scale | 2.0 | 42 | frozen |
| RW-15 | hind_engagement_target_ratio / sigma | 0.5 / 0.18 | 43-44 | frozen |
| RW-16 | clearance_target / clearance_sigma | 0.22 / 0.10 (m) | 45-46 | frozen |
| RW-17 | slip_velocity_scale | 4.5 | 47 | frozen |
| RW-18 | torque_scale / mechanical_power_scale | 12.0 / 20.0 | 48-49 | frozen |
| RW-19 | upright / height / pose exp scales | 4.0 / 35.0 / 2.5 | 51-53 | frozen |
| RW-20 | Env-level penalty weights (lateral 0.8, yaw 0.08, energy 0.012, slip 0.25, smoothness 0.03) | not used: `simple` mode only | `*_from_bc.json` | excluded from `base.json` (OI-13) |

## 3. Curriculum k_c

| ID | Parameter | Value | Source | Type | Status |
| --- | --- | --- | --- | --- | --- |
| KC-01 | k_c start | 0.25 | `*_from_bc.json` (`PENALTY_CURRICULUM_START`) | config | frozen |
| KC-02 | k_c end | 1.0 | `PENALTY_CURRICULUM_END` | config | frozen |
| KC-03 | k_c ramp length | 500 episodes, linear on episode count | `PENALTY_CURRICULUM_EPISODES`; `go1_env.py:381-393` | config | frozen |
| KC-04 | Terms scaled by k_c | action magnitude, smoothness, jerk, joint-velocity delta, vertical velocity, torque effort, mechanical power, foot clearance, feet gait, joint mirror, air-time variance, foot slip | `go1_reward.py:236-319` | code | frozen |
| KC-05 | Does k_c differ between clean and degraded? | No. Same factor, same terms; not tied to the degradation flag | `go1_env.py:748` | code | frozen (answers HANDOVER §13 item 2) |

## 4. Degradation model M_D (training ranges)

Since WP1: one switch per factor (`utils/envs/degradation.py`, conditions in `CONDITIONS`), drawn from the env's own `np.random.Generator` (trainers set it from the `env_randomisation` stream; `GO1_DEGRADATION_SEED` or `reset(seed)` otherwise). Fixed eval values in `EVAL_VALUES`. Latency is linearly interpolated between buffered steps.

| ID | Factor | Training range | Unit | Source | Type | Status |
| --- | --- | --- | --- | --- | --- | --- |
| DG-01 | Torque scale (`setAvailableTorque(max × s)`) | U(0.6, 0.8) | fraction of max torque | `degraded_policy_from_bc.json`; `go1_env.py:457-461` | config | frozen |
| DG-02 | Latency | U(15, 40), converted by `round(ms / timestep)` | ms | same; `go1_env.py:425` | config | open: OI-02 (interpolation decided) |
| DG-03 | IMU noise std, per step, on roll, pitch, yaw only (paper); gyro no longer perturbed | 0.05 | rad | `IMU_NOISE_STD` in `degraded_policy_from_bc.json`; code also perturbs gyro at `go1_env.py:625`, removed in WP1 | config | frozen |
| DG-04 | IMU bias, per episode, on roll, pitch, yaw only (paper) | U(−0.05, 0.05) | rad | `IMU_BIAS_RANGE` in same; code also biases gyro at `go1_env.py:432`, removed in WP1 | config | frozen |
| DG-05 | Friction | U(0.2, 1.0), applied at reset (paper). Current code writes to a field the floor `Solid` does not have, so it is never applied (OI-11); WP1 sets it on the `go1_foot`/`floor_mat` `ContactProperties` | Coulomb μ | same; `go1_env.py:598-616` | config | frozen (value); fix in WP1 |
| DG-06 | Latency applies to | observations only | – | `go1_env.py:439` | code | frozen (decision 3) |

## 5. Evaluation conditions (frozen, decision 4)

| ID | Condition | Torque | Latency | IMU noise std | IMU bias | Friction | Type | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EV-01 | E0 clean | 1.0 | 0 ms | 0 | 0 | nominal 0.8 | design | frozen |
| EV-02 | E1 hardware-only | 0.7 | 27.5 ms | 0.05 | magnitude 0.05, sign from eval seed | nominal | design | frozen |
| EV-03 | E2 friction-only | 1.0 | 0 ms | 0 | 0 | 0.6, 0.4, 0.2, 0.1 | design | frozen |
| EV-04 | E3 combined | 0.7 | 27.5 ms | 0.05 | as E1 | 0.4 | design | frozen |
| EV-05 | Episodes per condition | 20 (first 20 of the 50 seeds; was 50 until 2026-12-20, cut for the deadline, Bunmi; suite v3) | – | `go1_eval_paper_metrics.py:29` | code | frozen |
| EV-06 | Eval episode length | 10 s (paper), steps = round(10 000 / `basicTimeStep`) = 312; the original runs used 1000 steps (32 s). Briefly set to 1000 steps on 2026-12-19, reverted the same day (Bunmi: keep the paper's 10 s) | s | paper | frozen; see OI-21 |
| EV-10 | Long-episode tests | 30 s and 60 s, flat, clean, in `worlds/eval_flat.wbt` (100 m × 10 m floor since OI-34; the separate `eval_long.wbt` was dropped, suite v2) | s | GUIDELINE; Bunmi 2026-12-18 | design | frozen |
| EV-11 | Suite file | `configs/eval_suite.json` (suite_version 2, hash stored with every result); runner `utils/eval/suite.py`, controller `controllers/go1_eval`, launcher `scripts/run_eval.sh`, worlds `worlds/eval_{flat,laterite,debris,uneven}.wbt` (copies with controller `go1_eval`) | – | WP6 | design | frozen |
| EV-12 | Start state per episode | full world reset (`simulationReset`), start yaw U(±0.1 rad), joint offsets U(±0.05 rad) during settling; drawn from SeedSequence([episode seed, 6]). ±0.1 not ±0.3: floors are ±2.5 m wide. Order-independent (rerun alone: max diff 2.6e-11) | rad | Bunmi 2026-12-18 (OI-33) | design | frozen |
| EV-13 | Horizon | round(10 s / 32 ms) = 312 steps (9.98 s); no-progress termination off; ends only on a fall. Eval worlds are 100 m long (terrain floors lengthened and T3 heightfield mirrored on 2026-12-19; no effect at 10 s) | – | EV-06 | design | frozen |
| EV-14 | Push test | lateral 120 N on the trunk for 3 steps (96 ms, 11.5 N·s) at t = 3 s, sign from the episode seed, flat, clean; recovered = no fall within 2 s | – | Bunmi 2026-12-18 (OI-19) | design | frozen |
| EV-15 | Completion | no fall, forward ≥ 5 m along the start heading, \|final cross-track\| ≤ 0.5 m | – | Bunmi 2026-12-18 (OI-32) | design | frozen |
| EV-16 | Metric constants | contact debounce 2 steps; pause speed 0.1 m/s; slip = net displacement per step of the foot material at the contact points (OI-36, `suite.ContactSlip`), sliding threshold 0.05 m/s; CoT mass 13.1 kg, g 9.81, CoT only if forward ≥ 0.5 m. Definitions: `utils/eval/metrics.py` docstring; check `scripts/check_metrics.py` | – | WP6 | design | frozen |
| EV-17 | Stochastic pass | `GO1_EVAL_ACTIONS=stochastic`; torch seeded per episode from SeedSequence([episode seed, 7]) | – | EV-07 | design | frozen |
| EV-07 | Action mode | deterministic (mean); stochastic as check on core four | – | decision 5 | design | frozen |
| EV-08 | Old clean-eval friction override | 1.0 | μ | `go1_eval_paper_metrics.py:195-196` | code | superseded by EV-01 |
| EV-09 | Old degraded-eval override | training ranges resampled | – | `go1_eval_paper_metrics.py:209-221` | code | superseded by EV-02–04 |

## 6. Terrains (world files)

| ID | World | Friction (`go1_foot`↔`floor_mat`) | Other | Source | Type |
| --- | --- | --- | --- | --- | --- |
| TR-01 | `world.wbt` (training, E0–E3) | 0.8 nominal, set explicitly 2026-12-17 (was unset, Webots default); floor 100 m × 10 m since 2026-12-18 (was 25 × 5, OI-34), also `train`, `bc`, `smoke_resume`, `eval_flat` | – | `worlds/world.wbt:7-15` | design (paper: nominal 0.8) |
| TR-02 | `world_laterite.wbt` (T1) | 0.3; rolling friction 0.05 | – | `worlds/world_laterite.wbt` | design |
| TR-03 | `world_debris.wbt` (T2) | 0.5 | 25 fragments, 2–8 cm (paper) | `worlds/world_debris.wbt` | design; matches the paper's "moderate" friction; paper to state 0.5 |
| TR-04 | `world_uneven.wbt` (T3) | 0.8 | ±7 cm heightfield (paper) | `worlds/world_uneven.wbt` | design |
| TR-05 | `world_curb.wbt` | 0.9 | – | `worlds/world_curb.wbt:15` | design |
| TR-06 | `world_pothole.wbt`, `world_ng_composite.wbt` | 0.8 | – | world files, line 15 | design |

## 7. Expert trot (BC reference)

Values used are the collect controller's, which override the `bc_pipeline.py` defaults (shown in brackets).

| ID | Parameter | Value [pipeline default] | Unit | Source |
| --- | --- | --- | --- | --- |
| TT-01 | Trot frequency f | 2.2 [1.5] | Hz | `controllers/go1_collect_trajectory/go1_collect_trajectory.py:15` |
| TT-02 | Amplitude | 0.38 [0.4] | rad | `:16` |
| TT-03 | Hip swing scale | 0.08 [0.85] | – | `:17` |
| TT-04 | Thigh stride scale / direction | 1.25 / −1.0 [1.0 / −1.0] | – | `:18-19` |
| TT-05 | Lift on positive stride | False [True] | – | `:20` |
| TT-06 | Thigh extension scale | 0.75 [0.65] | – | `:21` |
| TT-07 | Calf lift scale | 1.30 [1.25] | – | `:22` |
| TT-08 | Left / right leg gain | 1.00 / 1.06 [1.0 / 1.0], clipped to [0.7, 1.3] | – | `:23-24`; `bc_pipeline.py:52` |
| TT-09 | Thigh / calf offsets q0, q1 | 0.8 / −1.5 | rad | `bc_pipeline.py:55,59` |
| TT-10 | Auto-select stride direction and lift phase | on (pipeline default, not overridden) | – | `bc_pipeline.py:124-125` |

## 8. BC data collection

| ID | Parameter | Value [pipeline default] | Unit | Source |
| --- | --- | --- | --- | --- |
| BD-01 | Recorded steps | 10 000, exactly (WP5; before, per-reset warm-ups shrank it) | steps | `configs/bc.json` collection.n_steps |
| BD-02 | Recording warm-up | 420 [200] | steps | `:25` |
| BD-03 | Per-reset warm-up | 120 | steps | `:26` |
| BD-04 | Skip initial episodes | 2 [0] | episodes | `:27` |
| BD-05 | Push start after | 600 [250] | steps | `:28` |
| BD-06 | Sanity forward check | 180 steps, min 0.03 m [160, 0.02] | steps, m | `:29-30` |
| BD-07 | Residual max during collection | 0.45 | rad | `:31` |
| BD-08 | Max episode steps during collection | 1400 | steps | `:32` |
| BD-09 | No-progress patience during collection | 1800 | steps | `:33` |
| BD-10 | Pushes enabled | yes | – | `:34` |
| BD-11 | Push interval / duration | 3.0 s / 2 steps | s, steps | `:35-36` |
| BD-12 | Push force | U(6, 12) [U(12, 24)] | N | `:37-38` |
| BD-13 | Push forward bias / lateral ratio | 1.00 / 0.00 [0.85 / 0.1] (forward-only) | – | `:39-40` |
| BD-14 | Push vertical force | 0 | N | `bc_pipeline.py:141` |
| BD-15 | Collection RNG seed | `bc_data` stream of the base seed (WP5; was 42) | – | `utils/experiment/bc.py`, `utils/experiment/seeding.py` |
| BD-16 | Saved per step | observation, reference action, executed action, push flag, push magnitude, time since push, episode id, step in episode, clip ratio | – | `bc_pipeline.py` (WP5) |
| BD-17 | Push body | root `Robot` node (has its own physics, OI-27); a 12 N 2-step push gives peak trunk velocity 0.03 m/s on a standing robot | – | `configs/bc.json`; `training_logs/bc_push_check_*.json` |
| BD-18 | Executed ≠ reference threshold | max abs over 12 joints > 1e-6 (normalised action units) | – | `configs/bc.json` collection.executed_diff_threshold |
| BD-19 | Recipe file | all BD-/TT-/BC- values used from WP5 on | – | `configs/bc.json` (hash in `bc_record.json`) |

## 9. BC training

| ID | Parameter | Value | Source | Type |
| --- | --- | --- | --- | --- |
| BC-01 | Epochs | 50 | `controllers/go1_train_bc/go1_train_bc.py:20` | code |
| BC-02 | Batch size | 64 | `:21` | code |
| BC-03 | Learning rate (Adam) | 1e-3 | `:22`; `bc_pipeline.py:525` | code |
| BC-04 | Loss | MSE on the policy distribution's mean action | `bc_pipeline.py:539-541` | code |
| BC-05 | Train / held-out split | by trajectory, 20 % of episodes held out (at least one); held-out loss every epoch | `configs/bc.json`; `bc_pipeline.split_by_trajectory` | design (WP5) |
| BC-08 | BC seed | `bc_training` stream: network init, split, minibatch order | `utils/experiment/bc.py` | design (WP5) |
| BC-06 | Network | same `PPO("MlpPolicy")` as PPO, `policy_kwargs` from `configs/base.json` (see PP-*) | `bc_pipeline.build_bc_policy_model` | code |
| BC-07 | Cloning target | open-loop reference action | decision 7 | design |

## 10. PPO

`PPO("MlpPolicy")` is constructed with no hyperparameter kwargs (`go1_train_ppo_base.py:73-79`); BC-initialised runs load the BC model and inherit the same defaults. Values resolved from the installed library on 2026-12-17: stable-baselines3 2.7.1, torch 2.8.0, gymnasium 1.1.1, numpy 2.0.2 (local Python; confirm the Webots controller Python uses the same, OI-15).

| ID | Parameter | Value | Type |
| --- | --- | --- | --- |
| PP-01 | learning_rate | 3e-4 (constant) | lib |
| PP-02 | n_steps | 2048 | lib |
| PP-03 | batch_size | 64 | lib |
| PP-04 | n_epochs | 10 | lib |
| PP-05 | gamma | 0.99 | lib |
| PP-06 | gae_lambda | 0.95 | lib |
| PP-07 | clip_range / clip_range_vf | 0.2 / None | lib |
| PP-08 | normalize_advantage | True | lib |
| PP-09 | ent_coef / vf_coef | 0.0 / 0.5 | lib |
| PP-10 | max_grad_norm | 0.5 | lib |
| PP-11 | use_sde / target_kl | False / None | lib |
| PP-12 | Network | separate pi and vf MLPs, 64-64, Tanh, ortho init | lib |
| PP-13 | log_std_init | 0.0 | lib |
| PP-14 | Observation normalisation | none (no VecNormalize) | code |
| PP-15 | Total steps per run | exactly 2 500 000 env steps; the last rollout is cut at 1440 steps, so the last update is at 2 498 560 (WP4) | `configs/base.json` |
| PP-16 | Checkpoint frequency | 20 480 steps (10 rollouts), resumable checkpoints; final at `runs/<id>/checkpoints/final` (WP4; was 5000) | `configs/base.json` |
| PP-17 | Device | cpu | code |
| PP-18 | Seed | base seed from the run id (1–3), named streams (WP3); PPO built with `seed=None` | `utils/experiment/trainer.py` | frozen |

## 11. Seeds and statistics

| ID | Parameter | Value | Type | Status |
| --- | --- | --- | --- | --- |
| SD-01 | Training seeds per condition (tiers 1–4) | 3 | design | frozen |
| SD-02 | Training seeds (tier 5) | 1 | design | frozen |
| SD-03 | Seed values | base seeds 1, 2, 3 (tiers 1–4), 1 (tier 5); `configs/seeds.json`. Streams per base seed: network_init, ppo_sampling, env_randomisation, bc_data, bc_training, evaluation (`utils/experiment/seeding.py`) | design | proposed (WP3), confirm before training |
| SD-04 | Evaluation episode seeds | 50, identical for every policy; `SeedSequence(20261218)`, listed in `configs/seeds.json` | design | proposed (WP3), confirm before training |
| ST-01 | Aggregation | episode → per-seed mean → mean, SD, 95 % t-CI (n−1 df) | design | frozen |
| ST-02 | Pairwise | Welch interval; bootstrap over seeds for % gains; Holm if p-values shown | design | frozen |

## 12. Software and pilot values

| ID | Parameter | Value | Source | Status |
| --- | --- | --- | --- | --- |
| SW-01 | Python | 3.10 on every machine (`.python-version`) | decision, OI-24 | frozen |
| SW-02 | Package versions | pinned in WP3; PP-01–PP-13 rechecked under 3.10 / SB3 2.7.1 by `scripts/check_trainer.py` (2026-12-18): equal | OI-15 | frozen |
| EX-01 | `exploit_penalty` | mechanical power 0.16 (standard 0.06, RW-11) and torque effort 0.035 (standard 0.012), the original run's values (`training_runs/run_deg_robust_r1_*`); set in `configs/conditions/exploit.json` → `GO1_REWARD_MECHANICAL_POWER`, `GO1_REWARD_TORQUE_EFFORT` | Bunmi 2026-12-19 (OI-25) | frozen |
| EX-02 | `exploit_duration` | 5 000 000 steps | paper (Fig. exploit caption); decided 2026-12-17 | frozen |

## 13. Throughput reference

| ID | Parameter | Value | Source |
| --- | --- | --- | --- |
| TP-01 | Reference steps/s | 150.5 and 129.0 | HANDOVER (smoke-test comparison) |

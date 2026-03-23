# Go1 Reward Design Notes (Paper-Ready Rationale)

## Problem observed

In run `run_ppo_from_bc_20260322_100823`, the policy converges to stable episodes (`episode_length_steps ~= 1001`) but with modest net progress per episode, indicating a **survival-dominant local optimum**. This is consistent with high posture stability and smoothness under weak incentive for decisive forward displacement.

## Why "converged" can still look unnatural

PPO can maximize expected return by balancing:

- strong posture and smoothness rewards,
- capped forward reward,
- low-risk motion that avoids termination,
  without discovering energetically larger strides.

This often yields short, frequent steps ("shuffle gait").

## Terms adopted from DeepRobotics gait shaping

From DeepRobotics Lite3 rough config (`rough_env_cfg.py`):

- `feet_gait` (diagonal synchrony),
- `joint_mirror` (diagonal symmetry penalty),
- `feet_air_time_variance` (rhythm consistency penalty).

The current Webots model has no explicit foot TouchSensor nodes, so contact-based terms are implemented with joint/kinematic proxies.

Update (March 22, 2026): foot `TouchSensor` devices were added to each foot in the active world and proto (`FL_foot_touch`, `FR_foot_touch`, `RL_foot_touch`, `RR_foot_touch`). The environment now uses **true contact signals** when available, and falls back to kinematic proxies otherwise.

### Why contact sensors should improve training

- Contact timings are a direct gait observable (stance/swing), reducing ambiguity in proxy-based phase estimates.
- Diagonal synchronization becomes physically grounded (contact agreement across FL+RR and FR+RL), which better matches trot objectives.
- Air-time variance is measured from true lift-off/touchdown events, making rhythm penalties more reliable across terrain/degradation settings.

## Added anti-shuffle terms and justification

### 0) Success termination and success bonus (critical)

- Definition: terminate episode as `success` when target distance is below a radius (`0.35 m`) and apply a terminal success bonus.
- Purpose: remove the incentive to continue low-risk shuffling until hard truncation.
- Justification: with no success termination, per-step posture reward can dominate and encourage long episodes even with modest displacement. Goal-conditioned locomotion is better shaped by explicit success events plus progress rewards.

### 1) Target progress reward

- Definition: reward proportional to reduction in target distance per step.
- Purpose: directly rewards **displacement efficiency**, not only instantaneous velocity.
- Justification: distance-to-goal shaping is potential-based in spirit and reduces local optima where the policy oscillates with low net translation.

### 2) Speed tracking reward

- Definition: Gaussian reward around desired forward speed (`v* = 0.85 m/s`).
- Purpose: discourages very low speed while avoiding unstable high-speed gaits.
- Justification: target-speed tracking is common in locomotion benchmarks and improves stride decisiveness while preserving controllability.

### 3) Stride amplitude reward

- Definition: reward on normalized calf-joint excursion from default pose.
- Purpose: penalizes under-reaching tiny steps and promotes larger leg swings.
- Justification: proxy for step length when contact sensing is unavailable; improves visual gait naturalness and traversal efficiency.

### 4) Hind-leg engagement reward

- Definition: reward a balanced rear-vs-front joint velocity ratio (Gaussian around 0.5).
- Purpose: prevent front-leg-dominant pulling where hind legs under-contribute.
- Justification: in quadruped trotting, propulsion should be distributed across diagonal pairs. A hind-engagement term regularizes limb contribution and improves whole-body coordination.

### 5) Per-step alive penalty (time pressure)

- Definition: small constant step penalty (`-0.01`) applied each environment step.
- Purpose: encourages faster goal completion and suppresses dithering behaviors.
- Justification: average-cost style shaping is standard when episode length otherwise becomes an unintended objective.

## Active reward equation

The active equation is implemented in `utils/rewards/go1_reward.py` and printed by training script when `PRINT_TRAINING_CONFIG=True`.

Conceptually:

`r = posture + forward + gait_quality + progress/speed/stride + hind_engagement - regularization_penalties - alive_penalty`

Where:

- posture: upright, base height, pose regularity,
- gait_quality: diagonal synchrony, mirror symmetry, air-time variance,
- progress/speed/stride: target progress, speed tracking, stride amplitude,
- hind_engagement: rear/front motion balance,
- regularization: heading/yaw, action magnitude/smoothness, joint-velocity jerk, vertical velocity.

## Reporting suggestion for the paper

For Methods, report each added term as:

- objective (what failure mode it addresses),
- mathematical form,
- coefficient,
- measurable proxy (especially where contact sensors are absent).

For Discussion, note that contact-based gait terms were approximated using kinematics in Webots, and propose explicit foot-contact sensing as future work.

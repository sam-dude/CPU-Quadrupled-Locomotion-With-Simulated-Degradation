from __future__ import annotations

import json
import time
from datetime import timezone
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from utils.callbacks.training_callbacks import TrainingMetricsCallback
from utils.envs.observation import OBS_DIM, OBS_LABELS, assert_observation
from utils.logging.progress_log import ProgressLogCallback, write_progress_event

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
TRAINING_RUNS_DIR = WORKSPACE_ROOT / "training_runs"


def get_trot_reference(
    t: float,
    frequency: float = 1.5,
    amplitude: float = 0.4,
    calf_lift_scale: float = 1.25,
    hip_swing_scale: float = 0.85,
    thigh_stride_scale: float = 1.0,
    thigh_stride_direction: float = -1.0,
    lift_on_positive_stride: bool = True,
    thigh_extension_scale: float = 0.65,
    left_leg_gain: float = 1.0,
    right_leg_gain: float = 1.0,
) -> np.ndarray:
    phase_fl_rr = 2 * np.pi * frequency * t
    phase_fr_rl = phase_fl_rr + np.pi

    # Forward-biased trot reference:
    # - Thigh stride drives fore-aft stepping on ground contact.
    # - Lift (unipolar) occurs during swing to avoid dragging.
    # - Hip swing is kept for robustness but mirrored across left/right legs
    #   to avoid cumulative lateral drift.
    hip_swing_amplitude = float(amplitude) * max(0.0, float(hip_swing_scale))
    thigh_stride_amplitude = float(amplitude) * max(0.0, float(thigh_stride_scale))
    extension_amplitude = float(amplitude)
    calf_extension_scale = max(0.0, float(calf_lift_scale))
    thigh_extension_scale = max(0.0, float(thigh_extension_scale))

    stride_direction = 1.0 if float(thigh_stride_direction) >= 0.0 else -1.0

    def leg_targets(phase: float, hip_side_sign: float, leg_gain: float) -> tuple[float, float, float]:
        stride = stride_direction * np.sin(phase)
        lift_phase_value = stride if lift_on_positive_stride else -stride
        lift = max(0.0, lift_phase_value)
        gain = float(np.clip(leg_gain, 0.7, 1.3))

        hip = gain * hip_side_sign * hip_swing_amplitude * stride
        thigh = 0.8 + gain * (
            thigh_stride_amplitude * stride
            + thigh_extension_scale * extension_amplitude * lift
        )
        calf = -1.5 - gain * (calf_extension_scale * extension_amplitude * lift)
        return hip, thigh, calf

    fl_hip, fl_thigh, fl_calf = leg_targets(phase_fl_rr, hip_side_sign=+1.0, leg_gain=left_leg_gain)
    fr_hip, fr_thigh, fr_calf = leg_targets(phase_fr_rl, hip_side_sign=-1.0, leg_gain=right_leg_gain)
    rl_hip, rl_thigh, rl_calf = leg_targets(phase_fr_rl, hip_side_sign=+1.0, leg_gain=left_leg_gain)
    rr_hip, rr_thigh, rr_calf = leg_targets(phase_fl_rr, hip_side_sign=-1.0, leg_gain=right_leg_gain)

    return np.array([
        fl_hip, fl_thigh, fl_calf,
        fr_hip, fr_thigh, fr_calf,
        rl_hip, rl_thigh, rl_calf,
        rr_hip, rr_thigh, rr_calf,
    ], dtype=np.float64)


GO1_THIGH_LENGTH_M = 0.213  # world files and Unitree go1.urdf
GO1_CALF_LENGTH_M = 0.213
GO1_STAND_POSE = (0.0, 0.8, -1.5)  # hip, thigh, calf (rad), Go1Env.default_pose


def go1_leg_fk(thigh: float, calf: float) -> tuple[float, float]:
    """Foot (x forward, z up) relative to the thigh joint, sagittal plane. Both joints turn
    about +y, so a positive thigh angle swings the foot backwards."""
    l1, l2 = GO1_THIGH_LENGTH_M, GO1_CALF_LENGTH_M
    return (-l1 * np.sin(thigh) - l2 * np.sin(thigh + calf), -l1 * np.cos(thigh) - l2 * np.cos(thigh + calf))


def go1_leg_ik(x: float, z: float) -> tuple[float, float]:
    """Inverse of go1_leg_fk with the knee bent backwards (calf < 0). Equal link lengths."""
    l = GO1_THIGH_LENGTH_M
    c = np.clip((x * x + z * z - 2 * l * l) / (2 * l * l), -1.0, 1.0)
    calf = -float(np.arccos(c))
    return float(np.arctan2(-x, -z) - calf / 2.0), calf


def get_unitree_trot_reference(
    t: float,
    period_s: float = 0.45,
    stance_ratio: float = 0.5,
    phase_bias: tuple = (0.0, 0.5, 0.5, 0.0),
    swing_height_m: float = 0.08,
    step_length_m: float = 0.18,
    turn: float = 0.0,
) -> np.ndarray:
    """Foot-space trot after Unitree's unitree_guide (WaveGenerator(0.45, 0.5, (0, 0.5, 0.5, 0)),
    _gaitHeight 0.08, cycloid swing), open loop and without its balance feedback.

    phase_bias is in this repo's leg order FL, FR, RL, RR (diagonal pairs FL+RR, FR+RL).
    Each foot moves about its standing position (GO1_STAND_POSE): in stance it sweeps
    backwards by step_length_m on the ground; in swing it returns on a cycloid with peak
    height swing_height_m. Hip abduction stays at 0. Returns 12 joint angles (rad).

    turn in [-1, 1] steers by differential stride: left legs step (1 - turn) x step_length_m,
    right legs (1 + turn) x; turn > 0 turns left (counter-clockwise). See heading_turn().
    """
    x0, z0 = go1_leg_fk(GO1_STAND_POSE[1], GO1_STAND_POSE[2])
    out = []
    for leg, bias in enumerate(phase_bias):
        side = 1.0 if leg in (0, 2) else -1.0  # FL, RL left; FR, RR right
        L = float(step_length_m) * (1.0 - side * float(turn))
        phase = (t / period_s + bias) % 1.0
        if phase < stance_ratio:
            s = phase / stance_ratio
            x, z = x0 + L / 2 - L * s, z0
        else:
            s = (phase - stance_ratio) / (1.0 - stance_ratio)
            x = x0 - L / 2 + L * (s - np.sin(2 * np.pi * s) / (2 * np.pi))
            z = z0 + swing_height_m * (1 - np.cos(2 * np.pi * s)) / 2
        thigh, calf = go1_leg_ik(x, z)
        out += [GO1_STAND_POSE[0], thigh, calf]
    return np.array(out, dtype=np.float64)


def heading_turn(yaw_error: float, yaw_rate: float, kp: float = 1.0, kd: float = 0.0,
                 max_turn: float = 0.5) -> float:
    """Heading hold for the expert (WP5, OI-30): yaw_error = yaw - start yaw (wrapped to
    [-pi, pi]), yaw_rate from the gyro. Returns the differential-stride turn command."""
    e = float(np.arctan2(np.sin(yaw_error), np.cos(yaw_error)))
    return float(np.clip(-kp * e - kd * float(yaw_rate), -max_turn, max_turn))


def to_normalized_action(env, target_joint_angles: np.ndarray) -> np.ndarray:
    normalized = (target_joint_angles - env.default_pose_array) / env.action_scale
    return np.clip(normalized, env.action_space.low, env.action_space.high)


def create_run_dir(prefix: str) -> Path:
    run_name = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S")
    run_dir = TRAINING_RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def find_artifact(run_folder_name: str | None, artifact_name: str, run_prefix: str) -> Path:
    if run_folder_name:
        artifact = TRAINING_RUNS_DIR / run_folder_name / artifact_name
        if not artifact.exists():
            raise FileNotFoundError(f"Artifact not found: {artifact}")
        return artifact

    candidates = sorted(
        TRAINING_RUNS_DIR.glob(f"{run_prefix}_*/{artifact_name}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"No artifact found for prefix '{run_prefix}' and file '{artifact_name}'."
        )
    return candidates[0]


def collect_reference_trajectory(
    env,
    output_path: Path,
    n_steps: int = 10_000,
    frequency: float = 1.5,
    amplitude: float = 0.4,
    calf_lift_scale: float = 1.25,
    hip_swing_scale: float = 0.85,
    thigh_stride_scale: float = 1.0,
    thigh_stride_direction: float = -1.0,
    lift_on_positive_stride: bool = True,
    thigh_extension_scale: float = 0.65,
    left_leg_gain: float = 1.0,
    right_leg_gain: float = 1.0,
    auto_select_stride_direction: bool = True,
    auto_select_lift_phase: bool = True,
    direction_probe_steps: int = 220,
    probe_heading_penalty_weight: float = 0.35,
    probe_lateral_penalty_weight: float = 0.15,
    probe_clearance_reward_weight: float = 0.10,
    recording_warmup_steps: int = 200,
    per_reset_warmup_steps: int = 120,
    skip_initial_episodes: int = 0,
    push_start_after_steps: int = 250,
    sanity_forward_check_steps: int = 160,
    sanity_min_forward_m: float = 0.02,
    auto_recover_direction_on_negative_sanity: bool = True,
    enable_random_pushes: bool = True,
    push_interval_seconds: float = 3.0,
    push_duration_steps: int = 2,
    push_force_min_n: float = 12.0,
    push_force_max_n: float = 24.0,
    push_forward_bias: float = 0.85,
    push_lateral_ratio: float = 0.1,
    balance_lateral_pushes: bool = True,
    push_vertical_force_n: float = 0.0,
    rng_seed: int | None = 42,
    rng: np.random.Generator | None = None,
    push_target: str = "robot",
    executed_diff_threshold: float = 1e-6,
    expert: str = "joint_sine",
    unitree_foot: dict | None = None,
    heading_correction: dict | None = None,
    disturbance: dict | None = None,
) -> Path:
    """rng (WP5: the bc_data stream) replaces rng_seed when given. push_target: "robot" (root
    Robot node, which has its own physics, OI-27; the original behaviour) or "trunk"."""
    observations = []
    actions = []
    dt = env.timestep / 1000.0
    rng = rng if rng is not None else np.random.default_rng(rng_seed)
    # Expert (WP5): "joint_sine" = the original joint-space trot (get_trot_reference, with the
    # stride-direction probe); "unitree_foot" = get_unitree_trot_reference (no probe needed).
    if expert == "unitree_foot":
        unitree_params = dict(unitree_foot or {})
        auto_select_stride_direction = auto_select_lift_phase = False

        def _pose(t_value, **_ignored):
            return get_unitree_trot_reference(t_value, turn=steer["turn"], **unitree_params)
    elif expert == "joint_sine":
        _pose = get_trot_reference
    else:
        raise ValueError(f"unknown expert {expert!r}")
    episode_outcomes: list[dict] = []
    # Heading hold (unitree_foot only): turn command from the clean observation's yaw and gyro.
    hc = dict(heading_correction or {})
    hc_on = expert == "unitree_foot" and bool(hc.pop("enabled", False))
    steer = {"turn": 0.0}
    yaw_errors: list[float] = []

    # Disturbance (WP5, BC improvement): smoothed noise on the executed command only; the label
    # stays the expert's clean action, so the data contains the expert's corrections.
    # Ornstein-Uhlenbeck: n <- a*n + sqrt(1-a^2)*std*N(0,1), a = exp(-dt/tau), per episode.
    dist = dict(disturbance or {})
    dist_on = bool(dist.get("enabled", False))
    turn_std = float(dist.get("turn_noise_std", 0.0)) if expert == "unitree_foot" else 0.0
    act_std = float(dist.get("action_noise_std", 0.0))
    ou_a = float(np.exp(-dt / max(float(dist.get("tau_s", 0.5)), 1e-6)))
    noise_rng = np.random.default_rng(rng.integers(2**63)) if dist_on else None
    noise = {"turn": 0.0, "act": np.zeros(12)}

    def _step_noise() -> None:
        b = np.sqrt(1.0 - ou_a ** 2)
        noise["turn"] = ou_a * noise["turn"] + b * turn_std * float(noise_rng.standard_normal())
        noise["act"] = ou_a * noise["act"] + b * act_std * noise_rng.standard_normal(12)

    def _update_steer(observation) -> None:
        if not hc_on:
            return
        err = float(observation[OBS_LABELS.index("yaw")]) - float(getattr(env, "initial_yaw", 0.0))
        steer["turn"] = heading_turn(err, float(observation[OBS_LABELS.index("gyro_z")]), **hc)
        yaw_errors.append(abs(float(np.arctan2(np.sin(err), np.cos(err)))))

    def _trunk_xy():
        node = getattr(env, "trunk_node", None)
        return None if node is None else np.array(node.getPosition()[:2], dtype=np.float64)

    def _trunk_progress(start_xy):
        """Trunk displacement along / across the episode's start heading (independent of the
        Robot node's position, OI-31)."""
        now, heading = _trunk_xy(), getattr(env, "initial_heading", None)
        if now is None or start_xy is None or heading is None:
            return None, None
        d = now - start_xy
        return float(d @ heading), float(heading[0] * d[1] - heading[1] * d[0])

    def _phase_aligned_start_time(direction_value: float, lift_on_positive_value: bool) -> float:
        if expert == "unitree_foot":
            return 0.0
        # Choose a reset phase that starts in a stance-like forward-driving segment
        # to avoid backward transients at episode boundaries.
        stride_direction_local = 1.0 if float(direction_value) >= 0.0 else -1.0
        desired_stride_sign = -1.0 if bool(lift_on_positive_value) else 1.0
        sin_target = float(np.clip(desired_stride_sign / stride_direction_local, -1.0, 1.0))
        phase = 0.5 * np.pi if sin_target >= 0.0 else 1.5 * np.pi
        return float(phase / (2.0 * np.pi * max(float(frequency), 1e-6)))

    def _probe_stride_direction(direction_value: float, lift_on_positive_value: bool) -> tuple[float, float, float, float, float]:
        probe_obs, _ = env.reset()
        probe_t = _phase_aligned_start_time(direction_value, lift_on_positive_value)
        probe_distance = 0.0
        heading_error_abs_sum = 0.0
        lateral_velocity_abs_sum = 0.0
        clearance_reward_sum = 0.0
        measured_steps = 0
        max_steps = int(max(40, direction_probe_steps))
        for _ in range(max_steps):
            probe_pose = _pose(
                probe_t,
                frequency=frequency,
                amplitude=amplitude,
                calf_lift_scale=calf_lift_scale,
                hip_swing_scale=hip_swing_scale,
                thigh_stride_scale=thigh_stride_scale,
                thigh_stride_direction=direction_value,
                lift_on_positive_stride=lift_on_positive_value,
                thigh_extension_scale=thigh_extension_scale,
                left_leg_gain=left_leg_gain,
                right_leg_gain=right_leg_gain,
            )
            probe_action = to_normalized_action(env, probe_pose)
            probe_obs, _, probe_terminated, probe_truncated, probe_info = env.step(probe_action)
            probe_t += dt
            probe_distance = float(probe_info.get("forward_distance", probe_distance))
            heading_error_abs_sum += abs(float(probe_info.get("heading_error", 0.0)))
            lateral_velocity_abs_sum += abs(float(probe_info.get("lateral_velocity_command_axis", 0.0)))
            clearance_reward_sum += float(probe_info.get("foot_clearance_reward", 0.0))
            measured_steps += 1
            if probe_terminated or probe_truncated:
                break
        avg_heading_error_abs = heading_error_abs_sum / max(1, measured_steps)
        avg_lateral_velocity_abs = lateral_velocity_abs_sum / max(1, measured_steps)
        avg_clearance_reward = clearance_reward_sum / max(1, measured_steps)
        probe_score = (
            probe_distance
            - probe_heading_penalty_weight * avg_heading_error_abs
            - probe_lateral_penalty_weight * avg_lateral_velocity_abs
            + probe_clearance_reward_weight * avg_clearance_reward
        )
        return (
            probe_score,
            probe_distance,
            avg_heading_error_abs,
            avg_lateral_velocity_abs,
            avg_clearance_reward,
        )

    probe_results: list[tuple[float, bool, float, float, float, float, float]] = []
    if auto_select_stride_direction or auto_select_lift_phase:
        candidate_pairs = [(-1.0, True), (+1.0, True), (-1.0, False), (+1.0, False)]
        if not auto_select_stride_direction:
            candidate_pairs = [(thigh_stride_direction, True), (thigh_stride_direction, False)]
        elif not auto_select_lift_phase:
            candidate_pairs = [(-1.0, lift_on_positive_stride), (+1.0, lift_on_positive_stride)]

        best_score = -np.inf
        best_direction = thigh_stride_direction
        best_lift_on_positive = lift_on_positive_stride
        probe_results = []

        for cand_direction, cand_lift_on_positive in candidate_pairs:
            (
                cand_score,
                cand_forward_distance,
                cand_heading_error_abs,
                cand_lateral_velocity_abs,
                cand_clearance_reward,
            ) = _probe_stride_direction(cand_direction, cand_lift_on_positive)
            probe_results.append(
                (
                    cand_direction,
                    cand_lift_on_positive,
                    cand_score,
                    cand_forward_distance,
                    cand_heading_error_abs,
                    cand_lateral_velocity_abs,
                    cand_clearance_reward,
                )
            )
            if cand_score > best_score:
                best_score = cand_score
                best_direction = cand_direction
                best_lift_on_positive = cand_lift_on_positive

        thigh_stride_direction = best_direction
        lift_on_positive_stride = best_lift_on_positive

        probe_result_text = " ".join(
            [
                (
                    f"d={cand_direction:+.1f}/lift_pos={int(cand_lift_on_positive)}"
                    f":score={cand_score:.4f},fwd={cand_forward_distance:.4f},"
                    f"head={cand_heading_error_abs:.3f},lat={cand_lateral_velocity_abs:.3f},"
                    f"clr={cand_clearance_reward:.3f}"
                )
                for (
                    cand_direction,
                    cand_lift_on_positive,
                    cand_score,
                    cand_forward_distance,
                    cand_heading_error_abs,
                    cand_lateral_velocity_abs,
                    cand_clearance_reward,
                ) in probe_results
            ]
        )
        print(
            "[Trajectory] Direction probe | "
            f"{probe_result_text} "
            f"selected=d{thigh_stride_direction:+.1f}/lift_pos={int(lift_on_positive_stride)}"
        )
        best_forward_distance = max(
            [entry[3] for entry in probe_results],
            default=0.0,
        )
        if best_forward_distance <= 0.0:
            print(
                "[Trajectory] Warning: all probe candidates show non-positive forward progress. "
                "Consider increasing TROT_THIGH_STRIDE_SCALE or reducing TROT_HIP_SWING_SCALE."
            )

    def _sanity_forward_distance(direction_value: float, lift_on_positive_value: bool) -> float:
        sanity_obs, _ = env.reset()
        sanity_t = _phase_aligned_start_time(direction_value, lift_on_positive_value)
        sanity_forward_distance = 0.0
        max_steps = int(max(40, sanity_forward_check_steps))
        for _ in range(max_steps):
            sanity_pose = _pose(
                sanity_t,
                frequency=frequency,
                amplitude=amplitude,
                calf_lift_scale=calf_lift_scale,
                hip_swing_scale=hip_swing_scale,
                thigh_stride_scale=thigh_stride_scale,
                thigh_stride_direction=direction_value,
                lift_on_positive_stride=lift_on_positive_value,
                thigh_extension_scale=thigh_extension_scale,
                left_leg_gain=left_leg_gain,
                right_leg_gain=right_leg_gain,
            )
            sanity_action = to_normalized_action(env, sanity_pose)
            sanity_obs, _, sanity_terminated, sanity_truncated, sanity_info = env.step(sanity_action)
            sanity_t += dt
            sanity_forward_distance = float(
                sanity_info.get("forward_distance", sanity_forward_distance)
            )
            if sanity_terminated or sanity_truncated:
                break
        return sanity_forward_distance

    sanity_forward_distance = _sanity_forward_distance(
        thigh_stride_direction,
        lift_on_positive_stride,
    )
    if (
        auto_recover_direction_on_negative_sanity
        and sanity_forward_distance < float(sanity_min_forward_m)
        and probe_results
    ):
        best_by_forward = max(probe_results, key=lambda item: item[3])
        recovered_direction = float(best_by_forward[0])
        recovered_lift_pos = bool(best_by_forward[1])
        recovered_forward = float(best_by_forward[3])
        if recovered_forward > sanity_forward_distance:
            thigh_stride_direction = recovered_direction
            lift_on_positive_stride = recovered_lift_pos
            sanity_forward_distance = _sanity_forward_distance(
                thigh_stride_direction,
                lift_on_positive_stride,
            )

    print(
        "[Trajectory] Sanity check | "
        f"forward_m={sanity_forward_distance:.4f} "
        f"selected=d{thigh_stride_direction:+.1f}/lift_pos={int(lift_on_positive_stride)}"
    )
    if sanity_forward_distance < float(sanity_min_forward_m):
        print(
            "[Trajectory] Warning: sanity forward distance is low/non-positive. "
            "The first collected steps may still contain weak or backward motion."
        )

    obs, _ = env.reset()
    trunk_start = _trunk_xy()
    t = _phase_aligned_start_time(thigh_stride_direction, lift_on_positive_stride)
    steps_since_reset = 0
    completed_episodes = 0

    # Push body (WP5): configurable. Both bodies transmit the push (training_logs/bc_push_check_*.json).
    push_node = None
    if push_target == "trunk":
        push_node = getattr(env, "trunk_node", None)
    if push_node is None and push_target in ("trunk", "robot"):
        push_node = getattr(env, "robot_node", None)
    push_target_used = "none" if push_node is None else (
        "trunk" if push_node is getattr(env, "trunk_node", None) else "robot")
    push_enabled = bool(enable_random_pushes and push_node is not None and callable(getattr(push_node, "addForce", None)))
    interval_steps = int(max(1, round(push_interval_seconds / max(dt, 1e-6))))
    jitter_steps = max(1, int(round(0.35 * interval_steps)))
    next_push_step = interval_steps
    active_push_steps = 0
    current_push = np.zeros(3, dtype=np.float64)
    push_events = 0
    push_steps_applied = 0
    lateral_impulse_accumulator = 0.0
    last_push_start_t: float | None = None  # episode time of the latest push start; None = none this episode
    episode_time = 0.0

    # Per recorded step (WP5).
    executed_actions, push_flags, push_magnitudes, time_since_push = [], [], [], []
    episode_ids, step_in_episode, clip_ratios = [], [], []

    if enable_random_pushes and not push_enabled:
        print(f"[Trajectory] Random pushes requested but unavailable (target {push_target}).")

    # Run until exactly n_steps are recorded (WP5; before, the loop stopped after n_steps +
    # warm-up loop steps, so per-reset warm-ups shrank the dataset). Cap against a stuck env.
    rollout_steps = int(10 * (n_steps + max(0, int(recording_warmup_steps))))
    for step_idx in range(rollout_steps):
        _update_steer(obs)
        reference_pose = _pose(
            t,
            frequency=frequency,
            amplitude=amplitude,
            calf_lift_scale=calf_lift_scale,
            hip_swing_scale=hip_swing_scale,
            thigh_stride_scale=thigh_stride_scale,
            thigh_stride_direction=thigh_stride_direction,
            lift_on_positive_stride=lift_on_positive_stride,
            thigh_extension_scale=thigh_extension_scale,
            left_leg_gain=left_leg_gain,
            right_leg_gain=right_leg_gain,
        )
        reference_action = to_normalized_action(env, reference_pose)
        command = reference_action
        if dist_on:
            _step_noise()
            if turn_std > 0.0:
                command = to_normalized_action(env, get_unitree_trot_reference(
                    t, turn=float(np.clip(steer["turn"] + noise["turn"], -1.0, 1.0)), **unitree_params))
            command = np.clip(command + noise["act"], env.action_space.low, env.action_space.high)

        pushed_now = 0.0
        if (
            push_enabled
            and completed_episodes >= int(max(0, skip_initial_episodes))
            and step_idx >= int(max(0, push_start_after_steps))
            and steps_since_reset >= int(max(0, per_reset_warmup_steps))
        ):
            if active_push_steps <= 0 and step_idx >= next_push_step:
                magnitude = float(rng.uniform(push_force_min_n, push_force_max_n))
                lateral_ratio = float(np.clip(push_lateral_ratio, 0.0, 0.49))
                forward_bias = float(np.clip(push_forward_bias, 0.0, 1.0))

                forward_sign = 1.0 if float(rng.random()) < forward_bias else -1.0
                if balance_lateral_pushes and abs(lateral_impulse_accumulator) > 1e-9:
                    lateral_sign = -float(np.sign(lateral_impulse_accumulator))
                else:
                    lateral_sign = float(rng.choice(np.array([-1.0, 1.0], dtype=np.float64)))

                forward_force = forward_sign * magnitude * (1.0 - lateral_ratio)
                lateral_force = lateral_sign * magnitude * lateral_ratio
                current_push = np.array(
                    [forward_force, lateral_force, float(push_vertical_force_n)],
                    dtype=np.float64,
                )
                active_push_steps = int(max(1, push_duration_steps))
                push_events += 1
                last_push_start_t = episode_time

                interval_jitter = int(rng.integers(-jitter_steps, jitter_steps + 1))
                next_push_step = step_idx + int(max(1, interval_steps + interval_jitter))

            if active_push_steps > 0:
                try:
                    push_node.addForce(current_push.tolist(), False)
                    push_steps_applied += 1
                    lateral_impulse_accumulator += float(current_push[1])
                    pushed_now = float(np.linalg.norm(current_push))
                except Exception:
                    push_enabled = False
                active_push_steps -= 1

        recording = (
            step_idx >= int(max(0, recording_warmup_steps))
            and completed_episodes >= int(max(0, skip_initial_episodes))
            and steps_since_reset >= int(max(0, per_reset_warmup_steps))
        )
        if recording:
            observations.append(obs)
            actions.append(reference_action)
            push_flags.append(int(pushed_now > 0.0))
            push_magnitudes.append(pushed_now)
            time_since_push.append(-1.0 if last_push_start_t is None else episode_time - last_push_start_t)
            episode_ids.append(completed_episodes)
            step_in_episode.append(steps_since_reset)

        obs, _, terminated, truncated, info = env.step(command)
        t += dt
        episode_time += dt

        if recording:
            executed = info.get("executed_action")
            executed_actions.append(reference_action if executed is None else np.asarray(executed, dtype=np.float64))
            clip_ratios.append(float(info.get("action_clip_ratio", 0.0)))

        if terminated or truncated:
            fwd_t, lat_t = _trunk_progress(trunk_start)
            episode_outcomes.append({
                "steps": steps_since_reset + 1,
                "forward_distance_m": float(info.get("forward_distance", 0.0)),
                "trunk_forward_m": fwd_t,
                "trunk_lateral_m": lat_t,
                "reason": str(info.get("termination_reason", "")),
            })
            completed_episodes += 1
            obs, _ = env.reset()
            steer["turn"] = 0.0
            noise["turn"], noise["act"] = 0.0, np.zeros(12)
            trunk_start = _trunk_xy()
            t = _phase_aligned_start_time(thigh_stride_direction, lift_on_positive_stride)
            steps_since_reset = 0
            episode_time = 0.0
            last_push_start_t = None
        else:
            steps_since_reset += 1

        if len(observations) >= int(n_steps):
            break

    if len(observations) < int(n_steps):
        raise RuntimeError(f"recorded {len(observations)} of {n_steps} steps in {rollout_steps} loop steps")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    observations_arr = np.array(observations, dtype=np.float32)
    assert_observation(observations_arr, "BC dataset observations")
    actions_arr = np.array(actions, dtype=np.float32)
    executed_arr = np.array(executed_actions, dtype=np.float32)
    push_flag_arr = np.array(push_flags, dtype=np.int8)
    clip_arr = np.array(clip_ratios, dtype=np.float32)
    summary = executed_vs_reference_summary(actions_arr, executed_arr, push_flag_arr, executed_diff_threshold)
    summary.update({
        "samples": int(len(observations_arr)),
        "episodes": int(len(np.unique(episode_ids))) if episode_ids else 0,
        "mean_action_clip_ratio": float(clip_arr.mean()) if len(clip_arr) else 0.0,
        "max_action_clip_ratio": float(clip_arr.max()) if len(clip_arr) else 0.0,
        "share_steps_clipped": float(np.mean(clip_arr > 0.0)) if len(clip_arr) else 0.0,
        "push_target": push_target_used,
        "push_events": int(push_events),
        "push_steps_applied": int(push_steps_applied),
        "selected_stride_direction": float(thigh_stride_direction),
        "selected_lift_on_positive_stride": bool(lift_on_positive_stride),
        "sanity_forward_distance_m": float(sanity_forward_distance),
        "expert": expert,
        "expert_episodes": len(episode_outcomes),
        "expert_outcomes": {r: sum(e["reason"] == r for e in episode_outcomes)
                            for r in sorted({e["reason"] for e in episode_outcomes})},
        "expert_mean_speed_m_s": float(np.mean([e["forward_distance_m"] / (e["steps"] * dt) for e in episode_outcomes]))
        if episode_outcomes else None,
        "expert_episode_outcomes": episode_outcomes,
        "heading_correction": ({**hc, "enabled": True} if hc_on else {"enabled": False}),
        "mean_abs_yaw_error_rad": float(np.mean(yaw_errors)) if yaw_errors else None,
        "disturbance": ({"enabled": True, "turn_noise_std": turn_std, "action_noise_std": act_std,
                         "tau_s": float(dist.get("tau_s", 0.5))} if dist_on else {"enabled": False}),
    })
    np.savez(
        output_path,
        observations=observations_arr,
        obs_labels=np.array(OBS_LABELS),
        actions=actions_arr,
        executed_actions=executed_arr,
        push_flag=push_flag_arr,
        push_magnitude_n=np.array(push_magnitudes, dtype=np.float32),
        time_since_push_s=np.array(time_since_push, dtype=np.float32),
        episode_id=np.array(episode_ids, dtype=np.int32),
        step_in_episode=np.array(step_in_episode, dtype=np.int32),
        action_clip_ratio=clip_arr,
        frequency_hz=np.array([frequency], dtype=np.float32),
        amplitude=np.array([amplitude], dtype=np.float32),
        calf_lift_scale=np.array([calf_lift_scale], dtype=np.float32),
        hip_swing_scale=np.array([hip_swing_scale], dtype=np.float32),
        thigh_stride_scale=np.array([thigh_stride_scale], dtype=np.float32),
        thigh_stride_direction=np.array([thigh_stride_direction], dtype=np.float32),
        lift_on_positive_stride=np.array([int(lift_on_positive_stride)], dtype=np.int32),
        thigh_extension_scale=np.array([thigh_extension_scale], dtype=np.float32),
        left_leg_gain=np.array([left_leg_gain], dtype=np.float32),
        right_leg_gain=np.array([right_leg_gain], dtype=np.float32),
        mean_action_clip_ratio=np.array([summary["mean_action_clip_ratio"]], dtype=np.float32),
        max_action_clip_ratio=np.array([summary["max_action_clip_ratio"]], dtype=np.float32),
        recording_warmup_steps=np.array([recording_warmup_steps], dtype=np.int32),
        per_reset_warmup_steps=np.array([per_reset_warmup_steps], dtype=np.int32),
        skip_initial_episodes=np.array([skip_initial_episodes], dtype=np.int32),
        push_start_after_steps=np.array([push_start_after_steps], dtype=np.int32),
        sanity_forward_check_steps=np.array([sanity_forward_check_steps], dtype=np.int32),
        sanity_forward_distance_m=np.array([sanity_forward_distance], dtype=np.float32),
        reset_phase_aligned=np.array([1], dtype=np.int32),
        random_pushes_enabled=np.array([int(push_enabled)], dtype=np.int32),
        random_push_target=np.array([push_target_used]),
        random_push_event_count=np.array([push_events], dtype=np.int32),
        random_push_steps_applied=np.array([push_steps_applied], dtype=np.int32),
        random_push_forward_bias=np.array([push_forward_bias], dtype=np.float32),
        random_push_lateral_ratio=np.array([push_lateral_ratio], dtype=np.float32),
        random_push_lateral_impulse_sum=np.array([lateral_impulse_accumulator], dtype=np.float32),
        executed_diff_threshold=np.array([executed_diff_threshold], dtype=np.float32),
        summary_json=np.array(json.dumps(summary)),
    )
    print("[Trajectory] Collection summary | " + " ".join(f"{k}={v}" for k, v in summary.items()))
    if summary["mean_action_clip_ratio"] > 0.02:
        print(
            "[Trajectory] Warning: reference actions are being clipped by GO1_RESIDUAL_MAX_RAD. "
            "Consider reducing amplitudes or increasing residual limit for collection."
        )
    return output_path


def executed_vs_reference_summary(reference, executed, push_flag, threshold: float) -> dict:
    """Share of steps (all, pushed) where the executed action differs from the reference by more
    than `threshold` (max abs over the 12 joints, normalised action units)."""
    reference = np.asarray(reference, dtype=np.float64)
    executed = np.asarray(executed, dtype=np.float64)
    pushed = np.asarray(push_flag).astype(bool)
    if len(reference) == 0:
        return {"executed_diff_threshold": float(threshold), "share_steps_executed_differs": 0.0,
                "pushed_steps": 0, "share_pushed_steps_executed_differs": None, "max_executed_diff": 0.0}
    diff = np.max(np.abs(executed - reference), axis=1)
    differs = diff > float(threshold)
    return {
        "executed_diff_threshold": float(threshold),
        "share_steps_executed_differs": float(differs.mean()),
        "pushed_steps": int(pushed.sum()),
        "share_pushed_steps_executed_differs": float(differs[pushed].mean()) if pushed.any() else None,
        "max_executed_diff": float(diff.max()),
        "mean_executed_diff": float(diff.mean()),
    }

def split_by_trajectory(episode_id: np.ndarray, heldout_fraction: float, rng: np.random.Generator):
    """Whole trajectories (episodes) go to train or held-out, never both. At least one held-out
    trajectory when heldout_fraction > 0 and there are two or more. Returns boolean masks."""
    episode_id = np.asarray(episode_id)
    episodes = np.unique(episode_id)
    n_held = 0
    if heldout_fraction > 0 and len(episodes) >= 2:
        n_held = int(min(len(episodes) - 1, max(1, round(heldout_fraction * len(episodes)))))
    held = set(rng.permutation(episodes)[:n_held].tolist())
    held_mask = np.isin(episode_id, list(held))
    return ~held_mask, held_mask, sorted(int(e) for e in held)


def build_bc_policy_model(env, policy_kwargs: dict | None = None, seed: int | None = None):
    """The PPO MlpPolicy that BC trains; same architecture as the trainer's (configs/base.json)."""
    if seed is not None:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2**32))
    return PPO("MlpPolicy", env, verbose=0, device="cpu", seed=None, policy_kwargs=policy_kwargs)


def train_bc_from_dataset(
    env,
    dataset_path: Path,
    output_model_path: Path,
    n_epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    heldout_fraction: float = 0.0,
    seed: int | None = None,
    policy_kwargs: dict | None = None,
    extra_meta: dict | None = None,
) -> Path:
    """MSE on the policy's mean action vs the dataset's reference action.

    WP5: heldout_fraction > 0 holds out whole trajectories (dataset key episode_id) and logs the
    held-out loss every epoch; seed fixes network init and minibatch order (bc_training stream).
    """
    dataset = np.load(dataset_path)
    obs_data = dataset["observations"]
    action_data = dataset["actions"]
    # Same observation as the env (WP2): size, order and finiteness.
    assert_observation(obs_data, f"BC dataset {dataset_path}")
    if "obs_labels" in dataset.files and tuple(dataset["obs_labels"].tolist()) != OBS_LABELS:
        raise AssertionError(f"BC dataset {dataset_path}: observation order differs from utils/envs/observation.py")
    if env.observation_space.shape != (OBS_DIM,):
        raise AssertionError(f"env observation space {env.observation_space.shape} != ({OBS_DIM},)")

    split_rng = np.random.default_rng(seed)
    if heldout_fraction > 0:
        if "episode_id" not in dataset.files:
            raise ValueError(f"{dataset_path}: no episode_id, cannot split by trajectory (recollect with WP5)")
        train_mask, held_mask, held_episodes = split_by_trajectory(dataset["episode_id"], heldout_fraction, split_rng)
    else:
        train_mask, held_mask, held_episodes = np.ones(len(obs_data), bool), np.zeros(len(obs_data), bool), []

    model = build_bc_policy_model(env, policy_kwargs, seed)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    obs_tensor = torch.tensor(obs_data, dtype=torch.float32)
    action_tensor = torch.tensor(action_data, dtype=torch.float32)
    train_dataset = torch.utils.data.TensorDataset(obs_tensor[train_mask], action_tensor[train_mask])
    shuffle_gen = torch.Generator()
    if seed is not None:
        shuffle_gen.manual_seed(int(seed))
    loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=shuffle_gen)
    held_obs, held_act = obs_tensor[held_mask], action_tensor[held_mask]

    def heldout_loss() -> float | None:
        if len(held_obs) == 0:
            return None
        with torch.no_grad():
            return float(loss_fn(model.policy.get_distribution(held_obs).distribution.mean, held_act).item())

    bc_run = f"bc_{output_model_path.parent.name}_{output_model_path.stem}"
    write_progress_event(
        bc_run, "start", run_dir=output_model_path.parent, stage="bc",
        dataset=str(dataset_path), samples=int(len(obs_data)), train_samples=int(train_mask.sum()),
        heldout_samples=int(held_mask.sum()), heldout_episodes=held_episodes, n_epochs=n_epochs,
        batch_size=batch_size, learning_rate=learning_rate, seed=seed,
    )
    bc_start = time.perf_counter()
    history = []

    for epoch in range(n_epochs):
        total_loss = 0.0
        for batch_obs, batch_actions in loader:
            batch_obs = batch_obs.to(model.device)
            batch_actions = batch_actions.to(model.device)

            optimizer.zero_grad()
            distribution = model.policy.get_distribution(batch_obs)
            predicted_actions = distribution.distribution.mean
            loss = loss_fn(predicted_actions, batch_actions)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(loader))
        held_loss = heldout_loss()
        history.append({"epoch": epoch + 1, "train_loss": avg_loss, "heldout_loss": held_loss})
        write_progress_event(
            bc_run, "bc_epoch", run_dir=output_model_path.parent,
            epoch=epoch + 1, n_epochs=n_epochs, loss=avg_loss, heldout_loss=held_loss,
            elapsed_s=round(time.perf_counter() - bc_start, 1),
        )
        if epoch % 10 == 0 or epoch == n_epochs - 1:
            held_txt = "" if held_loss is None else f" heldout={held_loss:.6f}"
            print(f"BC epoch {epoch + 1}/{n_epochs} | loss={avg_loss:.6f}{held_txt}")

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_model_path))
    bc_elapsed = round(time.perf_counter() - bc_start, 1)
    # Sidecar read by the unified trainer (WP4) to record the BC stage time separately.
    saved_zip = output_model_path if output_model_path.suffix == ".zip" else output_model_path.with_suffix(".zip")
    saved_zip.with_name(saved_zip.name + ".meta.json").write_text(json.dumps({
        "dataset": str(dataset_path), "samples": int(len(obs_data)), "n_epochs": n_epochs,
        "batch_size": batch_size, "learning_rate": learning_rate, "final_loss": avg_loss,
        "final_heldout_loss": history[-1]["heldout_loss"] if history else None,
        "train_samples": int(train_mask.sum()), "heldout_samples": int(held_mask.sum()),
        "heldout_fraction": heldout_fraction, "heldout_episodes": held_episodes, "seed": seed,
        "loss_history": history, **(extra_meta or {}),
        "elapsed_s": bc_elapsed, "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    write_progress_event(
        bc_run, "end", run_dir=output_model_path.parent, stage="bc", steps=n_epochs,
        elapsed_s=round(time.perf_counter() - bc_start, 1), steps_per_s=0.0,
        reason=f"completed, final loss {avg_loss:.6f}, saved {output_model_path.name}",
    )
    return output_model_path

def build_ppo_callbacks(
    run_dir: Path,
    checkpoint_freq: int = 5_000,
    condition: str = "clean",
    progress_log_every: int = 10_000,
    sb3_checkpoints: bool = True,
    run_name: str | None = None,
) -> CallbackList:
    """sb3_checkpoints=False when the trainer uses the resumable checkpoints (utils/experiment/resume.py)."""
    callbacks = []
    if sb3_checkpoints:
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        callbacks.append(CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=str(checkpoint_dir),
            name_prefix="go1_ppo",
            save_replay_buffer=False,
            save_vecnormalize=False,
        ))
    callbacks.append(TrainingMetricsCallback(run_dir=run_dir, condition=condition))
    callbacks.append(ProgressLogCallback(
        run_dir=run_dir, run_name=run_name, log_every_steps=progress_log_every,
    ))
    return CallbackList(callbacks)


def make_monitored_env(env, run_dir: Path, resume: bool = False):
    # On resume keep the rows already in monitor.csv.
    return Monitor(env, filename=str(run_dir / "monitor.csv"), override_existing=not resume)

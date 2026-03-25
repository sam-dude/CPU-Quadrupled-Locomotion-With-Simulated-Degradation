import sys
sys.path.append(r"C:\Program Files\Webots\lib\controller\python")
import os

import gymnasium as gym
import numpy as np
from controller import Supervisor  # pyright: ignore[reportMissingImports]
from gymnasium.spaces import Box

from utils.rewards.go1_reward import Go1RewardComputer


class Go1Env(gym.Env):
    @staticmethod
    def reward_formula() -> str:
        reward_mode = os.getenv("GO1_REWARD_MODE", "advanced").strip().lower()
        if reward_mode == "simple":
            return Go1RewardComputer.simple_formula_text()
        return Go1RewardComputer.formula_text()

    def __init__(self, settle_steps: int = 20):
        super().__init__()
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())
        self.settle_steps = max(0, int(settle_steps))

        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(30,), dtype=np.float64
        )
        self.action_space = Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float64
        )

        joint_names = [
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        ]

        self.joints = []
        for name in joint_names:
            motor = self.supervisor.getDevice(name)
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)
            try:
                motor.enableTorqueFeedback(self.timestep)
            except Exception:
                pass
            self.joints.append(motor)

        self.default_pose = [
            0.0, 0.8, -1.5,
            0.0, 0.8, -1.5,
            0.0, 0.8, -1.5,
            0.0, 0.8, -1.5,
        ]
        self.default_pose_array = np.array(self.default_pose, dtype=np.float64)
        self.action_scale = 0.6
        self.residual_max_rad = float(os.getenv("GO1_RESIDUAL_MAX_RAD", "0.25"))
        self.residual_action_max = float(
            np.clip(self.residual_max_rad / max(self.action_scale, 1e-6), 0.0, 1.0)
        )
        self.max_joint_velocity = 8.0
        self.prev_action = np.zeros(12, dtype=np.float64)
        self.prev_prev_action = np.zeros(12, dtype=np.float64)
        self.dt = self.timestep / 1000.0
        self.prev_joint_positions = None
        self.prev_joint_velocities = np.zeros(12, dtype=np.float64)
        self.episode_start_xy = np.zeros(2, dtype=np.float64)
        self.initial_yaw = 0.0
        self.initial_heading = np.array([1.0, 0.0], dtype=np.float64)
        self.heading_flip = os.getenv("GO1_HEADING_FLIP", "0") == "1"
        self.reward_mode = os.getenv("GO1_REWARD_MODE", "advanced").strip().lower()
        self.direction_command_mode = os.getenv("GO1_DIRECTION_COMMAND_MODE", "0") == "1"
        self.command_vx = float(os.getenv("GO1_CMD_VX", "0.8"))
        self.command_vy = float(os.getenv("GO1_CMD_VY", "0.0"))
        self.command_wz = float(os.getenv("GO1_CMD_WZ", "0.0"))
        self.command_lateral_penalty_weight = float(os.getenv("GO1_LATERAL_PENALTY_WEIGHT", "0.8"))
        self.command_yaw_penalty_weight = float(os.getenv("GO1_YAW_PENALTY_WEIGHT", "0.08"))
        self.command_energy_penalty_weight = float(os.getenv("GO1_ENERGY_PENALTY_WEIGHT", "0.012"))
        self.command_slip_penalty_weight = float(os.getenv("GO1_SLIP_PENALTY_WEIGHT", "0.25"))
        self.command_smoothness_penalty_weight = float(os.getenv("GO1_SMOOTHNESS_PENALTY_WEIGHT", "0.03"))
        self.use_target_guidance = os.getenv("GO1_USE_TARGET_GUIDANCE", "1") == "1"
        self.target_distance_m = float(os.getenv("GO1_TARGET_DISTANCE_M", "5.0"))
        self.target_success_radius_m = float(os.getenv("GO1_TARGET_SUCCESS_RADIUS_M", "0.35"))
        self.target_success_bonus = float(os.getenv("GO1_TARGET_SUCCESS_BONUS", "12.0"))
        self.target_def_name = os.getenv("GO1_TARGET_DEF", "TRAINING_TARGET")
        self.no_progress_patience_steps = int(os.getenv("GO1_NO_PROGRESS_PATIENCE_STEPS", "420"))
        self.no_progress_epsilon_m = float(os.getenv("GO1_NO_PROGRESS_EPS_M", "0.12"))
        self.no_progress_penalty = float(os.getenv("GO1_NO_PROGRESS_PENALTY", "2.5"))
        self.speed_target_start = float(os.getenv("GO1_SPEED_TARGET_START", "0.7"))
        self.speed_target_end = float(os.getenv("GO1_SPEED_TARGET_END", "1.0"))
        self.speed_curriculum_episodes = int(os.getenv("GO1_SPEED_CURRICULUM_EPISODES", "300"))
        self.penalty_curriculum_start = float(os.getenv("GO1_PENALTY_CURRICULUM_START", "0.1"))
        self.penalty_curriculum_end = float(os.getenv("GO1_PENALTY_CURRICULUM_END", "1.0"))
        self.penalty_curriculum_episodes = int(os.getenv("GO1_PENALTY_CURRICULUM_EPISODES", "800"))
        self.debug_diagnostics = os.getenv("GO1_DEBUG_DIAGNOSTICS", "0") == "1"
        self.debug_steps_to_print = int(os.getenv("GO1_DEBUG_STEPS", "10"))
        self.debug_print_counter = 0
        self.target_xy = np.zeros(2, dtype=np.float64)
        self.target_node = None
        self.target_translation_field = None
        self.target_z = 0.0
        self._target_node_warned = False

        self.joint_min = np.array([
            -0.9, 0.1, -2.5,
            -0.9, 0.1, -2.5,
            -0.9, 0.1, -2.5,
            -0.9, 0.1, -2.5,
        ], dtype=np.float64)
        self.joint_max = np.array([
            0.9, 1.4, -0.7,
            0.9, 1.4, -0.7,
            0.9, 1.4, -0.7,
            0.9, 1.4, -0.7,
        ], dtype=np.float64)

        self.joint_sensors = []
        for name in joint_names:
            sensor = self.supervisor.getDevice(name + "_sensor")
            sensor.enable(self.timestep)
            self.joint_sensors.append(sensor)

        self.foot_touch_sensor_names = [
            "FL_foot_touch",
            "FR_foot_touch",
            "RL_foot_touch",
            "RR_foot_touch",
        ]
        self.foot_touch_sensors = []
        self.has_foot_contact_sensors = True
        self.contact_sensor_reliable = True
        self.contact_zero_steps = 0
        self.contact_stale_steps = int(os.getenv("GO1_CONTACT_STALE_STEPS", "120"))
        self.contact_threshold = float(os.getenv("GO1_CONTACT_THRESHOLD", "1e-5"))
        for sensor_name in self.foot_touch_sensor_names:
            try:
                sensor = self.supervisor.getDevice(sensor_name)
            except Exception:
                sensor = None
            if sensor is None:
                self.has_foot_contact_sensors = False
                break
            sensor.enable(self.timestep)
            self.foot_touch_sensors.append(sensor)
        if not self.has_foot_contact_sensors:
            self.foot_touch_sensors = []

        self.imu = self.supervisor.getDevice("trunk_imu inertial")
        self.imu.enable(self.timestep)

        self.gyro = self.supervisor.getDevice("trunk_imu gyro")
        self.gyro.enable(self.timestep)

        self.robot_node = self.supervisor.getSelf()
        translation_field = self.robot_node.getField("translation")
        self.initial_translation = list(translation_field.getSFVec3f())
        self.target_height = float(self.initial_translation[2])
        self.reward_computer = Go1RewardComputer(
            dt=self.dt,
            default_pose_array=self.default_pose_array,
            target_height=self.target_height,
        )
        self.target_node = self.supervisor.getFromDef(self.target_def_name)
        if self.target_node is not None:
            self.target_translation_field = self.target_node.getField("translation")
            if self.target_translation_field is not None:
                target_position = self.target_translation_field.getSFVec3f()
                self.target_z = float(target_position[2])
        self.steps_alive = 0
        self.episode_count = 0
        self.best_target_distance = np.inf
        self.best_forward_distance = 0.0
        self.steps_since_progress = 0

    @staticmethod
    def _safe_touch_scalar(sensor) -> float:
        try:
            return abs(float(sensor.getValue()))
        except Exception:
            return 0.0

    def _read_foot_contacts(self) -> tuple[np.ndarray | None, list[float] | None]:
        if not self.has_foot_contact_sensors:
            return None, None

        contact_strengths: list[float] = []
        contacts: list[float] = []
        for sensor in self.foot_touch_sensors:
            strength = self._safe_touch_scalar(sensor)
            contact_strengths.append(strength)
            contacts.append(1.0 if strength > self.contact_threshold else 0.0)

        contact_array = np.asarray(contacts, dtype=np.float64)
        if float(np.sum(contact_array)) <= 0.0:
            self.contact_zero_steps += 1
        else:
            self.contact_zero_steps = 0

        if self.contact_zero_steps >= self.contact_stale_steps:
            self.contact_sensor_reliable = False

        return contact_array, contact_strengths

    def _current_speed_target(self) -> float:
        if self.speed_curriculum_episodes <= 1:
            return float(self.speed_target_end)
        alpha = float(np.clip((self.episode_count - 1) / max(self.speed_curriculum_episodes - 1, 1), 0.0, 1.0))
        return float(self.speed_target_start + alpha * (self.speed_target_end - self.speed_target_start))

    def _current_penalty_curriculum_factor(self) -> float:
        if self.penalty_curriculum_episodes <= 1:
            return float(self.penalty_curriculum_end)
        alpha = float(
            np.clip(
                (self.episode_count - 1) / max(self.penalty_curriculum_episodes - 1, 1),
                0.0,
                1.0,
            )
        )
        return float(
            self.penalty_curriculum_start
            + alpha * (self.penalty_curriculum_end - self.penalty_curriculum_start)
        )

    @staticmethod
    def _safe_torque_scalar(motor) -> float:
        try:
            return float(motor.getTorqueFeedback())
        except Exception:
            return 0.0

    def _read_joint_torques(self) -> np.ndarray:
        return np.asarray([self._safe_torque_scalar(motor) for motor in self.joints], dtype=np.float64)

    def get_observations(self):
        obs = []
        current_joint_positions = np.array(
            [sensor.getValue() for sensor in self.joint_sensors],
            dtype=np.float64,
        )

        if self.prev_joint_positions is None:
            joint_velocities = np.zeros_like(current_joint_positions)
        else:
            joint_velocities = (current_joint_positions - self.prev_joint_positions) / max(self.dt, 1e-6)

        self.prev_joint_positions = current_joint_positions.copy()

        for value in current_joint_positions:
            obs.append(value)
        for value in joint_velocities:
            obs.append(value)

        roll, pitch, yaw = self.imu.getRollPitchYaw()
        obs.extend([roll, pitch, yaw])

        wx, wy, wz = self.gyro.getValues()
        obs.extend([wx, wy, wz])

        return np.array(obs, dtype=np.float64)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        bounded_action = np.clip(action, -self.residual_action_max, self.residual_action_max)
        target_pose = self.default_pose_array + self.action_scale * bounded_action
        target_pose = np.clip(target_pose, self.joint_min, self.joint_max)

        for i, motor in enumerate(self.joints):
            motor.setVelocity(self.max_joint_velocity)
            motor.setPosition(float(target_pose[i]))

        self.supervisor.step(self.timestep)
        self.steps_alive += 1

        obs = self.get_observations()
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        angular_rate = np.array(self.gyro.getValues(), dtype=np.float64)
        current_pose = np.array([sensor.getValue() for sensor in self.joint_sensors], dtype=np.float64)
        robot_position = self.robot_node.getField("translation").getSFVec3f()
        x_position = float(robot_position[0])
        y_position = float(robot_position[1])
        height = float(robot_position[2])

        velocity = self.robot_node.getVelocity()
        vx = float(velocity[0])
        vy = float(velocity[1])
        vz = float(velocity[2])
        body_forward_velocity = vx * float(np.cos(yaw)) + vy * float(np.sin(yaw))

        velocity_xy = np.array([vx, vy], dtype=np.float64)
        command_heading = self.initial_heading
        lateral_heading = np.array([-command_heading[1], command_heading[0]], dtype=np.float64)
        forward_velocity_command_axis = float(np.dot(velocity_xy, command_heading))
        lateral_velocity_command_axis = float(np.dot(velocity_xy, lateral_heading))
        to_target_xy = self.target_xy - np.array([x_position, y_position], dtype=np.float64)
        target_distance_remaining = float(np.linalg.norm(to_target_xy))
        if target_distance_remaining > 1e-6:
            target_direction = to_target_xy / target_distance_remaining
        else:
            target_direction = self.initial_heading

        if self.direction_command_mode:
            forward_velocity = forward_velocity_command_axis
        elif self.use_target_guidance:
            forward_velocity = float(np.dot(velocity_xy, target_direction))
        else:
            forward_velocity = (
                vx * float(self.initial_heading[0])
                + vy * float(self.initial_heading[1])
            )
        heading_target_yaw = (
            float(self.initial_yaw)
            if self.direction_command_mode
            else float(np.arctan2(target_direction[1], target_direction[0]))
        )
        forward_reward = 1.5 * float(np.clip(forward_velocity, 0.0, 1.5))

        joint_velocities = obs[12:24]
        raw_foot_contacts, foot_contact_strengths = self._read_foot_contacts()
        if self.contact_sensor_reliable:
            foot_contacts = raw_foot_contacts
        else:
            foot_contacts = None
        foot_contact_vector = (
            raw_foot_contacts.astype(np.int32).tolist() if raw_foot_contacts is not None else None
        )
        speed_target = self._current_speed_target()
        penalty_curriculum_factor = self._current_penalty_curriculum_factor()
        joint_torques = self._read_joint_torques()

        if self.reward_mode == "simple":
            upright_term = float(np.exp(-4.0 * (roll * roll + pitch * pitch)))
            height_term = float(np.exp(-35.0 * abs(height - self.target_height)))
            pose_error = float(np.mean(np.abs(current_pose - self.default_pose_array)))
            pose_term = float(np.exp(-2.5 * pose_error))
            action_magnitude_penalty = 0.0
            action_smoothness_penalty = (
                penalty_curriculum_factor
                * self.command_smoothness_penalty_weight
                * float(np.sum(np.square(bounded_action - self.prev_action)))
            )
            lateral_error = lateral_velocity_command_axis - self.command_vy
            lateral_drift_penalty = self.command_lateral_penalty_weight * float(lateral_error * lateral_error)
            yaw_error = float(angular_rate[2]) - self.command_wz
            yaw_rate_penalty = self.command_yaw_penalty_weight * float(yaw_error * yaw_error)
            mean_torque_effort = float(np.mean(np.square(joint_torques)))
            torque_effort_penalty = (
                penalty_curriculum_factor
                * self.command_energy_penalty_weight
                * (mean_torque_effort / 12.0)
            )
            calf_velocity_indices = [2, 5, 8, 11]
            calf_vel_abs = np.abs(joint_velocities[calf_velocity_indices])
            if foot_contacts is not None and foot_contacts.size == 4:
                stance_mask = foot_contacts > 0.5
            else:
                stance_mask = np.ones(4, dtype=bool)
            if np.any(stance_mask):
                foot_slip_ratio = float(np.mean(calf_vel_abs[stance_mask]) / 4.5)
            else:
                foot_slip_ratio = 0.0
            foot_slip_penalty = (
                penalty_curriculum_factor
                * self.command_slip_penalty_weight
                * foot_slip_ratio
            )
            heading_error = 0.0
            reward = (
                0.25
                + 1.2 * upright_term
                + 0.8 * height_term
                + 0.6 * pose_term
                + forward_reward
                - lateral_drift_penalty
                - action_magnitude_penalty
                - action_smoothness_penalty
                - yaw_rate_penalty
                - torque_effort_penalty
                - foot_slip_penalty
            )

            front_joint_velocity_magnitude = float(np.mean(np.abs(joint_velocities[0:6])))
            rear_joint_velocity_magnitude = float(np.mean(np.abs(joint_velocities[6:12])))
            hind_ratio = rear_joint_velocity_magnitude / max(
                front_joint_velocity_magnitude + rear_joint_velocity_magnitude,
                1e-9,
            )
            reward_terms = {
                "reward": float(reward),
                "heading_error": float(heading_error),
                "heading_reference_yaw": float(heading_target_yaw if self.use_target_guidance else self.initial_yaw),
                "heading_penalty": 0.0,
                "yaw_rate_penalty": float(yaw_rate_penalty),
                "action_magnitude_penalty": float(action_magnitude_penalty),
                "action_smoothness_penalty": float(action_smoothness_penalty),
                "action_jerk_penalty": 0.0,
                "joint_velocity_delta_penalty": 0.0,
                "vertical_velocity_penalty": 0.0,
                "feet_gait_reward": 0.0,
                "gait_sync_score": 0.0,
                "joint_mirror_penalty": 0.0,
                "joint_mirror_error": 0.0,
                "feet_air_time_variance_penalty": 0.0,
                "feet_air_time_variance": 0.0,
                "target_progress_delta": 0.0,
                "target_progress_reward": 0.0,
                "speed_tracking_term": 0.0,
                "speed_tracking_reward": 0.0,
                "speed_target": float(self.command_vx),
                "stride_amplitude_score": 0.0,
                "stride_amplitude_reward": 0.0,
                "hind_engagement_term": 0.0,
                "hind_engagement_reward": 0.0,
                "foot_clearance_term": 0.0,
                "foot_clearance_reward": 0.0,
                "foot_slip_term": float(foot_slip_ratio),
                "foot_slip_penalty": float(foot_slip_penalty),
                "foot_slip_ratio": float(np.clip(foot_slip_ratio, 0.0, 1.0)),
                "mean_torque_effort": float(mean_torque_effort),
                "mean_mechanical_work": 0.0,
                "torque_effort_penalty": float(torque_effort_penalty),
                "mechanical_power_penalty": 0.0,
                "penalty_curriculum_factor": float(penalty_curriculum_factor),
                "front_joint_velocity_magnitude": float(front_joint_velocity_magnitude),
                "rear_joint_velocity_magnitude": float(rear_joint_velocity_magnitude),
                "hind_motion_ratio": float(hind_ratio),
                "using_contact_sensors": float(1.0 if (foot_contacts is not None) else 0.0),
            }
        else:
            reward_terms = self.reward_computer.compute(
                roll=float(roll),
                pitch=float(pitch),
                yaw=float(yaw),
                initial_yaw=float(self.initial_yaw),
                heading_reference_yaw=heading_target_yaw if self.use_target_guidance else float(self.initial_yaw),
                yaw_rate=float(angular_rate[2]),
                height=height,
                current_pose=current_pose,
                action=bounded_action,
                prev_action=self.prev_action,
                prev_prev_action=self.prev_prev_action,
                joint_velocities=joint_velocities,
                prev_joint_velocities=self.prev_joint_velocities,
                vz=vz,
                forward_velocity=forward_velocity,
                target_distance_remaining=target_distance_remaining,
                foot_contacts=foot_contacts,
                speed_target_override=speed_target,
                measured_torques=joint_torques,
                penalty_curriculum_factor=penalty_curriculum_factor,
            )

        heading_error = reward_terms["heading_error"]
        heading_penalty = reward_terms["heading_penalty"]
        yaw_rate_penalty = reward_terms["yaw_rate_penalty"]
        action_magnitude_penalty = reward_terms["action_magnitude_penalty"]
        action_smoothness_penalty = reward_terms["action_smoothness_penalty"]
        action_jerk_penalty = reward_terms["action_jerk_penalty"]
        joint_velocity_delta_penalty = reward_terms["joint_velocity_delta_penalty"]
        vertical_velocity_penalty = reward_terms["vertical_velocity_penalty"]

        self.prev_joint_velocities = joint_velocities.copy()
        action_magnitude = float(np.mean(np.abs(bounded_action)))
        action_delta_mean = float(np.mean(np.abs(bounded_action - self.prev_action)))
        mean_joint_velocity_magnitude = float(np.mean(np.abs(joint_velocities)))
        velocity_tracking_error = abs(forward_velocity - reward_terms["speed_target"])

        reward = reward_terms["reward"]
        self.prev_prev_action = self.prev_action.copy()
        self.prev_action = bounded_action

        delta_xy = np.array(
            [x_position, y_position],
            dtype=np.float64,
        ) - self.episode_start_xy
        forward_distance = float(np.dot(delta_xy, self.initial_heading))

        tipped = abs(roll) > 1.0 or abs(pitch) > 1.0
        too_low = height < (self.target_height - 0.12)
        if self.direction_command_mode:
            success = False
            if forward_distance > self.best_forward_distance + self.no_progress_epsilon_m:
                self.best_forward_distance = forward_distance
                self.steps_since_progress = 0
            else:
                self.steps_since_progress += 1
        else:
            success = target_distance_remaining <= self.target_success_radius_m
            if target_distance_remaining + self.no_progress_epsilon_m < self.best_target_distance:
                self.best_target_distance = target_distance_remaining
                self.steps_since_progress = 0
            else:
                self.steps_since_progress += 1

        no_progress = (
            (self.steps_since_progress >= self.no_progress_patience_steps)
            and (not success)
            and (self.steps_alive > max(20, self.no_progress_patience_steps // 3))
        )

        terminated = bool(tipped or too_low or success or no_progress)
        termination_reason = "none"
        if terminated:
            if tipped or too_low:
                reward -= 5.0
                termination_reason = "fall"
            elif success:
                progress_fraction = 1.0 - float(np.clip(target_distance_remaining / max(self.target_distance_m, 1e-6), 0.0, 1.0))
                reward += self.target_success_bonus * (0.5 + 0.5 * progress_fraction)
                termination_reason = "success"
            elif no_progress:
                reward -= self.no_progress_penalty
                termination_reason = "no_progress"

        truncated = bool(self.steps_alive > 1000)
        if truncated and not terminated:
            termination_reason = "truncation"

        info = {
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "initial_yaw": float(self.initial_yaw),
            "heading_target_yaw": float(reward_terms["heading_reference_yaw"]),
            "heading_error": float(heading_error),
            "height": height,
            "forward_velocity_world_x": vx,
            "lateral_velocity_world_y": vy,
            "forward_velocity_command_axis": forward_velocity_command_axis,
            "lateral_velocity_command_axis": lateral_velocity_command_axis,
            "body_forward_velocity": float(body_forward_velocity),
            "forward_velocity_initial_heading": float(forward_velocity),
            "forward_velocity_to_target": float(np.dot(velocity_xy, target_direction)),
            "target_distance_remaining": target_distance_remaining,
            "target_x": float(self.target_xy[0]),
            "target_y": float(self.target_xy[1]),
            "yaw_rate": float(angular_rate[2]),
            "vertical_velocity_z": vz,
            "mean_joint_velocity_magnitude": mean_joint_velocity_magnitude,
            "front_joint_velocity_magnitude": reward_terms["front_joint_velocity_magnitude"],
            "rear_joint_velocity_magnitude": reward_terms["rear_joint_velocity_magnitude"],
            "hind_motion_ratio": reward_terms["hind_motion_ratio"],
            "has_foot_contact_sensors": int(self.has_foot_contact_sensors),
            "using_contact_sensors": reward_terms["using_contact_sensors"],
            "contact_sensor_reliable": int(self.contact_sensor_reliable),
            "contact_zero_steps": int(self.contact_zero_steps),
            "foot_contact_strengths": foot_contact_strengths,
            "foot_contact_vector": foot_contact_vector,
            "action_magnitude": action_magnitude,
            "action_delta_mean": action_delta_mean,
            "action_clip_ratio": float(np.mean(np.abs(action - bounded_action))),
            "residual_action_max": self.residual_action_max,
            "residual_max_rad": self.residual_max_rad,
            "direction_command_mode": int(self.direction_command_mode),
            "command_vx": float(self.command_vx),
            "command_vy": float(self.command_vy),
            "command_wz": float(self.command_wz),
            "action_magnitude_penalty": action_magnitude_penalty,
            "action_smoothness_penalty": action_smoothness_penalty,
            "action_jerk_penalty": action_jerk_penalty,
            "joint_velocity_delta_penalty": joint_velocity_delta_penalty,
            "vertical_velocity_penalty": vertical_velocity_penalty,
            "feet_gait_reward": reward_terms["feet_gait_reward"],
            "gait_sync_score": reward_terms["gait_sync_score"],
            "joint_mirror_penalty": reward_terms["joint_mirror_penalty"],
            "joint_mirror_error": reward_terms["joint_mirror_error"],
            "feet_air_time_variance_penalty": reward_terms["feet_air_time_variance_penalty"],
            "feet_air_time_variance": reward_terms["feet_air_time_variance"],
            "forward_distance": float(forward_distance),
            "forward_reward": forward_reward,
            "target_progress_delta": reward_terms["target_progress_delta"],
            "target_progress_reward": reward_terms["target_progress_reward"],
            "speed_tracking_term": reward_terms["speed_tracking_term"],
            "speed_tracking_reward": reward_terms["speed_tracking_reward"],
            "speed_target": reward_terms["speed_target"],
            "velocity_tracking_error": velocity_tracking_error,
            "stride_amplitude_score": reward_terms["stride_amplitude_score"],
            "stride_amplitude_reward": reward_terms["stride_amplitude_reward"],
            "hind_engagement_term": reward_terms["hind_engagement_term"],
            "hind_engagement_reward": reward_terms["hind_engagement_reward"],
            "foot_clearance_term": reward_terms["foot_clearance_term"],
            "foot_clearance_reward": reward_terms["foot_clearance_reward"],
            "foot_slip_term": reward_terms["foot_slip_term"],
            "foot_slip_penalty": reward_terms["foot_slip_penalty"],
            "foot_slip_ratio": reward_terms["foot_slip_ratio"],
            "mean_torque_effort": reward_terms["mean_torque_effort"],
            "mean_mechanical_work": reward_terms["mean_mechanical_work"],
            "torque_effort_penalty": reward_terms["torque_effort_penalty"],
            "mechanical_power_penalty": reward_terms["mechanical_power_penalty"],
            "penalty_curriculum_factor": reward_terms["penalty_curriculum_factor"],
            "heading_penalty": heading_penalty,
            "yaw_rate_penalty": yaw_rate_penalty,
            "success": bool(success),
            "no_progress": bool(no_progress),
            "termination_reason": termination_reason,
            "steps_alive": self.steps_alive,
        }

        if self.debug_diagnostics and self.debug_print_counter < self.debug_steps_to_print:
            self.debug_print_counter += 1
            print(
                "[GO1 DEBUG] "
                f"step={self.steps_alive:04d} "
                f"yaw0={self.initial_yaw:+.3f} yaw={yaw:+.3f} "
                f"pos=({x_position:+.3f},{y_position:+.3f}) "
                f"vxy=({vx:+.3f},{vy:+.3f}) "
                f"forward_v={forward_velocity:+.3f} "
                f"target_dist={target_distance_remaining:.3f}"
            )

        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps_alive = 0
        self.episode_count += 1
        self.prev_action = np.zeros(12, dtype=np.float64)
        self.prev_prev_action = np.zeros(12, dtype=np.float64)
        self.prev_joint_positions = None
        self.prev_joint_velocities = np.zeros(12, dtype=np.float64)
        self.debug_print_counter = 0
        self.contact_zero_steps = 0
        self.contact_sensor_reliable = self.has_foot_contact_sensors
        self.steps_since_progress = 0
        self.best_forward_distance = 0.0

        self.robot_node.resetPhysics()
        translation_field = self.robot_node.getField("translation")
        translation_field.setSFVec3f(self.initial_translation)
        rotation_field = self.robot_node.getField("rotation")
        rotation_field.setSFRotation([0, 0, 1, 0])

        for i, motor in enumerate(self.joints):
            motor.setVelocity(self.max_joint_velocity)
            motor.setPosition(self.default_pose[i])

        for _ in range(self.settle_steps):
            self.supervisor.step(self.timestep)

        _, _, self.initial_yaw = self.imu.getRollPitchYaw()
        if self.heading_flip:
            self.initial_yaw = float(
                np.arctan2(np.sin(self.initial_yaw + np.pi), np.cos(self.initial_yaw + np.pi))
            )
        self.initial_heading = np.array(
            [np.cos(self.initial_yaw), np.sin(self.initial_yaw)],
            dtype=np.float64,
        )

        start_position = self.robot_node.getField("translation").getSFVec3f()
        self.episode_start_xy = np.array(
            [float(start_position[0]), float(start_position[1])],
            dtype=np.float64,
        )

        self.target_xy = self.episode_start_xy + self.target_distance_m * self.initial_heading
        self.best_target_distance = float(np.linalg.norm(self.target_xy - self.episode_start_xy))
        self.reward_computer.reset_state(
            initial_target_distance=self.best_target_distance
        )

        if self.target_translation_field is not None:
            self.target_translation_field.setSFVec3f(
                [float(self.target_xy[0]), float(self.target_xy[1]), float(self.target_z)]
            )
        elif self.use_target_guidance and self.debug_diagnostics and not self._target_node_warned:
            print(
                "[GO1 DEBUG] "
                f"Target DEF '{self.target_def_name}' not found. "
                "Using virtual target only (reward still works, marker not visible)."
            )
            self._target_node_warned = True

        if self.debug_diagnostics:
            print(
                "[GO1 DEBUG] "
                f"reset episode={self.episode_count} "
                f"heading_flip={self.heading_flip} "
                f"use_target_guidance={self.use_target_guidance} "
                f"yaw_0={self.initial_yaw:+.3f} "
                f"heading=({self.initial_heading[0]:+.3f},{self.initial_heading[1]:+.3f}) "
                f"start_xy=({self.episode_start_xy[0]:+.3f},{self.episode_start_xy[1]:+.3f}) "
                f"target_xy=({self.target_xy[0]:+.3f},{self.target_xy[1]:+.3f}) "
                f"target_distance_m={self.target_distance_m:.2f}"
            )

        return self.get_observations(), {}

    def render(self):
        pass

import sys
sys.path.append(r"C:\Program Files\Webots\lib\controller\python")
import os

import gymnasium as gym
import numpy as np
from controller import Supervisor  # pyright: ignore[reportMissingImports]
from gymnasium.spaces import Box


class Go1Env(gym.Env):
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
            self.joints.append(motor)

        self.default_pose = [
            0.0, 0.8, -1.5,
            0.0, 0.8, -1.5,
            0.0, 0.8, -1.5,
            0.0, 0.8, -1.5,
        ]
        self.default_pose_array = np.array(self.default_pose, dtype=np.float64)
        self.action_scale = 0.6
        self.max_joint_velocity = 8.0
        self.prev_action = np.zeros(12, dtype=np.float64)
        self.dt = self.timestep / 1000.0
        self.prev_joint_positions = None
        self.episode_start_xy = np.zeros(2, dtype=np.float64)
        self.initial_yaw = 0.0
        self.initial_heading = np.array([1.0, 0.0], dtype=np.float64)
        self.heading_flip = os.getenv("GO1_HEADING_FLIP", "0") == "1"
        self.use_target_guidance = os.getenv("GO1_USE_TARGET_GUIDANCE", "1") == "1"
        self.target_distance_m = float(os.getenv("GO1_TARGET_DISTANCE_M", "5.0"))
        self.target_def_name = os.getenv("GO1_TARGET_DEF", "TRAINING_TARGET")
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

        self.imu = self.supervisor.getDevice("trunk_imu inertial")
        self.imu.enable(self.timestep)

        self.gyro = self.supervisor.getDevice("trunk_imu gyro")
        self.gyro.enable(self.timestep)

        self.robot_node = self.supervisor.getSelf()
        translation_field = self.robot_node.getField("translation")
        self.initial_translation = list(translation_field.getSFVec3f())
        self.target_height = float(self.initial_translation[2])
        self.target_node = self.supervisor.getFromDef(self.target_def_name)
        if self.target_node is not None:
            self.target_translation_field = self.target_node.getField("translation")
            if self.target_translation_field is not None:
                target_position = self.target_translation_field.getSFVec3f()
                self.target_z = float(target_position[2])
        self.steps_alive = 0
        self.episode_count = 0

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
        target_pose = self.default_pose_array + self.action_scale * action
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
        body_forward_velocity = vx * float(np.cos(yaw)) + vy * float(np.sin(yaw))

        velocity_xy = np.array([vx, vy], dtype=np.float64)
        to_target_xy = self.target_xy - np.array([x_position, y_position], dtype=np.float64)
        target_distance_remaining = float(np.linalg.norm(to_target_xy))
        if target_distance_remaining > 1e-6:
            target_direction = to_target_xy / target_distance_remaining
        else:
            target_direction = self.initial_heading

        if self.use_target_guidance:
            forward_velocity = float(np.dot(velocity_xy, target_direction))
        else:
            forward_velocity = (
                vx * float(self.initial_heading[0])
                + vy * float(self.initial_heading[1])
            )
        forward_reward = 1.5 * float(np.clip(forward_velocity, 0.0, 1.5))

        heading_error_raw = yaw - self.initial_yaw
        heading_error = abs(float(np.arctan2(np.sin(heading_error_raw), np.cos(heading_error_raw))))
        heading_penalty = 0.3 * heading_error
        yaw_rate_penalty = 0.05 * abs(float(angular_rate[2]))

        upright_term = np.exp(-4.0 * (roll * roll + pitch * pitch))
        height_error = abs(height - self.target_height)
        height_term = np.exp(-35.0 * height_error)
        pose_error = np.mean(np.abs(current_pose - self.default_pose_array))
        pose_term = np.exp(-2.5 * pose_error)

        action_magnitude_penalty = 0.03 * float(np.sum(np.square(action)))
        action_smoothness_penalty = 0.03 * float(np.sum(np.square(action - self.prev_action)))
        action_magnitude = float(np.mean(np.abs(action)))
        action_delta_mean = float(np.mean(np.abs(action - self.prev_action)))
        mean_joint_velocity_magnitude = float(np.mean(np.abs(obs[12:24])))

        reward = (
            0.25
            + 1.2 * upright_term
            + 0.6 * height_term
            + 0.6 * pose_term
            + forward_reward
            - heading_penalty
            - yaw_rate_penalty
            - action_magnitude_penalty
            - action_smoothness_penalty
        )
        self.prev_action = action

        tipped = abs(roll) > 1.0 or abs(pitch) > 1.0
        too_low = height < (self.target_height - 0.12)
        terminated = bool(tipped or too_low)
        termination_reason = "none"
        if terminated:
            reward -= 5.0
            termination_reason = "fall"

        truncated = bool(self.steps_alive > 1000)
        if truncated and not terminated:
            termination_reason = "truncation"

        delta_xy = np.array(
            [x_position, y_position],
            dtype=np.float64,
        ) - self.episode_start_xy
        forward_distance = float(np.dot(delta_xy, self.initial_heading))

        info = {
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "initial_yaw": float(self.initial_yaw),
            "heading_error": float(heading_error),
            "height": height,
            "forward_velocity_world_x": vx,
            "lateral_velocity_world_y": vy,
            "body_forward_velocity": float(body_forward_velocity),
            "forward_velocity_initial_heading": float(forward_velocity),
            "forward_velocity_to_target": float(np.dot(velocity_xy, target_direction)),
            "target_distance_remaining": target_distance_remaining,
            "target_x": float(self.target_xy[0]),
            "target_y": float(self.target_xy[1]),
            "yaw_rate": float(angular_rate[2]),
            "mean_joint_velocity_magnitude": mean_joint_velocity_magnitude,
            "action_magnitude": action_magnitude,
            "action_delta_mean": action_delta_mean,
            "forward_distance": float(forward_distance),
            "forward_reward": forward_reward,
            "heading_penalty": heading_penalty,
            "yaw_rate_penalty": yaw_rate_penalty,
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
        self.prev_joint_positions = None
        self.debug_print_counter = 0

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

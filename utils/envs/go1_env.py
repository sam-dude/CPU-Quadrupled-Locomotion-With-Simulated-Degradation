import sys
sys.path.append(r"C:\Program Files\Webots\lib\controller\python")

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
        self.prev_x = None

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
        height = float(robot_position[2])
        x_position = float(robot_position[0])
        if self.prev_x is None:
            forward_progress = 0.0
        else:
            forward_progress = (x_position - self.prev_x) / max(self.dt, 1e-6)
        self.prev_x = x_position

        velocity = self.robot_node.getVelocity()
        forward_velocity = float(velocity[0])
        forward_reward = 1.8 * float(np.clip(forward_progress, -0.2, 1.5))

        upright_term = np.exp(-4.0 * (roll * roll + pitch * pitch))
        height_error = abs(height - self.target_height)
        height_term = np.exp(-35.0 * height_error)
        pose_error = np.mean(np.abs(current_pose - self.default_pose_array))
        pose_term = np.exp(-2.5 * pose_error)

        action_magnitude_penalty = 0.02 * float(np.mean(np.square(action)))
        action_smoothness_penalty = 0.03 * float(np.mean(np.square(action - self.prev_action)))
        angular_rate_penalty = 0.02 * float(np.linalg.norm(angular_rate))
        low_speed_penalty = 0.2 * float(np.clip(0.08 - forward_progress, 0.0, 0.08) / 0.08)

        reward = (
            0.02
            + 1.0 * upright_term
            + 0.6 * height_term
            + 0.35 * pose_term
            + forward_reward
            - action_magnitude_penalty
            - action_smoothness_penalty
            - angular_rate_penalty
            - low_speed_penalty
        )
        self.prev_action = action

        tipped = abs(roll) > 1.0 or abs(pitch) > 1.0
        too_low = height < (self.target_height - 0.12)
        terminated = bool(tipped or too_low)
        if terminated:
            reward -= 5.0

        truncated = bool(self.steps_alive > 1000)

        info = {
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "height": height,
            "forward_velocity": forward_velocity,
            "forward_progress": float(forward_progress),
            "forward_reward": forward_reward,
            "low_speed_penalty": low_speed_penalty,
            "steps_alive": self.steps_alive,
        }
        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps_alive = 0
        self.episode_count += 1
        self.prev_action = np.zeros(12, dtype=np.float64)
        self.prev_joint_positions = None
        self.prev_x = None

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

        self.prev_x = float(self.robot_node.getField("translation").getSFVec3f()[0])

        return self.get_observations(), {}

    def render(self):
        pass

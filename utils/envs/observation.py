"""Policy observation layout (WP2): the single source for its size, order and sources.

The 34-D observation is kept (decision 1, OI-01). `Go1Env.get_observations` builds it in
the order below, and every consumer (PPO, BC collection, BC training, evaluation) checks
against this module. `docs/OBSERVATION_MAPPING.md` is the readable form of `OBS_LAYOUT`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
FOOT_TOUCH_SENSOR_NAMES: tuple[str, ...] = (
    "FL_foot_touch", "FR_foot_touch", "RL_foot_touch", "RR_foot_touch",
)
IMU_DEVICE = "trunk_imu inertial"
GYRO_DEVICE = "trunk_imu gyro"
EXPECTED_TIMESTEP_MS = 32


@dataclass(frozen=True)
class ObsBlock:
    name: str
    size: int
    labels: tuple[str, ...]
    source: str
    units: str
    degradation: str


OBS_LAYOUT: tuple[ObsBlock, ...] = (
    ObsBlock(
        "joint_pos", 12, tuple(f"{j}_pos" for j in JOINT_NAMES),
        "PositionSensor `<joint>_sensor`, getValue()", "rad",
        "latency only",
    ),
    ObsBlock(
        "joint_vel", 12, tuple(f"{j}_vel" for j in JOINT_NAMES),
        "Finite difference of joint_pos over one control step (dt = basicTimeStep); 0 on the first step after reset",
        "rad/s", "latency only",
    ),
    ObsBlock(
        "base_rpy", 3, ("roll", "pitch", "yaw"),
        f"InertialUnit `{IMU_DEVICE}`, getRollPitchYaw()", "rad",
        "latency; IMU noise and bias (per-episode)",
    ),
    ObsBlock(
        "base_ang_vel", 3, ("gyro_x", "gyro_y", "gyro_z"),
        f"Gyro `{GYRO_DEVICE}`, getValues() (body frame)", "rad/s",
        "latency only (no noise, OI-22)",
    ),
    ObsBlock(
        "foot_contact", 4, tuple(f"{n}_contact" for n in ("FL", "FR", "RL", "RR")),
        "TouchSensor `<leg>_foot_touch`: 1 if value > GO1_CONTACT_THRESHOLD (1e-5) else 0; all 0 if sensors missing or disabled",
        "binary", "latency (interpolation can give values between 0 and 1)",
    ),
)

OBS_LABELS: tuple[str, ...] = tuple(label for block in OBS_LAYOUT for label in block.labels)
OBS_DIM: int = len(OBS_LABELS)


def obs_slices() -> dict[str, slice]:
    out, start = {}, 0
    for block in OBS_LAYOUT:
        out[block.name] = slice(start, start + block.size)
        start += block.size
    return out


def check_layout() -> None:
    """Internal consistency of the layout itself."""
    for block in OBS_LAYOUT:
        if len(block.labels) != block.size:
            raise AssertionError(f"block {block.name}: {len(block.labels)} labels for size {block.size}")
    if len(set(OBS_LABELS)) != OBS_DIM:
        raise AssertionError("duplicate observation labels")
    if OBS_DIM != 34:
        raise AssertionError(f"OBS_DIM is {OBS_DIM}, decision 1 fixes it at 34")


def assert_observation(obs: np.ndarray, where: str = "observation") -> None:
    """Shape and finiteness check for one observation or a batch (N, OBS_DIM)."""
    arr = np.asarray(obs)
    if arr.shape[-1:] != (OBS_DIM,) or arr.ndim not in (1, 2):
        raise AssertionError(f"{where}: shape {arr.shape}, expected (..., {OBS_DIM}) per utils/envs/observation.py")
    if not np.all(np.isfinite(arr)):
        raise AssertionError(f"{where}: non-finite values at {np.argwhere(~np.isfinite(arr))[:5].tolist()}")


def assert_timestep(timestep_ms: float) -> None:
    if int(round(timestep_ms)) != EXPECTED_TIMESTEP_MS:
        raise AssertionError(
            f"basicTimeStep is {timestep_ms} ms, expected {EXPECTED_TIMESTEP_MS} ms (set in every world file, WP2)"
        )

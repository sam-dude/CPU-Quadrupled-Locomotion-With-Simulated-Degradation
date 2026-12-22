# Observation-to-sensor mapping

Generated from `utils/envs/observation.py` by `scripts/check_observation.py --write-doc`; do not edit by hand.

Policy observation: 34-D, float64 in the env (float32 in BC datasets), built by `Go1Env.get_observations` (`utils/envs/go1_env.py`). Control step = `basicTimeStep` = 32 ms, set in every world file and asserted at env start-up.

The policy sees the observation through the latency buffer: with latency on, it is a linear interpolation of the two buffered observations around the sampled delay (OI-02).

| Index | Block | Entries | Source (Webots) | Units | Degradation applied |
| --- | --- | --- | --- | --- | --- |
| 0–11 | joint_pos | `FL_hip_joint_pos`, `FL_thigh_joint_pos`, `FL_calf_joint_pos`, `FR_hip_joint_pos`, `FR_thigh_joint_pos`, `FR_calf_joint_pos`, `RL_hip_joint_pos`, `RL_thigh_joint_pos`, `RL_calf_joint_pos`, `RR_hip_joint_pos`, `RR_thigh_joint_pos`, `RR_calf_joint_pos` | PositionSensor `<joint>_sensor`, getValue() | rad | latency only |
| 12–23 | joint_vel | `FL_hip_joint_vel`, `FL_thigh_joint_vel`, `FL_calf_joint_vel`, `FR_hip_joint_vel`, `FR_thigh_joint_vel`, `FR_calf_joint_vel`, `RL_hip_joint_vel`, `RL_thigh_joint_vel`, `RL_calf_joint_vel`, `RR_hip_joint_vel`, `RR_thigh_joint_vel`, `RR_calf_joint_vel` | Finite difference of joint_pos over one control step (dt = basicTimeStep); 0 on the first step after reset | rad/s | latency only |
| 24–26 | base_rpy | `roll`, `pitch`, `yaw` | InertialUnit `trunk_imu inertial`, getRollPitchYaw() | rad | latency; IMU noise and bias (per-episode) |
| 27–29 | base_ang_vel | `gyro_x`, `gyro_y`, `gyro_z` | Gyro `trunk_imu gyro`, getValues() (body frame) | rad/s | latency only (no noise, OI-22) |
| 30–33 | foot_contact | `FL_contact`, `FR_contact`, `RL_contact`, `RR_contact` | TouchSensor `<leg>_foot_touch`: 1 if value > GO1_CONTACT_THRESHOLD (1e-5) else 0; all 0 if sensors missing or disabled | binary | latency (interpolation can give values between 0 and 1) |

Not in the observation: base linear velocity, command, previous action, projected gravity (the 52-D variant was not chosen, decision 1). Joint order everywhere: FL_hip_joint, FL_thigh_joint, FL_calf_joint, FR_hip_joint, FR_thigh_joint, FR_calf_joint, RL_hip_joint, RL_thigh_joint, RL_calf_joint, RR_hip_joint, RR_thigh_joint, RR_calf_joint.

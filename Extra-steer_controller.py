import mujoco
import mujoco.viewer
import numpy as np


class OP3SteerController:
  """
    L3 steering controller mapped to the exact Robotis OP3 actuator names.
    Tune joint signs and gains on your scene and match the test kit's exact
    reset()/step() interface if required by the test harness.
    """

  LEG_ACTUATORS = [
      "l_hip_yaw_act",
      "l_hip_roll_act",
      "l_hip_pitch_act",
      "l_knee_act",
      "l_ank_pitch_act",
      "l_ank_roll_act",
      "r_hip_yaw_act",
      "r_hip_roll_act",
      "r_hip_pitch_act",
      "r_knee_act",
      "r_ank_pitch_act",
      "r_ank_roll_act",
  ]

  def __init__(self, model: mujoco.MjModel, dt: float = 0.002):
    self.model = model
    self.dt = dt
    self.nu = model.nu
    self.act_idx = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
        for i in range(model.nu)
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) is not None
    }
    self.base_ctrl = np.zeros(self.nu, dtype=np.float64)
    self.reset()

  def reset(self, data: mujoco.MjData | None = None):
    self.t = 0.0
    self.phase = 0.0
    self.stage = "FWD_1"  # FWD_1 (2m) -> TURN_90_LEFT -> FWD_2 (1m) -> STOP
    self.stage_dist = 0.0
    self.stage_yaw = 0.0
    self.prev_pos = None
    self.prev_yaw = None
    if data is not None:
      self.prev_pos, self.prev_yaw = self._planar_pose(data)

  def _planar_pose(self, data: mujoco.MjData):
    if data.qpos.shape[0] >= 7:
      x, y = float(data.qpos[0]), float(data.qpos[1])
      qw, qx, qy, qz = data.qpos[3:7]
      yaw = float(
          np.arctan2(
              2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)
          )
      )
      return np.array([x, y], dtype=np.float64), yaw
    return np.zeros(2, dtype=np.float64), 0.0

  @staticmethod
  def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)

  def _command_for_course(self, data: mujoco.MjData, cmd=None):
    if cmd is not None:
      return cmd
    pos, yaw = self._planar_pose(data)
    if self.prev_pos is None or self.prev_yaw is None:
      self.prev_pos, self.prev_yaw = pos, yaw
    self.stage_dist += float(np.linalg.norm(pos - self.prev_pos))
    self.stage_yaw += abs(self._wrap_angle(yaw - self.prev_yaw))
    self.prev_pos, self.prev_yaw = pos, yaw

    if self.stage == "FWD_1":
      if self.stage_dist >= 2.0:
        self.stage = "TURN_90_LEFT"
        self.stage_yaw = 0.0
        return (0.0, 0.0, 0.0)
      return (0.15, 0.0, 0.0)

    if self.stage == "TURN_90_LEFT":
      target = np.deg2rad(90.0)
      if self.stage_yaw >= target:
        self.stage = "FWD_2"
        self.stage_dist = 0.0
        return (0.0, 0.0, 0.0)
      rem = max(0.0, target - self.stage_yaw)
      return (0.0, 0.0, float(np.clip(1.2 * rem, 0.15, 0.6)))

    if self.stage == "FWD_2":
      if self.stage_dist >= 1.0:
        self.stage = "STOP"
        return (0.0, 0.0, 0.0)
      return (0.15, 0.0, 0.0)

    return (0.0, 0.0, 0.0)

  def _set(self, ctrl: np.ndarray, act_name: str, val: float):
    idx = self.act_idx.get(act_name)
    if idx is not None:
      ctrl[idx] = val

  def step(self, data: mujoco.MjData, cmd=None) -> np.ndarray:
    vx, vy, yaw_rate = self._command_for_course(data, cmd=cmd)
    moving = (abs(vx) > 1e-3) or (abs(vy) > 1e-3) or (abs(yaw_rate) > 1e-3)
    gait_freq = 1.8 if moving else 0.0
    self.phase = (
        self.phase + 2.0 * np.pi * gait_freq * self.dt
    ) % (2.0 * np.pi)

    ctrl = self.base_ctrl.copy()

    roll_err, pitch_err = 0.0, 0.0
    if data.qpos.shape[0] >= 7:
      qw, qx, qy, qz = data.qpos[3:7]
      roll_err = float(
          np.arctan2(
              2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)
          )
      )
      pitch_err = float(
          np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
      )

    left_sw = max(0.0, np.sin(self.phase))
    right_sw = max(0.0, -np.sin(self.phase))
    lat = 0.08 * np.sin(self.phase)
    fwd_amp = 0.25 * np.clip(vx / 0.25, -1.0, 1.0)
    turn_amp = 0.20 * np.clip(yaw_rate, -1.0, 1.0)

    self._set(ctrl, "l_hip_roll_act", lat - 0.3 * roll_err)
    self._set(ctrl, "r_hip_roll_act", lat - 0.3 * roll_err)

    self._set(ctrl, "l_hip_yaw_act", turn_amp * left_sw)
    self._set(ctrl, "r_hip_yaw_act", -turn_amp * right_sw)

    self._set(ctrl, "l_hip_pitch_act", -fwd_amp * left_sw - 0.3 * pitch_err)
    self._set(ctrl, "r_hip_pitch_act", -fwd_amp * right_sw - 0.3 * pitch_err)

    self._set(ctrl, "l_knee_act", 0.5 * left_sw)
    self._set(ctrl, "r_knee_act", 0.5 * right_sw)

    self._set(ctrl, "l_ank_pitch_act", 0.25 * left_sw - 0.3 * pitch_err)
    self._set(ctrl, "r_ank_pitch_act", 0.25 * right_sw - 0.3 * pitch_err)

    self._set(ctrl, "l_ank_roll_act", -lat - 0.3 * roll_err)
    self._set(ctrl, "r_ank_roll_act", -lat - 0.3 * roll_err)

    self.t += self.dt
    return ctrl


if __name__ == "__main__":
  XML_PATH = "scene.xml"  # update to your OP3 scene XML path
  model = mujoco.MjModel.from_xml_path(XML_PATH)
  data = mujoco.MjData(model)
  ctrl_loop = OP3SteerController(model, dt=0.002)
  ctrl_loop.reset(data)

  with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
      data.ctrl[:] = ctrl_loop.step(data)
      mujoco.mj_step(model, data)
      viewer.sync()

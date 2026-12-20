"""Simulation wrapper: scene reset, computed-torque joint control, cameras."""
import mujoco
import numpy as np

from .kinematics import forward_kinematics, tool_yaw
from .model import (WRIST_CAM_RES, CAM_RES, CUBE_HALF, GRIPPER_OPEN, HOME_Q, PICK_REGION,
                    TARGET_XY, build_mjcf)

KP, KD = 400.0, 40.0        # critically damped: KD = 2 * sqrt(KP)
TORQUE_LIMIT = 150.0


def full_mass_matrix(model, data, out):
    """Dense joint-space mass matrix. The call signature changed in MuJoCo 4."""
    try:
        mujoco.mj_fullM(model, data, out)
    except TypeError:
        mujoco.mj_fullM(model, out, data.qM)


def wrap_quarter(angle):
    """A square looks the same every 90 degrees, so fold yaw into [-45, 45) degrees."""
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


class PickPlaceEnv:
    CONTROL_DT = 0.01
    WRIST_RES = WRIST_CAM_RES

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(build_mjcf())
        self.data = mujoco.MjData(self.model)
        self.substeps = int(round(self.CONTROL_DT / self.model.opt.timestep))
        self._M = np.zeros((self.model.nv, self.model.nv))
        self._renderers = {}
        self.time = 0.0
        self.disturbance = None
        self.frames = None          # set to a list to record frames for a GIF
        self.frame_every = 4
        self._tick = 0
        self.reset(0)

    # ------------------------------------------------------------------ state
    def reset(self, seed=None, cube_xy=None, cube_yaw=None):
        rng = np.random.default_rng(seed)
        if cube_xy is None:
            cube_xy = rng.uniform(PICK_REGION[:, 0], PICK_REGION[:, 1])
        if cube_yaw is None:
            cube_yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = HOME_Q
        self.data.qpos[6:8] = GRIPPER_OPEN
        self.data.qpos[8:11] = [cube_xy[0], cube_xy[1], CUBE_HALF]
        self.data.qpos[11:15] = [np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)]
        self.data.ctrl[6:8] = GRIPPER_OPEN
        mujoco.mj_forward(self.model, self.data)
        self.time = 0.0
        self._tick = 0
        self.disturbance = None     # optional (time, dx, dy): shove the cube once mid-episode
        return self

    @property
    def q(self):
        return self.data.qpos[:6].copy()

    @property
    def qd(self):
        return self.data.qvel[:6].copy()

    @property
    def gripper_width(self):
        return float(self.data.qpos[6] + self.data.qpos[7])

    @property
    def tool_pos(self):
        return forward_kinematics(self.q)[0]

    @property
    def tool_yaw(self):
        return tool_yaw(forward_kinematics(self.q)[1])

    @property
    def cube_pos(self):
        return self.data.qpos[8:11].copy()

    @property
    def cube_yaw(self):
        w, x, y, z = self.data.qpos[11:15]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def is_success(self, tol=0.02):
        """Cube resting on the table inside the target zone, and released."""
        c = self.cube_pos
        return bool(np.linalg.norm(c[:2] - TARGET_XY) < tol and c[2] < CUBE_HALF + 0.005
                    and self.gripper_width > 0.06)

    # ---------------------------------------------------------------- control
    def track(self, q_des, qd_des=None, qdd_des=None, grip_open=True):
        """Advance one control step (10 ms) with computed-torque control.

        tau = M(q) (qdd_des + KP e + KD e_dot) + bias(q, qd)
        The mass matrix and bias (gravity, Coriolis) come from the simulator's
        dynamics model; the control law is ours.
        """
        qd_des = np.zeros(6) if qd_des is None else qd_des
        qdd_des = np.zeros(6) if qdd_des is None else qdd_des
        grip = GRIPPER_OPEN if grip_open else 0.0
        if self.disturbance is not None and self.time >= self.disturbance[0]:
            self.data.qpos[8] += self.disturbance[1]
            self.data.qpos[9] += self.disturbance[2]
            self.disturbance = None
        for _ in range(self.substeps):
            full_mass_matrix(self.model, self.data, self._M)
            e = q_des - self.data.qpos[:6]
            ed = qd_des - self.data.qvel[:6]
            tau = self._M[:6, :6] @ (qdd_des + KP * e + KD * ed) + self.data.qfrc_bias[:6]
            self.data.ctrl[:6] = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
            self.data.ctrl[6:8] = grip
            mujoco.mj_step(self.model, self.data)
        self.time += self.CONTROL_DT
        self._tick += 1
        if self.frames is not None and self._tick % self.frame_every == 0:
            self.frames.append(self.render("demo", size=(400, 300)))

    # ----------------------------------------------------------------- camera
    def render(self, camera="demo", depth=False, size=None):
        w, h = size or (CAM_RES, CAM_RES)
        key = (w, h)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=h, width=w)
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        if depth:
            r.enable_depth_rendering()
            out = r.render().copy()
            r.disable_depth_rendering()
            return out
        return r.render().copy()

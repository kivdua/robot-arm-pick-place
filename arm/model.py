"""Robot geometry and the MuJoCo scene.

The kinematic constants below are the single source of truth: the MJCF scene
is generated from them, and arm/kinematics.py uses the same numbers. That is
why our hand-written forward kinematics can be tested against the simulator.
"""
import numpy as np

# Each joint: translation from the previous joint frame (metres), then a
# rotation about the given axis. At q = 0 the arm points straight up.
JOINT_OFFSETS = np.array([
    [0.0, 0.0, 0.10],   # J1 base yaw
    [0.0, 0.0, 0.12],   # J2 shoulder pitch
    [0.0, 0.0, 0.35],   # J3 elbow pitch
    [0.0, 0.0, 0.15],   # J4 forearm roll
    [0.0, 0.0, 0.15],   # J5 wrist pitch
    [0.0, 0.0, 0.08],   # J6 tool roll
])
JOINT_AXES = np.array([
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
])
TOOL_OFFSET = np.array([0.0, 0.0, 0.13])   # J6 frame to the point between the fingertips
JOINT_LIMITS = np.array([
    [-3.1, 3.1],
    [-2.0, 2.0],
    [-2.6, 2.6],
    [-3.1, 3.1],
    [-2.2, 2.2],
    [-3.1, 3.1],
])

HOME_Q = np.array([0.0, -0.4, 1.6, 0.0, 1.94159265, 0.0])  # tool pointing straight down

CUBE_HALF = 0.02
CUBE_MASS = 0.05
GRIPPER_OPEN = 0.04          # per-finger travel, so the open gap is 0.08 m
TARGET_XY = np.array([0.40, -0.25])
PICK_REGION = np.array([[0.32, 0.52], [-0.05, 0.25]])   # x range, y range

CAM_POS = np.array([0.42, 0.10, 0.90])
CAM_FOVY = 45.0
CAM_RES = 480
WRIST_CAM_OFFSET = np.array([0.0, 0.05, 0.06])   # wrist camera position in the J6 frame
WRIST_CAM_FOVY = 70.0
WRIST_CAM_RES = 320


def _vec(v):
    return " ".join(f"{x:.5f}" for x in v)


def build_mjcf() -> str:
    """Return the full scene as an MJCF XML string."""
    colours = ["0.25 0.3 0.38 1", "0.9 0.55 0.1 1", "0.9 0.55 0.1 1",
               "0.25 0.3 0.38 1", "0.9 0.55 0.1 1", "0.25 0.3 0.38 1"]
    radii = [0.05, 0.045, 0.04, 0.035, 0.032, 0.028]
    nxt = list(JOINT_OFFSETS[1:]) + [np.array([0.0, 0.0, 0.05])]

    open_tags, close_tags = [], []
    for i in range(6):
        lo, hi = JOINT_LIMITS[i]
        open_tags.append(
            f'<body name="link{i+1}" pos="{_vec(JOINT_OFFSETS[i])}">\n'
            f'  <joint name="j{i+1}" axis="{_vec(JOINT_AXES[i])}" range="{lo} {hi}" '
            f'damping="0.5" armature="0.05"/>\n'
            f'  <geom type="capsule" fromto="0 0 0 {_vec(nxt[i])}" size="{radii[i]}" '
            f'rgba="{colours[i]}" density="400" contype="0" conaffinity="0"/>'
        )
        close_tags.append("</body>")

    hand = f"""
  <geom name="palm" type="box" size="0.05 0.018 0.012" pos="0 0 0.06" rgba="0.15 0.15 0.18 1" density="400"/>
  <camera name="wrist" pos="{_vec(WRIST_CAM_OFFSET)}" xyaxes="1 0 0 0 -1 0" fovy="{WRIST_CAM_FOVY}"/>
  <site name="tool" pos="{_vec(TOOL_OFFSET)}" size="0.004" rgba="0 1 0 0.6"/>
  <body name="finger_l" pos="0.006 0 0.072">
    <joint name="f_l" type="slide" axis="1 0 0" range="0 {GRIPPER_OPEN}" damping="5" armature="0.01"/>
    <geom name="pad_l" type="box" size="0.006 0.012 0.0365" pos="0 0 0.0365" rgba="0.1 0.1 0.12 1"
          friction="1.5 0.02 0.001" condim="4" density="400"/>
  </body>
  <body name="finger_r" pos="-0.006 0 0.072">
    <joint name="f_r" type="slide" axis="-1 0 0" range="0 {GRIPPER_OPEN}" damping="5" armature="0.01"/>
    <geom name="pad_r" type="box" size="0.006 0.012 0.0365" pos="0 0 0.0365" rgba="0.1 0.1 0.12 1"
          friction="1.5 0.02 0.001" condim="4" density="400"/>
  </body>"""

    arm_xml = "\n".join(open_tags) + hand + "\n" + "\n".join(close_tags)
    motors = "\n".join(
        f'    <motor name="m{i+1}" joint="j{i+1}" ctrlrange="-150 150"/>' for i in range(6))

    return f"""
<mujoco model="pick_place_arm">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6" specular="0 0 0"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.62 0.72 0.86" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.87 0.9" rgb2="0.8 0.81 0.85" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="6 6" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0.4 0 1.5" dir="0 0 -1" diffuse="0.4 0.4 0.4"/>
    <geom name="table" type="plane" size="1.2 1.2 0.1" material="grid" friction="1 0.02 0.001"/>
    <geom name="target" type="cylinder" size="0.04 0.0005" pos="{TARGET_XY[0]} {TARGET_XY[1]} 0.0005"
          rgba="0.1 0.7 0.25 1" contype="0" conaffinity="0"/>
    <geom name="pedestal" type="cylinder" size="0.07 0.05" pos="0 0 0.05" rgba="0.2 0.2 0.24 1"
          contype="0" conaffinity="0"/>
    <camera name="top" pos="{_vec(CAM_POS)}" fovy="{CAM_FOVY}"/>
    <camera name="demo" pos="1.25 -0.75 0.75" xyaxes="0.55 0.83 0 -0.36 0.24 0.9"/>
{arm_xml}
    <body name="cube" pos="0.4 0.1 {CUBE_HALF}">
      <freejoint name="cube_free"/>
      <geom name="cube" type="box" size="{CUBE_HALF} {CUBE_HALF} {CUBE_HALF}" mass="{CUBE_MASS}"
            rgba="0.85 0.1 0.1 1" friction="1.5 0.02 0.001" condim="4"/>
    </body>
  </worldbody>
  <contact>
    <exclude body1="finger_l" body2="finger_r"/>
  </contact>
  <actuator>
{motors}
    <position name="g_l" joint="f_l" kp="300" ctrlrange="0 {GRIPPER_OPEN}" forcerange="-12 12"/>
    <position name="g_r" joint="f_r" kp="300" ctrlrange="0 {GRIPPER_OPEN}" forcerange="-12 12"/>
  </actuator>
</mujoco>
"""

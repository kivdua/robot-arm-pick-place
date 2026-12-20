"""Forward kinematics, geometric Jacobian and inverse kinematics.

Written from scratch with numpy only. Nothing here calls MuJoCo; the tests
compare these results against the simulator as an independent check.
"""
import numpy as np

from .model import JOINT_AXES, JOINT_LIMITS, JOINT_OFFSETS, TOOL_OFFSET


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix for a rotation of `angle` about unit vector `axis` (Rodrigues)."""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def rotation_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix."""
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-8:
        return w / 2
    if np.pi - angle < 1e-5:  # near 180 degrees the formula above is ill-conditioned
        A = (R + np.eye(3)) / 2
        axis = np.sqrt(np.clip(np.diag(A), 0, None))
        k = int(np.argmax(axis))
        axis = A[:, k] / axis[k]
        return axis * angle
    return w / (2 * np.sin(angle)) * angle


def down_rotation(yaw: float) -> np.ndarray:
    """Tool orientation pointing straight down, fingers closing along `yaw` in the world."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[-c, -s, 0.0], [-s, c, 0.0], [0.0, 0.0, -1.0]])   # Rz(yaw) @ Ry(pi)


def tool_yaw(R: np.ndarray) -> float:
    return float(np.arctan2(-R[1, 0], -R[0, 0]))


def forward_kinematics(q: np.ndarray, with_frames: bool = False):
    """Tool position and orientation in the world for joint angles q."""
    R = np.eye(3)
    p = np.zeros(3)
    origins, axes = [], []
    for offset, axis, angle in zip(JOINT_OFFSETS, JOINT_AXES, q):
        p = p + R @ offset
        origins.append(p.copy())
        axes.append(R @ axis)
        R = R @ axis_angle(axis, angle)
    p = p + R @ TOOL_OFFSET
    if with_frames:
        return p, R, np.array(origins), np.array(axes)
    return p, R


def jacobian(q: np.ndarray) -> np.ndarray:
    """6x6 geometric Jacobian: rows 0-2 linear velocity, rows 3-5 angular velocity."""
    p, _, origins, axes = forward_kinematics(q, with_frames=True)
    J = np.zeros((6, 6))
    for i in range(6):
        J[:3, i] = np.cross(axes[i], p - origins[i])
        J[3:, i] = axes[i]
    return J


def pose_error(q: np.ndarray, pos: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    p, R = forward_kinematics(q)
    return np.concatenate([pos - p, rotation_log(R_target @ R.T)])


def inverse_kinematics(pos, R_target, q_seed, tol_pos=1e-4, tol_rot=1e-3,
                       max_iter=200, damping=0.05, max_step=0.3):
    """Damped least squares IK. Returns (q, converged).

    dq = J^T (J J^T + lambda^2 I)^-1 e. The damping keeps the step finite
    near singularities where a plain pseudo-inverse would blow up.
    """
    q = np.array(q_seed, dtype=float)
    for _ in range(max_iter):
        e = pose_error(q, pos, R_target)
        if np.linalg.norm(e[:3]) < tol_pos and np.linalg.norm(e[3:]) < tol_rot:
            return q, True
        J = jacobian(q)
        dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
        biggest = np.max(np.abs(dq))
        if biggest > max_step:
            dq *= max_step / biggest
        q = np.clip(q + dq, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    e = pose_error(q, pos, R_target)
    return q, bool(np.linalg.norm(e[:3]) < tol_pos and np.linalg.norm(e[3:]) < tol_rot)


def solve_ik(pos, R_target, q_seed, restarts=8, rng=None):
    """IK with random restarts around the seed if the first attempt fails."""
    q, ok = inverse_kinematics(pos, R_target, q_seed)
    if ok:
        return q, True
    rng = rng or np.random.default_rng(0)
    for _ in range(restarts):
        seed = np.clip(q_seed + rng.normal(0, 0.5, 6), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        q, ok = inverse_kinematics(pos, R_target, seed)
        if ok:
            return q, True
    return q, False

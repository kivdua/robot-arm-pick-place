"""Trajectory generation: quintic time scaling in joint space and Cartesian space."""
import numpy as np

from .kinematics import solve_ik


def quintic(tau):
    """Smooth 0 -> 1 profile with zero velocity and acceleration at both ends."""
    tau = np.clip(tau, 0.0, 1.0)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
    dds = 60 * tau - 180 * tau ** 2 + 120 * tau ** 3
    return s, ds, dds


def joint_segment(q0, q1, duration, dt):
    """Point-to-point joint move. Returns arrays (q, qd, qdd), one row per time step."""
    n = max(int(round(duration / dt)), 1)
    tau = np.arange(1, n + 1) / n
    s, ds, dds = quintic(tau)
    dq = np.asarray(q1) - np.asarray(q0)
    q = q0 + s[:, None] * dq
    qd = ds[:, None] * dq / duration
    qdd = dds[:, None] * dq / duration ** 2
    return q, qd, qdd


def cartesian_segment(p0, p1, R, q_seed, duration, dt):
    """Straight-line tool move at fixed orientation, solved with IK at every step."""
    n = max(int(round(duration / dt)), 1)
    tau = np.arange(1, n + 1) / n
    s, _, _ = quintic(tau)
    q_prev = np.asarray(q_seed, dtype=float)
    qs = np.zeros((n, 6))
    for i in range(n):
        q_prev, ok = solve_ik(p0 + s[i] * (np.asarray(p1) - p0), R, q_prev)
        if not ok:
            raise RuntimeError("IK failed along a Cartesian segment")
        qs[i] = q_prev
    full = np.vstack([q_seed, qs])
    qd = np.gradient(full, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    return qs, qd[1:], qdd[1:]


def hold(q, duration, dt):
    n = max(int(round(duration / dt)), 1)
    return np.tile(q, (n, 1)), np.zeros((n, 6)), np.zeros((n, 6))

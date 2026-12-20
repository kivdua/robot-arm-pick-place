"""Classical pipelines.

open loop:   overhead camera -> pose estimate -> IK -> quintic trajectories.
feedback:    the same, plus a wrist camera check before the descent and a
             grasp check after the lift, with retries.
"""
import numpy as np

from .kinematics import down_rotation, forward_kinematics, solve_ik
from .model import CUBE_HALF, HOME_Q, TARGET_XY
from .perception import detect_cube, detect_cube_from_wrist
from .sim import wrap_quarter
from .trajectory import cartesian_segment, hold, joint_segment

HOVER_Z = 0.14
GRASP_Z = CUBE_HALF + 0.002
PLACE_Z = CUBE_HALF + 0.004
ALIGN_TOL = 0.003            # metres: wrist camera must agree with the plan this closely
MAX_ATTEMPTS = 3


def _ik(pos, R, seed):
    q, ok = solve_ik(pos, R, seed)
    if not ok:
        raise RuntimeError("target pose is out of reach")
    return q


def plan_approach(q_start, xy, yaw, dt, duration=1.5):
    q_hover = _ik(np.array([xy[0], xy[1], HOVER_Z]), down_rotation(wrap_quarter(yaw)), q_start)
    return [(*joint_segment(q_start, q_hover, duration, dt), True)]


def plan_grasp(q_hover, xy, yaw, dt):
    R = down_rotation(wrap_quarter(yaw))
    above, at = np.array([xy[0], xy[1], HOVER_Z]), np.array([xy[0], xy[1], GRASP_Z])
    down = cartesian_segment(above, at, R, q_hover, 1.0, dt)
    q_grasp = down[0][-1]
    up = cartesian_segment(at, above, R, q_grasp, 1.0, dt)
    return [(*down, True), (*hold(q_grasp, 0.5, dt), False), (*up, False)]


def plan_place(q_hover, dt):
    R = down_rotation(0.0)
    above = np.array([TARGET_XY[0], TARGET_XY[1], HOVER_Z])
    at = np.array([TARGET_XY[0], TARGET_XY[1], PLACE_Z])
    q_over = _ik(above, R, q_hover)
    lower = cartesian_segment(above, at, R, q_over, 1.0, dt)
    q_place = lower[0][-1]
    retreat = cartesian_segment(at, above, R, q_place, 0.8, dt)
    return [(*joint_segment(q_hover, q_over, 1.5, dt), False), (*lower, False),
            (*hold(q_place, 0.4, dt), True), (*retreat, True),
            (*joint_segment(retreat[0][-1], HOME_Q, 1.2, dt), True)]


def plan_pick_place(q_start, cube_xy, cube_yaw, dt):
    """The whole open-loop motion as a list of (q, qd, qdd, gripper_open) segments."""
    approach = plan_approach(q_start, cube_xy, cube_yaw, dt)
    q_hover = approach[0][0][-1]
    return approach + plan_grasp(q_hover, cube_xy, cube_yaw, dt) + plan_place(q_hover, dt)


def execute(env, plan):
    """Track a plan. Returns the joint target at the end and the worst tool tracking error."""
    worst, last = 0.0, env.q
    for q, qd, qdd, grip_open in plan:
        for i in range(len(q)):
            env.track(q[i], qd[i], qdd[i], grip_open)
            worst = max(worst, float(np.linalg.norm(env.tool_pos - forward_kinematics(q[i])[0])))
        last = q[-1]
    return last, worst


def _noisy(found, noise_std, rng):
    if found is None:
        return None
    return found[0][:2] + rng.normal(0, noise_std, 2), found[1]


def _finish(env, extra):
    for _ in range(20):                                   # let the cube settle
        env.track(HOME_Q)
    return {"success": env.is_success(), "time": env.time - 0.2,
            "place_err": float(np.linalg.norm(env.cube_pos[:2] - TARGET_XY)), **extra}


def run_classical(env, feedback=False, noise_std=0.0, rng=None):
    """Run one episode. `noise_std` (metres) is added to every camera position estimate."""
    rng = rng or np.random.default_rng(0)
    dt = env.CONTROL_DT
    true_xy = env.cube_pos[:2]
    extra = {"attempts": 0, "corrections": 0}
    try:
        for attempt in range(MAX_ATTEMPTS if feedback else 1):
            extra["attempts"] = attempt + 1
            found = _noisy(detect_cube(env.render("top"), env.render("top", depth=True)),
                           noise_std, rng)
            if found is None:
                return {"success": False, "time": env.time, "reason": "cube not detected", **extra}
            xy, yaw = found
            if attempt == 0:
                extra["perception_pos_err"] = float(np.linalg.norm(xy - true_xy))

            if not feedback:
                _, extra["max_tracking_err"] = execute(env, plan_pick_place(env.q, xy, yaw, dt))
                return _finish(env, extra)

            q_hover, _ = execute(env, plan_approach(env.q, xy, yaw, dt))
            lost = False
            for _ in range(4):                 # look from the wrist, correct, look again
                seen = _noisy(detect_cube_from_wrist(env), noise_std, rng)
                if seen is None:
                    lost = True
                    break
                if (np.linalg.norm(seen[0] - xy) < ALIGN_TOL
                        and abs(wrap_quarter(seen[1] - yaw)) < 0.05):
                    break
                xy, yaw = seen
                extra["corrections"] += 1
                q_hover, _ = execute(env, plan_approach(q_hover, xy, yaw, dt, duration=0.4))
            if not lost:
                execute(env, plan_grasp(q_hover, xy, yaw, dt))
                if env.gripper_width > 0.02:   # fingers stopped on something: we are holding the cube
                    execute(env, plan_place(q_hover, dt))
                    return _finish(env, extra)
            execute(env, [(*joint_segment(q_hover, HOME_Q, 1.0, dt), True)])   # missed: start again
    except RuntimeError as exc:
        return {"success": False, "time": env.time, "reason": str(exc), **extra}
    return _finish(env, extra)

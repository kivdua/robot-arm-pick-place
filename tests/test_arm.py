import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mujoco
import numpy as np
import pytest

from arm.controller import run_classical
from arm.kinematics import (down_rotation, forward_kinematics, jacobian,
                            rotation_log, solve_ik, tool_yaw)
from arm.model import HOME_Q, JOINT_LIMITS, PICK_REGION
from arm.controller import execute, plan_approach
from arm.perception import detect_cube, detect_cube_from_wrist
from arm.sim import PickPlaceEnv, wrap_quarter
from arm.trajectory import joint_segment, quintic


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv()


def random_q(rng):
    return rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])


def test_fk_matches_simulator(env):
    rng = np.random.default_rng(1)
    site = env.model.site("tool").id
    for _ in range(50):
        q = random_q(rng)
        env.data.qpos[:6] = q
        mujoco.mj_kinematics(env.model, env.data)
        p, R = forward_kinematics(q)
        assert np.allclose(p, env.data.site_xpos[site], atol=1e-9)
        assert np.allclose(R, env.data.site_xmat[site].reshape(3, 3), atol=1e-9)
    env.reset(0)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(2)
    eps = 1e-6
    for _ in range(20):
        q = random_q(rng)
        J = jacobian(q)
        p0, R0 = forward_kinematics(q)
        for i in range(6):
            dq = np.zeros(6); dq[i] = eps
            p1, R1 = forward_kinematics(q + dq)
            assert np.allclose((p1 - p0) / eps, J[:3, i], atol=1e-5)
            assert np.allclose(rotation_log(R1 @ R0.T) / eps, J[3:, i], atol=1e-5)


def test_ik_reaches_every_pick_pose():
    rng = np.random.default_rng(3)
    for _ in range(100):
        xy = rng.uniform(PICK_REGION[:, 0], PICK_REGION[:, 1])
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        target = np.array([xy[0], xy[1], 0.022])
        q, ok = solve_ik(target, down_rotation(yaw), HOME_Q)
        assert ok
        p, R = forward_kinematics(q)
        assert np.linalg.norm(p - target) < 1e-4
        assert abs(tool_yaw(R) - yaw) < 2e-3
        assert np.all(q >= JOINT_LIMITS[:, 0]) and np.all(q <= JOINT_LIMITS[:, 1])


def test_quintic_boundary_conditions():
    for tau, expect in [(0.0, (0, 0, 0)), (1.0, (1, 0, 0))]:
        assert np.allclose(quintic(np.array(tau)), expect)
    q, qd, qdd = joint_segment(np.zeros(6), np.ones(6), 2.0, 0.01)
    assert np.allclose(q[-1], 1) and np.allclose(qd[-1], 0) and np.allclose(qdd[-1], 0)
    assert np.allclose(np.cumsum(qd, axis=0)[-1] * 0.01, 1, atol=1e-2)   # velocity integrates to the move


def test_camera_finds_cube_within_2mm(env):
    for seed in range(5):
        env.reset(seed)
        centre, yaw = detect_cube(env.render("top"), env.render("top", depth=True))
        assert np.linalg.norm(centre - env.cube_pos) < 0.002
        assert abs(wrap_quarter(yaw - env.cube_yaw)) < np.radians(3)


def test_classical_pick_and_place(env):
    for seed in (0, 1, 2):
        result = run_classical(env.reset(seed))
        assert result["success"], result


def test_wrist_camera_finds_cube_within_2mm(env):
    for seed in range(3):
        env.reset(seed)
        execute(env, plan_approach(env.q, env.cube_pos[:2], env.cube_yaw, env.CONTROL_DT))
        centre, _ = detect_cube_from_wrist(env)
        assert np.linalg.norm(centre - env.cube_pos) < 0.002


def test_feedback_recovers_from_a_shove_and_open_loop_does_not(env):
    env.reset(0)
    env.disturbance = (1.0, 0.0, 0.03)
    assert not run_classical(env)["success"]
    env.reset(0)
    env.disturbance = (1.0, 0.0, 0.03)
    result = run_classical(env, feedback=True)
    assert result["success"] and result["corrections"] >= 1

"""Learned policy: a small neural network trained by imitation (DAgger).

The policy sees the robot and cube state and outputs a Cartesian velocity
command for the tool plus an open/close command, 20 times a second. A scripted
teacher provides the labels. The network (forward pass, backprop, Adam) is
written in plain numpy.

Note the policy reads the cube pose from the simulator, not from the camera.
"""
import numpy as np

from .kinematics import down_rotation, forward_kinematics, solve_ik
from .model import CUBE_HALF, HOME_Q, TARGET_XY
from .sim import wrap_quarter

POLICY_STEPS = 5                 # control steps per policy step (5 x 10 ms = 20 Hz)
MAX_STEP = 0.012                 # metres of tool motion per policy step
MAX_YAW_STEP = 0.15              # radians per policy step
HOME_POS = forward_kinematics(HOME_Q)[0]
HOVER_Z = 0.12
CARRY_Z = 0.15
TIME_LIMIT = 16.0


def get_state(env):
    return {"p": env.tool_pos, "yaw": env.tool_yaw, "w": env.gripper_width,
            "c": env.cube_pos, "cyaw": wrap_quarter(env.cube_yaw)}


def featurise(s):
    """State dict -> network input. The tanh terms give fine resolution near zero,
    which the policy needs for millimetre-level alignment."""
    rel = s["c"] - s["p"]
    to_target = s["c"][:2] - TARGET_XY
    to_home = HOME_POS - s["p"]
    yaw_err = wrap_quarter(s["cyaw"] - s["yaw"])
    return np.concatenate([
        s["p"], [s["yaw"], s["w"] / 0.08, yaw_err], rel, to_target, [s["c"][2] / 0.1],
        np.tanh(rel / 0.02), np.tanh(to_target / 0.02), np.tanh(to_home / 0.05),
        [np.tanh(yaw_err / 0.1), np.tanh((s["w"] - 0.046) / 0.01),
         np.tanh((s["c"][2] - 0.028) / 0.01), np.tanh((s["p"][2] - 0.1) / 0.03)],
    ])


def teacher(s):
    """Scripted expert. Returns action [dx, dy, dz, dyaw, grip] in [-1, 1]; grip > 0 opens."""
    p, c, w = s["p"], s["c"], s["w"]
    rel = c - p
    at_cube = np.linalg.norm(rel[:2]) < 0.008 and abs(rel[2]) < 0.008
    placed = np.linalg.norm(c[:2] - TARGET_XY) < 0.012 and c[2] < CUBE_HALF + 0.008
    goal, yaw_goal, grip = p.copy(), s["yaw"], 1.0

    if placed:
        yaw_goal = 0.0
        if at_cube and w < 0.07:
            pass                                             # wait for the fingers to open
        elif p[2] < 0.13 and np.linalg.norm(rel[:2]) < 0.05:
            goal = np.array([p[0], p[1], CARRY_Z])           # back straight up
        else:
            goal = HOME_POS
    elif at_cube:
        grip = -1.0
        if w > 0.046:
            pass                                             # wait for the fingers to close
        else:
            dxy = TARGET_XY - c[:2]
            if np.linalg.norm(dxy) > 0.006:
                if p[2] < 0.13:
                    goal = np.array([p[0], p[1], CARRY_Z])   # lift
                else:
                    goal = np.array([p[0] + dxy[0], p[1] + dxy[1], CARRY_Z])   # carry
            else:
                goal = np.array([p[0] + dxy[0], p[1] + dxy[1], p[2] - (c[2] - CUBE_HALF - 0.001)])
    else:
        yaw_goal = s["yaw"] + wrap_quarter(s["cyaw"] - s["yaw"])
        err = np.linalg.norm(rel[:2])
        if err > 0.012 and p[2] < 0.09:
            goal = np.array([p[0], p[1], HOVER_Z])           # too low to move sideways safely
        elif err > 0.004 or abs(yaw_goal - s["yaw"]) > 0.05:
            goal = np.array([c[0], c[1], HOVER_Z if p[2] >= 0.09 else p[2]])
        else:
            goal = np.array([c[0], c[1], c[2]])              # descend onto the cube

    move = np.clip(0.5 * (goal - p) / MAX_STEP, -1, 1)
    turn = np.clip(0.5 * (yaw_goal - s["yaw"]) / MAX_YAW_STEP, -1, 1)
    return np.concatenate([move, [turn, grip]])


def is_done(env, s):
    return env.is_success() and np.linalg.norm(s["p"] - HOME_POS) < 0.02


def rollout(env, act_fn, label_fn=None, time_limit=TIME_LIMIT, noise_std=0.0, rng=None):
    """Run one episode with `act_fn(state) -> action`.

    `noise_std` (metres) is added to the cube position the policy sees, fresh every step.

    Actions move a Cartesian set-point, which our IK turns into joint targets.
    If `label_fn` is given, also record (features, label) pairs for DAgger.
    """
    q_target = env.q
    sp_pos, sp_yaw = env.tool_pos, env.tool_yaw
    X, Y = [], []
    while env.time < time_limit:
        s = get_state(env)
        if is_done(env, s):
            break
        if label_fn is not None:
            X.append(featurise(s))
            Y.append(label_fn(s))
        if noise_std > 0:
            s["c"][:2] += (rng or np.random.default_rng(0)).normal(0, noise_std, 2)
        a = np.clip(act_fn(s), -1, 1)
        sp_pos = sp_pos + a[:3] * MAX_STEP
        sp_pos[2] = max(sp_pos[2], CUBE_HALF)                 # never command below the table
        sp_yaw = float(np.clip(sp_yaw + a[3] * MAX_YAW_STEP, -1.0, 1.0))
        q_new, ok = solve_ik(sp_pos, down_rotation(sp_yaw), q_target, restarts=0)
        if not ok:                                            # unreachable: pull the set-point back
            sp_pos, sp_yaw = env.tool_pos, env.tool_yaw
            q_new = q_target
        qd = (q_new - q_target) / (POLICY_STEPS * env.CONTROL_DT)
        for i in range(1, POLICY_STEPS + 1):
            env.track(q_target + (q_new - q_target) * i / POLICY_STEPS, qd, None, a[4] > 0)
        q_target = q_new
    s = get_state(env)
    result = {"success": is_done(env, s), "time": env.time,
              "placed": env.is_success(),
              "place_err": float(np.linalg.norm(env.cube_pos[:2] - TARGET_XY))}
    return result, np.array(X), np.array(Y)


class MLP:
    """Fully connected network with ReLU hidden layers, trained with Adam on MSE."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mean = np.zeros(sizes[0])
        self.std = np.ones(sizes[0])
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0

    def _forward(self, X):
        acts = [(X - self.mean) / self.std]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return acts

    def predict(self, X):
        return self._forward(np.atleast_2d(X))[-1]

    def fit(self, X, Y, epochs=30, batch=256, lr=1e-3, seed=0, verbose=False):
        rng = np.random.default_rng(seed)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        n = len(X)
        for epoch in range(epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                acts = self._forward(X[idx])
                delta = 2 * (acts[-1] - Y[idx]) / len(idx)
                total += float(((acts[-1] - Y[idx]) ** 2).sum())
                gW, gb = [], []
                for i in reversed(range(len(self.W))):
                    gW.insert(0, acts[i].T @ delta)
                    gb.insert(0, delta.sum(0))
                    if i > 0:
                        delta = (delta @ self.W[i].T) * (acts[i] > 0)
                self._adam(gW + gb, lr)
            if verbose:
                print(f"  epoch {epoch + 1:3d}  mse {total / n / Y.shape[1]:.5f}")
        return self

    def _adam(self, grads, lr, b1=0.9, b2=0.999, eps=1e-8):
        self._t += 1
        params = self.W + self.b
        for k, g in enumerate(grads):
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * g * g
            mhat = self._m[k] / (1 - b1 ** self._t)
            vhat = self._v[k] / (1 - b2 ** self._t)
            params[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std, n=len(self.W),
                 **{f"W{i}": w for i, w in enumerate(self.W)},
                 **{f"b{i}": b for i, b in enumerate(self.b)})

    @classmethod
    def load(cls, path):
        d = np.load(path)
        n = int(d["n"])
        net = cls([d["W0"].shape[0]] + [d[f"W{i}"].shape[1] for i in range(n)])
        net.W = [d[f"W{i}"] for i in range(n)]
        net.b = [d[f"b{i}"] for i in range(n)]
        net.mean, net.std = d["mean"], d["std"]
        return net

    def act_fn(self):
        return lambda s: self.predict(featurise(s))[0]

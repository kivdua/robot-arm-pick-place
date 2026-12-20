# 6-DOF pick-and-place arm: classical planning vs a learned policy

![tests](https://github.com/kivdua/robot-arm-pick-place/actions/workflows/tests.yml/badge.svg)

A simulated 6-DOF robot arm picks up a cube and places it on a target. The task is solved three ways and benchmarked on the same episodes:

1. **Classical, open loop:** overhead RGB-D camera, pose estimation, inverse kinematics, quintic trajectories, computed-torque control.
2. **Classical with camera feedback:** the same, plus a wrist camera that re-checks the cube before the descent, and a grasp check with retries.
3. **Learned policy:** a small neural network trained by imitation (DAgger), running closed loop at 20 Hz.

The kinematics, IK solver, trajectory planner, perception and the neural network (forward pass, backprop, Adam) are written from scratch in numpy. MuJoCo provides the physics and rendering.

![Classical pipeline](media/classical.gif)

## Results

### 1. Success and speed

100 held-out episodes per row, with random cube position and rotation. "Disturbed" means the cube is shoved 3 cm in a random direction 1 second into the episode, after the overhead camera has taken its picture.

| Condition | Method | Success | Mean cycle time (s) | Mean placement error (mm) |
|---|---|---|---|---|
| nominal | classical, open loop | 100% (100/100) | 8.90 | 1.72 |
| nominal | classical, camera feedback | 100% (100/100) | 8.90 | 1.72 |
| nominal | learned policy | 100% (100/100) | 6.09 | 0.33 |
| disturbed | classical, open loop | 7% (7/100) | 8.90 | 15.14 |
| disturbed | classical, camera feedback | 100% (100/100) | 9.30 | 1.63 |
| disturbed | learned policy | 100% (100/100) | 6.12 | 0.32 |

![Disturbed comparison](media/disturbed_comparison.gif)

The open-loop pipeline fails when the world changes after it has looked. Both closed-loop methods recover. The fix on the classical side costs one extra look and 0.4 s.

### 2. Robustness to perception noise

Gaussian noise is added to every estimate of the cube position: each camera detection for the classical pipelines, and every 20 Hz observation for the learned policy. 50 episodes per point.

![Robustness to noise](media/robustness.png)

| Noise (mm) | 0 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| Classical, open loop | 100% | 100% | 100% | 100% | 100% | 100% | 98% |
| Classical, camera feedback | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Learned policy | 100% | 100% | 100% | 94% | 72% | 6% | 0% |

This is the result that cuts against the learned policy. It was trained on noise-free state and it reacts to every sample, so a few millimetres of jitter is enough to stop it ever settling over the cube. The classical pipelines plan from one or two looks and the open gripper has 20 mm of clearance either side of the cube, so the same noise barely matters. Training the policy with noise, or filtering its input, are the obvious fixes and are not done here.

### 3. Why DAgger and not plain behaviour cloning

| DAgger round | Who drives | Success during data collection |
|---|---|---|
| 0 | teacher | 100% |
| 1 | policy (plain behaviour cloning) | 27% |
| 2 | policy | 84% |
| 3 | policy | 98% |
| 4 to 8 | policy | 100% |

Plain behaviour cloning reached only 27%. Small errors push the network into states the teacher never visited, and it has no data for them. DAgger lets the network drive and asks the teacher to label the states it actually ends up in.

### What these numbers do and do not show

- **The learned policy does not use a camera.** It reads the true cube pose from the simulator at every step. The classical pipelines only get camera images. That makes the learned policy's speed and precision advantage partly an information advantage.
- **The teacher is a hand-written state machine.** The network imitates it, so this is a study of imitation, not of a robot discovering the task.
- **The benchmark disturbance always arrives at 1 second.** The feedback pipeline does not look again once it starts to descend. In a 30-episode spot check with the shove at 2 seconds, during the descent, it still succeeded 29 times, but 25 of those needed a second attempt after the grasp check caught the miss.
- **Placement error for the disturbed open-loop row** covers only its 7 lucky successes.
- **Simulation only.** No calibration error, no actuator backlash, perfect depth. Expect every number to get worse on real hardware.
- **Arm links do not collide** with the table or each other. Only the gripper, cube and table have collision geometry.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                           # 8 tests, a few seconds
python scripts/run_classical.py     # one episode, prints the result
python scripts/benchmark.py         # table 1 (about 2 minutes)
python scripts/robustness.py        # noise sweep and plot (about 5 minutes)
python scripts/make_gif.py          # re-renders the GIFs in media/
python scripts/train_policy.py      # retrains the policy (about 10 minutes on a laptop CPU)
```

Watch it live:

```bash
mjpython scripts/view.py --method classical            # macOS: use mjpython
mjpython scripts/view.py --method learned --disturb
```

On Linux and Windows use `python` instead of `mjpython`. Developed against MuJoCo 4.2 and Python 3.13. The live viewer script has not been tested on a machine with a display.

## How it works

| File | What it does |
|---|---|
| `arm/model.py` | Robot dimensions and the generated MuJoCo scene. One set of constants feeds both the simulator and the kinematics. |
| `arm/kinematics.py` | Forward kinematics, geometric Jacobian, damped least squares IK with restarts. |
| `arm/trajectory.py` | Quintic time scaling for joint moves and straight-line Cartesian moves. |
| `arm/sim.py` | Environment wrapper and the computed-torque controller. |
| `arm/perception.py` | Colour segmentation, depth back-projection for both cameras, yaw from a minimum-area bounding box. |
| `arm/controller.py` | The classical pick-and-place sequence, open loop and with feedback. |
| `arm/policy.py` | Scripted teacher, numpy MLP, and the closed-loop rollout. |

**Forward kinematics.** Each joint is a fixed translation followed by a rotation about one axis. The tool pose is the product of those transforms. The tests check it against MuJoCo to 1e-9 m for 50 random poses.

**Inverse kinematics.** Iterates `dq = J^T (J J^T + lambda^2 I)^-1 e`, where `e` stacks the position error and the rotation-vector orientation error. The damping term keeps steps bounded near singularities.

**Control.** `tau = M(q) (qdd_des + Kp e + Kd e_dot) + bias(q, qd)`, with the mass matrix and bias taken from the simulator's dynamics model.

**Perception.** Red pixels are segmented, the top face is isolated using depth, and its pixels are back-projected to world coordinates. The centroid gives position (0.34 mm mean error from the overhead camera). Yaw is the rotation that minimises the bounding-box area. The wrist camera's pose comes from the arm's own forward kinematics.

**Feedback.** After moving above the cube, the wrist camera looks again. If the cube is more than 3 mm from where the plan expects it, the arm re-centres and looks once more. After the lift, the finger gap shows whether a cube is actually held. If not, the arm goes home and starts again, up to three attempts.

## Ideas for extending it

- Train the policy from camera images instead of simulator state.
- Train the policy with observation noise and see how much of the robustness gap closes.
- Keep looking during the descent (true visual servoing) so late disturbances are caught too.
- Multiple cubes, stacking, or a moving target.
- Port to a real low-cost arm and measure the sim-to-real gap.

## A note on how this was built

This repository is a reference build produced with AI assistance (Claude).

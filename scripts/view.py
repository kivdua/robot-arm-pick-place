"""Watch the robot live in the MuJoCo viewer.

    python scripts/view.py --method classical
    python scripts/view.py --method learned --disturb

On macOS the interactive viewer must be started with `mjpython` instead of `python`.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mujoco.viewer
import numpy as np
from arm.controller import run_classical
from arm.policy import MLP, rollout
from arm.sim import PickPlaceEnv

ROOT = os.path.join(os.path.dirname(__file__), "..")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["classical", "learned"], default="classical")
    ap.add_argument("--disturb", action="store_true", help="shove the cube 1 s into each episode")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = PickPlaceEnv()
    net = MLP.load(os.path.join(ROOT, "results", "policy.npz")) if args.method == "learned" else None

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.3, 0.0, 0.15]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.6, 130, -25
        plain_track = env.track

        def track_and_draw(*a, **k):          # slow the simulation to real time and redraw
            start = time.time()
            plain_track(*a, **k)
            viewer.sync()
            time.sleep(max(0.0, env.CONTROL_DT - (time.time() - start)))

        env.track = track_and_draw
        for ep in range(args.episodes):
            if not viewer.is_running():
                break
            env.reset(args.seed + ep)
            if args.disturb:
                env.disturbance = (1.0, 0.03, 0.0)
            result = run_classical(env) if net is None else rollout(env, net.act_fn())[0]
            print(f"episode {ep}: success={result['success']} time={result['time']:.1f}s")
            time.sleep(0.5)

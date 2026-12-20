"""Render demo GIFs into media/ (no window needed)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import imageio
import numpy as np
from PIL import Image, ImageDraw
from arm.controller import run_classical
from arm.policy import MLP, rollout
from arm.sim import PickPlaceEnv

ROOT = os.path.join(os.path.dirname(__file__), "..")


def label(frames, text):
    out = []
    for f in frames:
        img = Image.fromarray(f)
        ImageDraw.Draw(img).text((10, 8), text, fill=(20, 20, 30))
        out.append(np.asarray(img))
    return out


def record(method, disturb, seed=0):
    env = PickPlaceEnv().reset(seed)
    env.frames, env.frame_every = [], 8
    if disturb:
        env.disturbance = (1.0, 0.0, 0.03)
    if method.startswith("classical"):
        result = run_classical(env, feedback=method.endswith("feedback"))
    else:
        result = rollout(env, MLP.load(os.path.join(ROOT, "results", "policy.npz")).act_fn())[0]
        for _ in range(30):
            env.track(env.q)
    return env.frames, result


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "media"), exist_ok=True)
    frames, res = record("classical", False)
    imageio.mimsave(os.path.join(ROOT, "media", "classical.gif"),
                    label(frames, "Classical: camera + IK + planned trajectory"), duration=80, loop=0)
    print("classical.gif", res["success"])

    names = {"classical": "Classical, open loop", "classical_feedback": "Classical + wrist camera",
             "learned": "Learned policy"}
    clips = {}
    for method, title in names.items():
        frames, res = record(method, True)
        print("disturbed", method, res["success"])
        clips[method] = label([f[::, 40:360] for f in frames], title)
    n = max(len(c) for c in clips.values())
    for c in clips.values():
        c += [c[-1]] * (n - len(c))
    side = [np.hstack(row) for row in zip(*clips.values())]
    imageio.mimsave(os.path.join(ROOT, "media", "disturbed_comparison.gif"), side,
                    duration=80, loop=0)

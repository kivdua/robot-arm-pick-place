"""Benchmark both classical pipelines against the learned policy on the same episodes.

Two conditions:
  nominal    the cube stays where it starts
  disturbed  the cube is shoved 3 cm sideways 1 second into the episode,
             after the camera image was taken but before the grasp
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from arm.controller import run_classical
from arm.policy import MLP, rollout
from arm.sim import PickPlaceEnv

ROOT = os.path.join(os.path.dirname(__file__), "..")


LABELS = {"classical": "classical, open loop", "classical_feedback": "classical, camera feedback",
          "learned": "learned policy"}


def summarise(rows):
    ok = [r for r in rows if r["success"]]
    return {"episodes": len(rows),
            "success_rate": len(ok) / len(rows),
            "mean_time_s": float(np.mean([r["time"] for r in ok])) if ok else None,
            "mean_place_err_mm": float(np.mean([r["place_err"] for r in ok]) * 1000) if ok else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()

    env = PickPlaceEnv()
    net = MLP.load(os.path.join(ROOT, "results", "policy.npz"))
    out = {}
    for condition in ["nominal", "disturbed"]:
        runs = {"classical": [], "classical_feedback": [], "learned": []}
        for seed in range(args.episodes):
            rng = np.random.default_rng(10_000 + seed)
            angle = rng.uniform(0, 2 * np.pi)
            shove = (1.0, 0.03 * np.cos(angle), 0.03 * np.sin(angle))
            for name in runs:
                env.reset(seed)
                if condition == "disturbed":
                    env.disturbance = shove
                if name.startswith("classical"):
                    runs[name].append(run_classical(env, feedback=name.endswith("feedback")))
                else:
                    runs[name].append(rollout(env, net.act_fn())[0])
        out[condition] = {k: summarise(v) for k, v in runs.items()}
        perc = [r["perception_pos_err"] for r in runs["classical"] if "perception_pos_err" in r]
        out[condition]["perception_mean_err_mm"] = float(np.mean(perc) * 1000)

    with open(os.path.join(ROOT, "results", "benchmark.json"), "w") as f:
        json.dump(out, f, indent=2)

    def cell(v, fmt):
        return "n/a" if v is None else format(v, fmt)

    lines = ["| Condition | Method | Success | Mean cycle time (s) | Mean placement error (mm) |",
             "|---|---|---|---|---|"]
    for condition, res in out.items():
        for name in ["classical", "classical_feedback", "learned"]:
            r = res[name]
            lines.append(f"| {condition} | {LABELS[name]} | {r['success_rate'] * 100:.0f}% "
                         f"({round(r['success_rate'] * r['episodes'])}/{r['episodes']}) "
                         f"| {cell(r['mean_time_s'], '.2f')} | {cell(r['mean_place_err_mm'], '.2f')} |")
    table = "\n".join(lines)
    with open(os.path.join(ROOT, "results", "results.md"), "w") as f:
        f.write(table + "\n")
    print(table)
    print(f"\ncamera position error (mean): {out['nominal']['perception_mean_err_mm']:.2f} mm")

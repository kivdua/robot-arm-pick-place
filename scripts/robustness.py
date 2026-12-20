"""How does each method cope with a noisy estimate of where the cube is?

Gaussian noise is added to every cube position estimate: each camera detection
for the classical pipelines, and every 20 Hz observation for the learned policy.
Writes results/robustness.json and media/robustness.png.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from arm.controller import run_classical
from arm.policy import MLP, rollout
from arm.sim import PickPlaceEnv

ROOT = os.path.join(os.path.dirname(__file__), "..")
LEVELS_MM = [0, 1, 2, 3, 4, 6, 8]
METHODS = {"classical": "Classical, open loop", "classical_feedback": "Classical, camera feedback",
           "learned": "Learned policy"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    args = ap.parse_args()

    env = PickPlaceEnv()
    net = MLP.load(os.path.join(ROOT, "results", "policy.npz"))
    out = {"noise_mm": LEVELS_MM, "episodes": args.episodes, "success_rate": {m: [] for m in METHODS}}
    for mm in LEVELS_MM:
        for method in METHODS:
            wins = 0
            for seed in range(args.episodes):
                env.reset(seed)
                rng = np.random.default_rng(50_000 + seed)
                if method == "learned":
                    wins += rollout(env, net.act_fn(), noise_std=mm / 1000, rng=rng)[0]["success"]
                else:
                    wins += run_classical(env, feedback=method.endswith("feedback"),
                                          noise_std=mm / 1000, rng=rng)["success"]
            out["success_rate"][method].append(wins / args.episodes)
            print(f"noise {mm} mm  {method:20s} {wins}/{args.episodes}", flush=True)

    with open(os.path.join(ROOT, "results", "robustness.json"), "w") as f:
        json.dump(out, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    styles = {"classical": ("#4c6a92", "o"), "classical_feedback": ("#e08a1e", "s"), "learned": ("#3a9b5c", "^")}
    for method, name in METHODS.items():
        colour, marker = styles[method]
        ax.plot(LEVELS_MM, [100 * v for v in out["success_rate"][method]], marker=marker,
                color=colour, label=name, linewidth=2)
    ax.set_xlabel("Cube position noise, standard deviation (mm)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title(f"Robustness to perception noise ({args.episodes} episodes per point)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "media", "robustness.png"))
    print("saved media/robustness.png")

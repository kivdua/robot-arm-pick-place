"""Train the learned policy with DAgger (dataset aggregation).

Round 0 copies the teacher. In later rounds the network drives, so it visits the
states its own mistakes lead to, and the teacher labels those states with the
correct action. Plain behaviour cloning never sees those states.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from arm.policy import MLP, featurise, get_state, rollout, teacher
from arm.sim import PickPlaceEnv

ROOT = os.path.join(os.path.dirname(__file__), "..")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    env = PickPlaceEnv()
    seed = 100_000                                   # training seeds never overlap the benchmark's
    X_all, Y_all, log = [], [], []
    n_in = len(featurise(get_state(env)))
    net = MLP([n_in, 256, 256, 5])

    for rnd in range(args.rounds + 1):
        driver = teacher if rnd == 0 else net.act_fn()
        wins = 0
        for _ in range(args.episodes):
            res, X, Y = rollout(env.reset(seed), driver, label_fn=teacher)
            seed += 1
            wins += res["success"]
            if len(X):
                X_all.append(X); Y_all.append(Y)
        X, Y = np.vstack(X_all), np.vstack(Y_all)
        who = "teacher" if rnd == 0 else "policy"
        print(f"round {rnd}: {who} success {wins}/{args.episodes}, dataset {len(X)} samples")
        log.append({"round": rnd, "driver": who, "success_rate": wins / args.episodes,
                    "dataset_size": int(len(X))})
        net.fit(X, Y, epochs=args.epochs, lr=1e-3 if rnd == 0 else 5e-4, seed=rnd)

    net.save(os.path.join(ROOT, "results", "policy.npz"))
    with open(os.path.join(ROOT, "results", "training_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("saved results/policy.npz")

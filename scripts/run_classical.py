"""Run one classical pick-and-place episode and print what happened."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from arm.controller import run_classical
from arm.sim import PickPlaceEnv

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    env = PickPlaceEnv().reset(args.seed)
    for k, v in run_classical(env).items():
        print(f"{k:22s} {v}")

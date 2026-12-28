"""Run every configuration for one detector, seed by seed (finished runs are skipped).

Seed 1 of all configurations runs first, so a complete first pass of the transfer
matrix exists early; seeds 2 and 3 follow.

    python scripts/run_all.py --detector lcnn
    python scripts/run_all.py --detector lcnn --seeds 1 --configs clean all
Extra arguments after -- are passed to train.py, e.g. -- --bs 16
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

CONFIGS = ["clean", "all", "no_NB", "no_WB", "no_VOIP", "no_MEDIA", "all_pl", "no_NB_bw"]
TRAIN = Path(__file__).resolve().parent / "train.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    args, extra = ap.parse_known_args()
    extra = [a for a in extra if a != "--"]
    t0 = time.time()
    for seed in args.seeds:
        for cfg in args.configs:
            cmd = [sys.executable, str(TRAIN), "--detector", args.detector,
                   "--config", cfg, "--seed", str(seed), *extra]
            print(f"\n=== {args.detector} {cfg} seed {seed} | elapsed {(time.time()-t0)/3600:.1f} h ===", flush=True)
            if subprocess.call(cmd) != 0:
                raise SystemExit(f"run failed: {' '.join(cmd)} (re-run this script to resume)")
    print(f"\nall runs finished in {(time.time()-t0)/3600:.1f} h")


if __name__ == "__main__":
    main()

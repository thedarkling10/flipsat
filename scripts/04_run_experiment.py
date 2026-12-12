"""Experiments A, B, C. Writes results/experiment_<mode>.csv and results/clean_formats.csv.

Quick first pass: python scripts/04_run_experiment.py --trials 5 --trials-bitpos 3 --tag _quick
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time

import pandas as pd
import torch

import config
from src.data import get_split_tensors, load_norm, load_split, normalize
from src.experiment import run_sweep
from src.model import SmallCNN

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["k", "ber", "bitpos", "all"], default="all")
    ap.add_argument("--trials", type=int, default=None, help="override N_TRIALS")
    ap.add_argument("--trials-bitpos", type=int, default=None)
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. _quick)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    classes = load_split()["classes"]
    model = SmallCNN(len(classes)).to(device)
    model.load_state_dict(torch.load(config.CHECKPOINT, map_location=device))
    Xte, yte = get_split_tensors("test", device)
    Xte_norm = normalize(Xte, load_norm())

    modes = ["k", "ber", "bitpos"] if args.mode == "all" else [args.mode]
    t0 = time.time()
    for mode in modes:
        rows, clean = run_sweep(model, Xte_norm, yte, classes, modes=[mode],
                                n_trials=args.trials, n_trials_bitpos=args.trials_bitpos)
        out = config.RESULTS_DIR / f"experiment_{mode}{args.tag}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"-> {out} ({len(rows)} trials)")
    pd.DataFrame(clean).to_csv(config.RESULTS_DIR / f"clean_formats{args.tag}.csv", index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min")

"""H5: range-check mitigation (PREREGISTRATION.md, addendum A).

Re-runs experiments A (equal k) and C (bit position) with the same fault patterns.
Every trial is evaluated twice on the same device, without and with the range
check, so the comparison is paired. Writes results/mitigation_<mode>.csv.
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
    ap.add_argument("--mode", choices=["k", "bitpos", "all"], default="all")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--trials-bitpos", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    classes = load_split()["classes"]
    model = SmallCNN(len(classes)).to(device)
    model.load_state_dict(torch.load(config.CHECKPOINT, map_location=device))
    Xte, yte = get_split_tensors("test", device)
    Xte_norm = normalize(Xte, load_norm())

    modes = ["k", "bitpos"] if args.mode == "all" else [args.mode]
    t0 = time.time()
    for mode in modes:
        rows, _ = run_sweep(model, Xte_norm, yte, classes, modes=[mode], n_trials=args.trials,
                            n_trials_bitpos=args.trials_bitpos, paired_protect=True)
        out = config.RESULTS_DIR / f"mitigation_{mode}{args.tag}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"-> {out} ({len(rows)} trials)")
    print(f"done in {(time.time() - t0) / 60:.1f} min")

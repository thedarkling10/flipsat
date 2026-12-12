"""Train the FP32 SmallCNN baseline and save the checkpoint."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import torch

import config
from src.data import get_split_tensors, load_norm, load_split
from src.model import SmallCNN, count_params
from src.train import accuracy, train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    norm, classes = load_norm(), load_split()["classes"]
    Xtr, ytr = get_split_tensors("train", device)
    Xva, yva = get_split_tensors("val", device)
    Xte, yte = get_split_tensors("test", device)

    model = SmallCNN(len(classes)).to(device)
    print("params:", count_params(model))
    model, best_val = train(model, Xtr, ytr, Xva, yva, norm, epochs=args.epochs,
                            log_path=config.RESULTS_DIR / "train_log.csv")
    test_acc = accuracy(model, Xte, yte, norm)
    torch.save(model.state_dict(), config.CHECKPOINT)
    summary = {"best_val_acc": best_val, "test_acc": test_acc, "epochs": args.epochs,
               "params": count_params(model), "device": device}
    (config.RESULTS_DIR / "baseline.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"saved -> {config.CHECKPOINT}")

"""Illustrative figures for the paper and slides (not used by the analysis).

fig0_eurosat.png: one test image per class, keep classes framed in green.
fig6_demo.png: the same test images classified by the clean FP32 model, after one
bit-30 flip, and after the same flip with the range check.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src.data import get_split_tensors, load_arrays, load_norm, load_split, normalize
from src.evaluate import predict
from src.experiment import FaultInjector, trial_rng
from src.bitflip import sample_bits_at_position
from src.model import SmallCNN

OUT = Path(__file__).resolve().parent / "figures"
GREEN, GREY, RED = "#1b7f4b", "#666666", "#c0392b"
SHORT = {"HerbaceousVegetation": "HerbaceousVeg."}


def short(name):
    return SHORT.get(name, name)


def sample_grid(X, y, test, classes, keep):
    fig, ax = plt.subplots(2, 5, figsize=(10, 5.0), gridspec_kw={"hspace": 0.45, "wspace": 0.08})
    for c, a in enumerate(ax.flat):
        i = test[y[test] == c][3]
        a.imshow(X[i])
        a.set_xticks([])
        a.set_yticks([])
        k = classes[c] in keep
        a.set_title(f"{short(classes[c])}\n({'keep' if k else 'discard'})", fontsize=11,
                    color=GREEN if k else GREY, fontweight="bold" if k else "normal")
        for s in a.spines.values():
            s.set_edgecolor(GREEN if k else "#bbbbbb")
            s.set_linewidth(3 if k else 1)
    fig.savefig(OUT / "fig0_eurosat.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def find_critical_flip(model, inj, Xn, y):
    for trial in range(200):
        flips = sample_bits_at_position(inj.space, 30, 1, trial_rng("bitpos", "fp32", 30, trial))
        inj.load(flips)
        acc = (predict(model, Xn) == y).mean()
        if acc < 0.3:
            return flips, acc
    raise RuntimeError("no critical flip found")


def demo(X, y, test, classes, keep):
    model = SmallCNN(len(classes))
    model.load_state_dict(torch.load(config.CHECKPOINT, map_location="cpu"))
    model.eval()
    Xte, yte = get_split_tensors("test")
    Xn = normalize(Xte, load_norm())
    yt = yte.numpy()

    inj = FaultInjector(model, "fp32")
    inj.load()
    clean = predict(model, Xn)
    flips, acc_bad = find_critical_flip(model, inj, Xn, yt)
    bad = predict(model, Xn)
    inj.load(flips, protect=True)
    fixed = predict(model, Xn)
    acc_clean, acc_fixed = (clean == yt).mean(), (fixed == yt).mean()
    print(f"accuracy: clean {acc_clean:.3f}, one bit-30 flip {acc_bad:.3f}, with check {acc_fixed:.3f}")

    picks = []
    for c in range(len(classes)):
        idx = np.where((yt == c) & (clean == c))[0]
        picks.append(idx[3])
    picks = picks[:10]

    rows = [("Clean FP32", clean, acc_clean), ("One bit-30 flip", bad, acc_bad),
            ("Same flip + range check", fixed, acc_fixed)]
    fig, ax = plt.subplots(3, len(picks), figsize=(1.55 * len(picks), 6.2),
                           gridspec_kw={"hspace": 0.55, "wspace": 0.06})
    for r, (label, pred, acc) in enumerate(rows):
        for j, i in enumerate(picks):
            a = ax[r, j]
            a.imshow(X[test[i]])
            a.set_xticks([])
            a.set_yticks([])
            p = pred[i]
            name = "invalid" if p < 0 else short(classes[p])
            ok = p == yt[i]
            a.set_title(name, fontsize=8, color=GREEN if ok else RED, fontweight="bold")
            for s in a.spines.values():
                s.set_edgecolor(GREEN if ok else RED)
                s.set_linewidth(2.5)
        ax[r, 0].set_ylabel(f"{label}\nacc {acc:.0%}", fontsize=9, rotation=0, ha="right", va="center")
    fig.savefig(OUT / "fig6_demo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    X, y, _ = load_arrays()
    split = load_split()
    classes, test = split["classes"], np.array(split["test"])
    keep = set(config.KEEP_CLASSES)
    sample_grid(X, y, test, classes, keep)
    demo(X, y, test, classes, keep)

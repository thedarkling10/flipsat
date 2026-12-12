import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

COLORS = {"fp32": "#d1495b", "fp16": "#edae49", "int8": "#00798c"}
LABELS = {"fp32": "FP32", "fp16": "FP16", "int8": "INT8"}


def rows_of(table, fmt):
    return table[table.fmt == fmt].sort_values("point")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def accuracy_curves(summary, xlabel, title, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    for fmt in config.FORMATS:
        s, c = rows_of(summary, fmt), COLORS[fmt]
        left.plot(s.point, s.acc_mean, "-o", ms=4, color=c, label=LABELS[fmt])
        left.fill_between(s.point, s.acc_ci_lo, s.acc_ci_hi, color=c, alpha=0.2)
        left.plot(s.point, s.acc_p5, "--", lw=1, color=c)
        right.plot(s.point, s.changed_mean * 100, "-o", ms=4, color=c, label=LABELS[fmt])
    left.axhline(0.1, color="grey", lw=0.8, ls=":", label="chance level")
    left.set_ylabel("test accuracy")
    left.set_title("solid: mean (95% CI)   dashed: 5th percentile", fontsize=9)
    right.set_ylabel("changed decisions vs clean model (%)")
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    save(fig, path)


def bit_position(summary, path):
    parts = {"fp32": "sign 31 | exponent 30-23 | mantissa 22-0",
             "fp16": "sign 15 | exponent 14-10 | mantissa 9-0",
             "int8": "sign 7 | value 6-0"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, fmt in zip(axes, config.FORMATS):
        s = rows_of(summary, fmt)
        ax.bar(s.point, s.acc_drop * 100, color=COLORS[fmt])
        ax.set_title(f"{LABELS[fmt]}\n{parts[fmt]}", fontsize=9)
        ax.set_xlabel("flipped bit position (0 = least significant)")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("mean accuracy drop, one flip (pp)")
    save(fig, path)


def triage(summary_k, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    for fmt in config.FORMATS:
        s = rows_of(summary_k, fmt)
        ax.plot(s.point, s.missed_keep_mean * 100, "-o", ms=4, color=COLORS[fmt], label=LABELS[fmt])
    ax.set_xscale("log")
    ax.set_xlabel("number of flipped bits k")
    ax.set_ylabel("'keep' images sent to discard (%)")
    ax.set_title("Triage: missed infrastructure / water scenes")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    save(fig, path)


def mitigation(summary, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    for fmt in config.FORMATS:
        s, c = rows_of(summary, fmt), COLORS[fmt]
        label = f"{LABELS[fmt]} + range check"
        left.plot(s.point, s.acc, ":", lw=1.2, color=c)
        left.plot(s.point, s.rc_acc, "-o", ms=4, color=c, label=label)
        left.fill_between(s.point, s.rc_ci_lo, s.rc_ci_hi, color=c, alpha=0.2)
        right.plot(s.point, s.missed_keep * 100, ":", lw=1.2, color=c)
        right.plot(s.point, s.rc_missed_keep * 100, "-o", ms=4, color=c, label=label)
    left.set_ylabel("test accuracy")
    left.set_title("solid: with range check (95% CI)   dotted: without", fontsize=9)
    right.set_ylabel("'keep' images sent to discard (%)")
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlabel("number of flipped bits k")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Range-check mitigation (paired, same fault patterns)")
    save(fig, path)

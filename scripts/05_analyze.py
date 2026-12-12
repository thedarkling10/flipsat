"""Tables, hypothesis verdicts (results/hypotheses.md) and figures from the result CSVs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import numpy as np
import pandas as pd

import config
from src import plots
from src.stats import combine, decide, diff_ci, mean_ci

R = config.RESULTS_DIR
FIG = config.FIG_DIR
PAIRS = [("fp32", "fp16"), ("fp16", "int8"), ("fp32", "int8")]


def summarize(df) -> pd.DataFrame:
    rows = []
    for (fmt, point), g in df.groupby(["fmt", "point"], sort=False):
        clean = g.clean_acc.iloc[0]
        mean, lo, hi = mean_ci(g.acc)
        rows.append({
            "fmt": fmt, "point": point, "trials": len(g), "mean_flips": g.n_flips.mean(),
            "clean_acc": clean, "acc_mean": mean, "acc_ci_lo": lo, "acc_ci_hi": hi,
            "acc_p5": np.percentile(g.acc, 5), "acc_drop": clean - mean,
            "critical_rate": g.critical.mean(), "invalid_mean": g.invalid.mean(),
            "changed_mean": g.changed.mean(), "missed_keep_mean": g.missed_keep.mean(),
            "false_keep_mean": g.false_keep.mean(), "macro_f1_mean": g.macro_f1.mean(),
        })
    return pd.DataFrame(rows)


def differences(df) -> pd.DataFrame:
    """Mean accuracy difference between formats at every grid point, with 95% CI."""
    rows = []
    for point, g in df.groupby("point", sort=False):
        acc = {f: g[g.fmt == f].acc.values for f in config.FORMATS}
        largest_drop = max(g[g.fmt == f].clean_acc.iloc[0] - acc[f].mean() for f in config.FORMATS)
        for a, b in PAIRS:
            d, lo, hi = diff_ci(acc[a], acc[b])
            rows.append({"point": point, "pair": f"{a}-{b}", "diff": d, "ci_lo": lo, "ci_hi": hi,
                         "informative": largest_drop > 0.01})
    return pd.DataFrame(rows)


def ordering_test(diff, title) -> list:
    """H1 / H2: FP32 below FP16 and FP16 below INT8 at most informative points."""
    lines, verdicts = [], []
    for pair in ["fp32-fp16", "fp16-int8"]:
        d = diff[(diff.pair == pair) & diff.informative]
        below, above = int((d.ci_hi < 0).sum()), int((d.ci_lo > 0).sum())
        v = decide(below, above, len(d), want="below")
        verdicts.append(v)
        lines.append(f"- {pair}: {v} (CI below 0 at {below}/{len(d)} informative points, "
                     f"above 0 at {above}/{len(d)})")
    return [f"## {title}: **{combine(verdicts)}**"] + lines + [""]


def h3_test(bitpos) -> list:
    lines = ["## H3 (mechanism)"]
    for fmt, top_bit in [("fp32", 30), ("fp16", 14)]:
        s = bitpos[bitpos.fmt == fmt]
        drops = s.acc_drop.clip(lower=0)
        share = drops[s.point == top_bit].sum() / drops.sum()
        lines.append(f"- {fmt.upper()}: bit {top_bit} = {share:.1%} of the total drop, "
                     f"{s[s.point == top_bit].acc_drop.iloc[0] * 100:.1f} pp per flip "
                     f"-> {'supported' if share > 0.9 else 'not supported'}")
    s = bitpos[bitpos.fmt == "int8"]
    lines.append(f"- INT8 (no preregistered rule): largest |drop| over all bits = "
                 f"{s.acc_drop.abs().max() * 100:.3f} pp, i.e. no measurable damage at any bit; "
                 f"the predicted growth with bit significance is not observed")
    per_flip = bitpos.groupby("fmt").acc_drop.mean() * 100
    lines.append("- expected drop per random flip (mean over bit positions): " +
                 ", ".join(f"{f.upper()} {per_flip[f]:.2f} pp" for f in config.FORMATS))
    return lines + [""]


def h4_report(summary_k) -> list:
    lines = ["## H4 (triage, exploratory)"]
    for fmt in config.FORMATS:
        s = summary_k[summary_k.fmt == fmt].sort_values("point").iloc[-1]
        lines.append(f"- {fmt.upper()}: 'keep' images sent to discard at k={int(s.point)}: "
                     f"{s.missed_keep_mean:.1%}")
    return lines + [""]


def mitigation_summary(mk) -> pd.DataFrame:
    rows = []
    for (fmt, point), g in mk.groupby(["fmt", "point"], sort=False):
        gain, gain_lo, gain_hi = mean_ci(g.rc_acc - g.acc)
        _, rc_lo, rc_hi = mean_ci(g.rc_acc)
        rows.append({"fmt": fmt, "point": point, "acc": g.acc.mean(), "rc_acc": g.rc_acc.mean(),
                     "rc_ci_lo": rc_lo, "rc_ci_hi": rc_hi, "rc_p5": np.percentile(g.rc_acc, 5),
                     "gain": gain, "gain_lo": gain_lo, "gain_hi": gain_hi,
                     "critical": g.critical.mean(), "rc_critical": g.rc_critical.mean(),
                     "missed_keep": g.missed_keep.mean(), "rc_missed_keep": g.rc_missed_keep.mean(),
                     "informative": g.clean_acc.iloc[0] - g.acc.mean() > 0.01})
    return pd.DataFrame(rows)


def reproduction_check(new_file, old_file) -> str:
    if not old_file.exists():
        return "n/a"
    new =pd.read_csv(new_file).set_index(["fmt", "point", "trial"]).acc
    old = pd.read_csv(old_file).set_index(["fmt", "point", "trial"]).acc
    same = ((new - old.reindex(new.index)).abs() < 1e-12).groupby(level="fmt").mean()
    return ", ".join(f"{f.upper()} {same[f]:.1%}" for f in config.FORMATS)


def h5_test(mk, mb, tag) -> list:
    s = mitigation_summary(mk)
    s.to_csv(R / f"summary_mitigation_k{tag}.csv", index=False)
    plots.mitigation(s, FIG / f"fig5_mitigation{tag}.png")
    lines = ["## H5 (range check, addendum A)",
             "Trials identical to the original sweep (unprotected half): "
             f"k: {reproduction_check(R / f'mitigation_k{tag}.csv', R / f'experiment_k{tag}.csv')}; "
             f"bit position: {reproduction_check(R / f'mitigation_bitpos{tag}.csv', R / f'experiment_bitpos{tag}.csv')}"]
    verdicts = []
    for fmt in ["fp32", "fp16"]:
        t = s[(s.fmt == fmt) & s.informative]
        above, below = int((t.gain_lo > 0).sum()), int((t.gain_hi < 0).sum())
        v = decide(below, above, len(t), want="above")
        verdicts.append(v)
        lines.append(f"- H5a {fmt.upper()}: {v} (gain CI above 0 at {above}/{len(t)} informative k)")
    lines.append(f"- H5a overall: **{combine(verdicts)}**")
    for fmt in config.FORMATS:
        t = s[s.fmt == fmt].sort_values("point").iloc[-1]
        lines.append(f"  - {fmt.upper()} at k={int(t.point)}: accuracy {t.acc:.3f} -> {t.rc_acc:.3f} "
                     f"(gain {t.gain * 100:+.1f} pp, CI {t.gain_lo * 100:+.1f} to {t.gain_hi * 100:+.1f}); "
                     f"'keep' sent to discard {t.missed_keep:.1%} -> {t.rc_missed_keep:.1%}")
    ok = []
    for fmt, bit in [("fp32", 30), ("fp16", 14)]:
        g = mb[(mb.fmt == fmt) & (mb.point == bit)]
        before = (g.clean_acc - g.acc).mean() * 100
        after = (g.clean_acc - g.rc_acc).mean() * 100
        ok.append(after < 1.0)
        lines.append(f"- H5b {fmt.upper()} bit {bit}: {before:.1f} pp -> {after:.2f} pp per flip")
    lines.append(f"- H5b: **{'supported' if all(ok) else 'not supported'}**")
    return lines + [""]


def device_note(experiment_bitpos, mitigation_bitpos) -> list:
    """FP32 bit 30 measured on two devices with the same fault patterns."""
    lines = ["## Note: FP32 bit 30 on two devices (same fault patterns)"]
    for name, df in [("original sweep (Colab T4 GPU)", experiment_bitpos),
                     ("mitigation run (CPU)", mitigation_bitpos)]:
        g = df[(df.fmt == "fp32") & (df.point == 30)]
        lines.append(f"- {name}: drop {(g.clean_acc - g.acc).mean() * 100:.1f} pp, "
                     f"critical {g.critical.mean():.0%}, NaN/Inf outputs {g.invalid.mean():.0%}")
    return lines + [""]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="suffix of the CSV files, e.g. _quick")
    tag = ap.parse_args().tag
    FIG.mkdir(parents=True, exist_ok=True)
    report = ["# FlipSat: hypothesis checks", "", "Decision rules: PREREGISTRATION.md.", ""]
    raw, summary = {}, {}

    for mode in ["k", "ber", "bitpos"]:
        f = R / f"experiment_{mode}{tag}.csv"
        if f.exists():
            raw[mode] = pd.read_csv(f)
            summary[mode] = summarize(raw[mode])
            summary[mode].to_csv(R / f"summary_{mode}{tag}.csv", index=False)

    if "k" in raw:
        diff = differences(raw["k"])
        diff.to_csv(R / f"differences_k{tag}.csv", index=False)
        report += ordering_test(diff, "H1 (equal number of flips)")
        report += h4_report(summary["k"])
        plots.accuracy_curves(summary["k"], "number of flipped bits k", "Equal number of flips",
                              FIG / f"fig1_acc_vs_k{tag}.png")
        plots.triage(summary["k"], FIG / f"fig4_triage{tag}.png")
    if "ber" in raw:
        diff = differences(raw["ber"])
        diff.to_csv(R / f"differences_ber{tag}.csv", index=False)
        report += ordering_test(diff, "H2 (equal bit-error rate)")
        plots.accuracy_curves(summary["ber"], "per-bit error rate", "Equal bit-error rate",
                              FIG / f"fig2_acc_vs_ber{tag}.png")
    if "bitpos" in raw:
        report += h3_test(summary["bitpos"])
        plots.bit_position(summary["bitpos"], FIG / f"fig3_bit_position{tag}.png")

    mk, mb = R / f"mitigation_k{tag}.csv", R / f"mitigation_bitpos{tag}.csv"
    if mk.exists() and mb.exists():
        mitigation_bitpos = pd.read_csv(mb)
        report += h5_test(pd.read_csv(mk), mitigation_bitpos, tag)
        if "bitpos" in raw:
            report += device_note(raw["bitpos"], mitigation_bitpos)

    (R / f"hypotheses{tag}.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))

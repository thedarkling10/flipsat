import numpy as np
import config


def bootstrap_means(x, rng) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    picks = rng.integers(0, len(x), size=(config.BOOTSTRAP, len(x)))
    return x[picks].mean(axis=1)


def mean_ci(x) -> tuple:
    means = bootstrap_means(x, np.random.default_rng(config.SEED))
    return float(np.mean(x)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def diff_ci(a, b) -> tuple:
    rng = np.random.default_rng(config.SEED)
    diffs = bootstrap_means(a, rng) - bootstrap_means(b, rng)
    return (float(np.mean(a) - np.mean(b)),
            float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))


def decide(n_ci_below_zero: int, n_ci_above_zero: int, n_points: int, want="below") -> str:
    if n_points == 0:
        return "inconclusive"
    good = n_ci_below_zero if want == "below" else n_ci_above_zero
    bad = n_ci_above_zero if want == "below" else n_ci_below_zero
    if good > n_points / 2:
        return "supported"
    if bad > n_points / 2:
        return "contradicted"
    return "inconclusive"


def combine(verdicts) -> str:
    verdicts = list(verdicts)
    if all(v == "supported" for v in verdicts):
        return "supported"
    if any(v == "contradicted" for v in verdicts):
        return "contradicted"
    return "inconclusive"

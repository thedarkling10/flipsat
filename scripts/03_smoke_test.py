"""End-to-end check on random data, no download needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import config
from src.bitflip import sample_bits
from src.data import normalize
from src.evaluate import predict
from src.experiment import FastEvaluator, FaultInjector, run_sweep
from src.model import SmallCNN, count_params
from src.train import train

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


def check_fast_evaluator(model, X_norm):
    for fmt in config.FORMATS:
        inj = FaultInjector(model, fmt)
        inj.load()
        fast = FastEvaluator(model, X_norm)
        for seed in range(20):
            flips = sample_bits(inj.space.total_bits, 1 + seed % 5, np.random.default_rng(seed))
            for protect in (False, True):
                inj.load(flips, protect=protect)
                fast_pred = fast.predict(inj.first_tensor_hit(flips))
                assert np.array_equal(fast_pred, predict(model, X_norm)), (fmt, seed, protect)
        inj.load()
    print("fast evaluator == full forward pass: OK")


if __name__ == "__main__":
    torch.manual_seed(0)
    X = torch.randint(0, 256, (200, 3, 64, 64), dtype=torch.uint8)
    y = torch.randint(0, 10, (200,))
    norm = {"mean": [0.5] * 3, "std": [0.25] * 3}
    model = SmallCNN(10)
    print("params:", count_params(model))
    model, _ = train(model, X[:150], y[:150], X[150:], y[150:], norm, epochs=1)
    X_test = normalize(X[150:], norm)

    check_fast_evaluator(model, X_test)

    rows, clean = run_sweep(model, X_test, y[150:], CLASSES, modes=["k", "ber", "bitpos"],
                            n_trials=2, n_trials_bitpos=1)
    expected = 3 * 2 * (len(config.K_GRID) + len(config.BER_GRID)) + sum(config.BITS.values())
    assert len(clean) == 3 and len(rows) == expected, (len(rows), expected)
    assert all(0.0 <= r["acc"] <= 1.0 for r in rows)

    paired, _ = run_sweep(model, X_test, y[150:], CLASSES, modes=["k"], n_trials=2,
                          paired_protect=True)
    assert [r["acc"] for r in paired] == [r["acc"] for r in rows if r["mode"] == "k"]
    assert all(0.0 <= r["rc_acc"] <= 1.0 for r in paired)
    print("paired range-check run: OK")
    print(f"smoke test OK: {len(rows)} trials")

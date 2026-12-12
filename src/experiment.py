import time

import numpy as np
import torch

import config
from src.bitflip import BitSpace, apply_flips, sample_ber, sample_bits, sample_bits_at_position
from src.evaluate import metrics, predict, run_in_batches, to_predictions
from src.formats import decode, encode, range_bound, range_check
from src.model import eligible_param_names

MODE_ID = {"k": 1, "ber": 2, "bitpos": 3}


class FaultInjector:

    def __init__(self, model, fmt: str):
        params = dict(model.named_parameters())
        self.params = [params[n] for n in eligible_param_names(model)]
        self.stored = [encode(p.detach().cpu().numpy(), fmt) for p in self.params]
        self.bounds = [range_bound(s) for s in self.stored]
        self.space = BitSpace([s.data for s in self.stored])

    def load(self, flips=(), protect=False):
        """Write the weights, with `flips` applied; protect=True adds the range check."""
        datas = apply_flips([s.data for s in self.stored], self.space, flips)
        with torch.no_grad():
            for p, s, d, bound in zip(self.params, self.stored, datas, self.bounds):
                w = decode(s, d)
                if protect:
                    w = range_check(w, bound)
                p.copy_(torch.from_numpy(w).to(p.device))

    def first_tensor_hit(self, flips) -> int:
        return min(self.space.split(flips))


class FastEvaluator:

    def __init__(self, model, X_norm):
        model.eval()
        self.stages = model.stages()
        self.stage_inputs = []
        x = X_norm
        for stage in self.stages:
            self.stage_inputs.append(x)
            x = run_in_batches(stage, x)

    def predict(self, first_changed_stage: int) -> np.ndarray:
        x = self.stage_inputs[first_changed_stage]
        for stage in self.stages[first_changed_stage:]:
            x = run_in_batches(stage, x)
        return to_predictions(x)


def trial_rng(mode: str, fmt: str, point_idx: int, trial: int) -> np.random.Generator:
    return np.random.default_rng([config.SEED, MODE_ID[mode], config.FORMATS.index(fmt), point_idx, trial])


def draw_flips(space: BitSpace, mode: str, point, rng) -> np.ndarray:
    if mode == "k":
        return sample_bits(space.total_bits, int(point), rng)
    if mode == "ber":
        return sample_ber(space, float(point), rng)
    if mode == "bitpos":
        return sample_bits_at_position(space, int(point), 1, rng)
    raise ValueError(mode)


def grid_for(mode: str, fmt: str) -> list:
    if mode == "k":
        return config.K_GRID
    if mode == "ber":
        return config.BER_GRID
    return list(range(config.BITS[fmt]))


class Trial:

    def __init__(self, inj, fast, y, ref, classes, keep_ids, clean):
        self.inj, self.fast = inj, fast
        self.y, self.ref, self.classes, self.keep_ids, self.clean = y, ref, classes, keep_ids, clean

    def score(self, flips, protect=False) -> dict:
        if len(flips) == 0:
            return dict(self.clean)
        self.inj.load(flips, protect=protect)
        pred = self.fast.predict(self.inj.first_tensor_hit(flips))
        return metrics(pred, self.y, self.ref, self.classes, self.keep_ids)


def run_sweep(model, X_test_norm, y_test, classes, modes, n_trials=None,
              n_trials_bitpos=None, paired_protect=False):
    y = y_test.cpu().numpy()
    keep_ids = [classes.index(c) for c in config.KEEP_CLASSES]
    fp32_weights = {k: v.clone() for k, v in model.state_dict().items()}
    rows, clean_rows = [], []

    for fmt in config.FORMATS:
        model.load_state_dict(fp32_weights)
        inj = FaultInjector(model, fmt)
        inj.load()
        ref = predict(model, X_test_norm)
        clean = metrics(ref, y, ref, classes, keep_ids)
        clean_rows.append({"fmt": fmt, "eligible_bits": inj.space.total_bits, **clean})
        print(f"[{fmt}] clean acc {clean['acc']:.4f}  eligible bits {inj.space.total_bits:,}")

        fast = FastEvaluator(model, X_test_norm)
        assert np.array_equal(fast.predict(0), ref), "fast evaluator differs from full pass"
        if paired_protect:
            inj.load(protect=True)
            assert np.array_equal(predict(model, X_test_norm), ref), "range check changed clean model"
        trial = Trial(inj, fast, y, ref, classes, keep_ids, clean)

        for mode in modes:
            if mode == "bitpos":
                trials = n_trials_bitpos or config.N_TRIALS_BITPOS
            else:
                trials = n_trials or config.N_TRIALS
            t0 = time.time()
            for pi, point in enumerate(grid_for(mode, fmt)):
                for t in range(trials):
                    flips = draw_flips(inj.space, mode, point, trial_rng(mode, fmt, pi, t))
                    row = {"mode": mode, "fmt": fmt, "point": point, "trial": t,
                           "n_flips": len(flips), "clean_acc": clean["acc"]}
                    row.update(trial.score(flips))
                    if paired_protect:
                        protected = trial.score(flips, protect=True)
                        row.update({f"rc_{k}": v for k, v in protected.items()})
                    rows.append(row)
                print(f"  [{fmt}/{mode}] point {point} done ({time.time() - t0:.0f}s)")
        inj.load()

    model.load_state_dict(fp32_weights)
    return rows, clean_rows

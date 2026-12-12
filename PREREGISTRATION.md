# FlipSat: preregistration

**Written:** 7 December 2026, before any bit-flip result was produced.
**Status:** fixed. Any later change is listed under *Deviations* at the end, with
its date and reason.

## 1. Research question

On EuroSAT (Sentinel-2 RGB), how do random bit-flips in the stored weights of a
small on-board classifier change its accuracy and its decisions when the weights
are stored as FP32, FP16 or INT8, compared with the clean model?

## 2. Hypotheses

- **H1 (equal number of flips).** For the same number of flipped bits *k*, the
  damage is ordered FP32 > FP16 > INT8. Damage means a lower mean test accuracy,
  a lower 5th-percentile accuracy and a higher critical-failure rate.
  *Reason:* a flip in a float exponent bit can make a weight huge (FP32 up to
  ~10^38, FP16 capped at 65,504), while an INT8 flip is bounded by the
  quantization scale.
- **H2 (equal bit-error rate).** At the same per-bit error rate, the gap between
  FP32 and INT8 is larger than at equal *k*, because FP32 stores 4x as many bits
  and therefore receives ~4x as many flips.
- **H3 (mechanism).** In FP32 and FP16, almost all of the damage comes from the
  most significant exponent bit; flips in mantissa bits are close to harmless. In
  INT8 the damage grows with bit significance and is largest for the top bits.
- **H4 (triage, exploratory).** The rate at which "keep" images (Highway,
  Industrial, Residential, River, SeaLake) are wrongly sent to "discard" follows
  the same ordering as accuracy. This one is exploratory: no direction is claimed
  as confirmed if it fails.

## 3. Data

- EuroSAT RGB (Helber et al., 2019): 27,000 Sentinel-2 patches, 64x64 px,
  10 land-cover classes. Loaded through `torchvision.datasets.EuroSAT`.
- Stratified split 70 / 15 / 15 (train / val / test), seed 42, saved to
  `results/split.json` and never regenerated.
- Normalization: per-channel mean and standard deviation on the training split only.
- All reported numbers use the **test** split. The validation split is used only
  for picking the best training epoch.

## 4. Model

- SmallCNN: 4 conv blocks (3x3 conv, BatchNorm, ReLU, 2x2 max-pool after the first
  three), global average pooling and one linear layer. About 98k parameters.
- Trained once in FP32 (Adam, cosine learning rate, random flips and 90-degree
  rotations), best epoch chosen by validation accuracy. All three formats come
  from this single checkpoint.

## 5. Storage formats

| Format | Bits per weight | How it is stored |
|---|---|---|
| FP32 | 32 | IEEE-754 single precision, unchanged |
| FP16 | 16 | IEEE-754 half precision (`float16` cast) |
| INT8 | 8 | symmetric per-tensor quantization: `q = round(w / s)`, `s = max|w| / 127`, two's complement |

Inference always runs in FP32 after decoding the stored weights. This isolates
**weight-memory corruption**; activations are not quantized.

## 6. Fault model

- Eligible memory: conv and linear weight tensors (`ndim >= 2`). Biases and
  BatchNorm parameters are not flipped (they are under 1% of the parameters).
- A flip is an XOR of one bit of the stored word. Bits are chosen uniformly at
  random over all eligible bits, without repetition within a trial.
- Each trial starts from the clean stored weights (no accumulation across trials).
- **Experiment A (equal k):** k in {1, 2, 5, 10, 20, 50, 100, 200}, 50 trials per
  (format, k).
- **Experiment B (equal bit-error rate):** BER in {1e-7, 3e-7, 1e-6, 3e-6, 1e-5,
  3e-5, 1e-4}. In each trial the number of flips is drawn from
  Binomial(total eligible bits, BER). 50 trials per (format, BER).
- **Experiment C (bit position):** exactly one flip at a fixed bit position in a
  random weight, for every bit position of every format, 30 trials each.
- Random generators are seeded from (seed, experiment, format, grid point, trial),
  so every trial can be reproduced on its own.

## 7. Metrics (per trial, on the test split)

- Accuracy and macro-F1.
- **Changed decisions:** share of test images whose predicted class differs from
  the clean model *of the same format*.
- **Critical failure:** accuracy < 0.50.
- **Non-finite output:** any NaN or Inf logit. Such images count as wrong
  predictions (prediction = -1), never as an error in the code.
- **Missed-keep rate:** share of true "keep" images predicted as a "discard" class
  (or invalid). **False-keep rate:** share of true "discard" images predicted as
  "keep".
- Per-class accuracy.

## 8. Analysis plan

- For every (experiment, format, grid point): mean accuracy with a bootstrap 95%
  confidence interval (2,000 resamples), 5th-percentile accuracy, critical-failure
  rate, mean changed decisions, mean missed-keep rate.
- **H1 / H2 decision rule:** for each grid point we compute the bootstrap 95% CI of
  the difference in mean accuracy (FP32 minus FP16, FP16 minus INT8). A hypothesis
  is *supported* if the difference is negative with the CI excluding 0 at the
  majority of grid points where at least one format has lost more than 1
  percentage point of accuracy against its clean value. It is *contradicted* if
  the CI is positive and excludes 0 at the majority of those points. Otherwise the
  result is *inconclusive*.
- **H3:** mean accuracy drop per bit position. Supported if, for FP32 and FP16,
  the top exponent bit alone accounts for more than 90% of the summed drop over
  all bit positions.
- No other tests are run for confirmation. Everything else is labelled
  exploratory.

## 9. Known limitations

- Software simulation of memory upsets, not a radiation test, no flight hardware.
- Uniform, independent bit errors. Real upsets cluster in time and space (SAA,
  multi-bit upsets) and depend on the orbit and the memory technology.
- Only weights are corrupted. Activations, code, control logic and the
  quantization scale itself are assumed safe.
- BatchNorm is kept as a separate layer (not folded into the conv weights, as it
  often is on deployed hardware).
- EuroSAT classification is a stand-in for an on-board triage task, not an
  operational security product. No claim is made that any agency runs this model.

## Addendum A: mitigation (H5)

**Written:** 8 December 2026, after the H1–H4 results were seen and **before** any
mitigation code was run. The idea comes from the H3 result (almost all float damage
comes from one exponent bit that makes a weight huge), so H5 is motivated by the
data; its test, metrics and decision rules are fixed here, in advance.

### Mitigation: per-tensor range check

For every eligible tensor, store one protected constant: the bound
`B = max|w|` of the clean decoded weights (per format). When the weights are loaded,
any decoded weight that is non-finite or has `|w| > B` is set to **0**. Cost on
board: one comparison per weight and one constant per tensor. The bound itself is
assumed to be protected (e.g. by ECC or triple storage); a flip that keeps a weight
inside `[-B, B]` is not detected. Applied to all three formats. By construction the
clean model is unchanged (checked in code).

### Design

- Same checkpoint, data and metrics as sections 3–7.
- Experiments A (equal k) and C (bit position) are run again with exactly the same
  random fault patterns (same per-trial seeds). In every trial the model is
  evaluated **twice on the same device**: without and with the range check. The
  comparison is therefore paired, trial by trial. Experiment B is not repeated.
- The unprotected half of this run also serves as a reproduction check of the
  original sweep (reported as the largest difference in per-trial accuracy).

### Hypotheses

- **H5a.** With the range check, FP32 and FP16 lose less accuracy than without it.
  *Decision rule:* separately for FP32 and FP16, at every k where the unprotected
  model has lost more than 1 percentage point of accuracy against its clean value,
  compute the bootstrap 95% CI (2,000 resamples of trials) of the mean paired
  difference (protected minus unprotected). H5a is *supported* for a format if the
  CI is above 0 at the majority of those points, *contradicted* if it is below 0 at
  the majority, otherwise *inconclusive*.
- **H5b.** With the range check, one flip of the top exponent bit (FP32 bit 30,
  FP16 bit 14) costs less than 1 percentage point of mean accuracy (it was 76.6 pp
  and 29.1 pp without). Supported if true for both formats.
- **Exploratory, no verdict.** The accuracy gap between protected FP32/FP16 and
  unprotected INT8 at k = 200, the effect of the range check on INT8, and the
  missed-keep rate with protection.

## Deviations

- **8 Dec 2026, baseline retrained once.** The baseline was first trained on a
  CPU runtime (test accuracy 94.40%) and used only to time a 3-trial pass. When a
  GPU became available it was retrained with the same code, seed, split and 20
  epochs (test accuracy 94.07%; GPU kernels are not bit-identical to CPU ones).
  The CPU checkpoint was overwritten. **All reported results use the GPU
  checkpoint.** No bit-flip result was inspected between the two trainings
  other than the 3-trial timing pass.
- **8 Dec 2026, implementation only.** After the full sweep had run, the
  evaluation was made faster: layers before the first corrupted layer are cached,
  and trials with zero flips reuse the clean result. Predictions are identical to a
  full forward pass (checked in `scripts/03_smoke_test.py` and at the start of
  every sweep). The `experiment_*.csv` files were produced by the earlier,
  uncached version (Colab T4 GPU); the `mitigation_*.csv` files by the cached
  version (CPU).
- **8 Dec 2026, unplanned observation.** The paired H5 run reproduces the
  original sweep exactly for FP16 and almost exactly for INT8 (99.6-99.8% of
  trials), but FP32 only when no weight becomes huge: one flip of bit 30 costs
  76.6 pp on the GPU and 39.6 pp on the CPU, with the same fault patterns. The
  "without" reference of H5b is therefore 39.6 pp on the device where H5 ran.
  H1-H4 are reported as preregistered (GPU); the device dependence is reported as
  an exploratory finding.
- **10 Dec 2026, description corrected.** Section 4 says "Adam, cosine learning
  rate". The code used from the start AdamW (weight decay 1e-4) with a one-cycle
  schedule (short warm-up, then cosine decay), peak learning rate 2e-3, batch 128.
  Nothing was retrained.
- **10 Dec 2026, how H1 and H2 are labelled.** Each hypothesis has two parts
  (FP32 vs FP16, FP16 vs INT8). The hypothesis is called *supported* only if both
  parts are, *contradicted* if either is, otherwise *inconclusive*. An earlier
  analysis output used the undefined label "partially supported"; it is no longer
  used.
- **10 Dec 2026, H2 wording vs rule.** H2 is phrased as "the FP32-INT8 gap is
  larger than at equal k", but the rule in section 8 tests the ordering of the
  formats at equal bit-error rate. The verdict reported is the one given by the
  rule; the size of the gap is described, not tested.
- **10 Dec 2026, analysis code simplified.** Each bootstrap interval now uses its
  own fixed seed (before, one shared generator made the intervals depend on the
  order of computation). The number of points where each interval excludes 0 is
  unchanged for every hypothesis. The simulation code was simplified as well; a
  regression run on 358 stored trials (k, bit position and BER) reproduced every one
  of them exactly.

# FlipSat

**How do simulated radiation bit-flips affect a tiny on-board Earth observation
classifier, does the number format (FP32 / FP16 / INT8) change the answer, and
can a one-line check prevent the damage?**

Small Earth observation satellites increasingly run AI on board to decide which
images to downlink. In orbit, radiation can flip a bit in the stored weights of
that model. This project measures what a flip costs on real Sentinel-2 imagery
(EuroSAT), explains where the damage comes from, and tests a cheap fix.

Domain: Defence, Security & Border (Copernicus Security Service use cases:
border, maritime and crisis monitoring). Open data only; no claim that any agency
uses on-board AI.

> Software simulation of weight-memory corruption, not a radiation test. Hypotheses,
> metrics and decision rules were fixed before the results in
> [`PREREGISTRATION.md`](PREREGISTRATION.md).

## Experiments

| | Question | Grid |
|---|---|---|
| **A. Equal k** | Same number of flipped bits in every format | k = 1 ... 200, 50 trials each |
| **B. Equal bit-error rate** | Same per-bit error rate (FP32 has 4x the bits of INT8) | 1e-7 ... 1e-4, 50 trials each |
| **C. Bit position** | Which single bit does the damage? | every bit of every format, 30 trials each |
| **H5. Range check** | Does zeroing out-of-range weights prevent the damage? | A and C again, same flips, paired |

## Run on Google Colab

Upload this folder to Google Drive as `MyDrive/flipsat`, open
[`notebooks/FlipSat_colab.ipynb`](notebooks/FlipSat_colab.ipynb) and run the cells in order.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_core.py            # unit tests (NumPy only)
python scripts/03_smoke_test.py      # end-to-end check on random data, no download
python scripts/01_prepare_data.py    # download EuroSAT, check / freeze the split
python scripts/02_train_baseline.py  # train the FP32 baseline
python scripts/04_run_experiment.py  # experiments A, B, C
python scripts/06_run_mitigation.py  # H5, paired with / without the range check
python scripts/05_analyze.py         # tables, verdicts (results/hypotheses.md), figures
```

All settings are in `config.py`.

## Structure

```
config.py              all settings
PREREGISTRATION.md     hypotheses, design, decision rules, deviations
src/
  formats.py           store weights as fp32 / fp16 / int8; range check
  bitflip.py           choose and apply random bit-flips
  data.py              EuroSAT download, cache, frozen split, normalization
  model.py             SmallCNN and its 5 stages
  train.py             training of the FP32 baseline
  evaluate.py          predictions and per-trial metrics
  experiment.py        store -> flip -> load -> measure, for every trial
  stats.py             bootstrap intervals and the decision rule
  plots.py             the five figures
scripts/               01 data, 02 train, 03 smoke test, 04 sweep, 05 analysis, 06 H5
tests/test_core.py     unit tests for formats and bit-flips
notebooks/             Colab notebook
results/               split, checkpoint, CSVs, hypotheses.md, figures/
paper/                 paper source (main.tex), figures, make_figures.py
slides/                Demo Day presentation
```

## Main results

See `results/hypotheses.md`. In short: one exponent bit causes almost all the
damage in FP32 and FP16; INT8 shows no measurable damage from single flips; a
per-tensor range check removes the damage in FP32 and FP16; the size of FP32
damage depends on the device that runs the model.

## Reproducibility note: FP32 results depend on the device

The H5 run (CPU) repeats experiments A and C with the same fault patterns as the
original sweep (Colab T4 GPU). FP16 trials match 100%, INT8 99.6-99.8%. FP32 trials
match only when no weight explodes: one flip of exponent bit 30 costs 76.6 pp on the
GPU but 39.6 pp on the CPU (critical failures 93% vs 47%; NaN/Inf outputs 19% on
both). The fast evaluation is not the cause (identical to a full forward pass).
A likely but untested explanation: fast GPU convolution algorithms spread the
rounding error of a ~1e37 weight to outputs that should not depend on it. This is
consistent with Shehayib, Mu and Kogge (arXiv:2612.09186, Dec 2026), who find on
Mars orbital imagery that Winograd kernels selected by TensorRT roughly double the
rate of severe FP32 faults on a GPU compared with a CPU. With the
range check, the exploded weight never reaches the convolution.

## Limitations

Uniform independent bit errors (no orbit-specific rates, no multi-bit upsets);
weights only (activations, code and the range-check bounds assumed safe);
BatchNorm not folded into the convolutions; one model, one training run; EuroSAT
classification as a stand-in for on-board triage.

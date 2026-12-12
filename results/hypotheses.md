# FlipSat: hypothesis checks

Decision rules: PREREGISTRATION.md.

## H1 (equal number of flips): **inconclusive**
- fp32-fp16: inconclusive (CI below 0 at 1/8 informative points, above 0 at 1/8)
- fp16-int8: supported (CI below 0 at 6/8 informative points, above 0 at 0/8)

## H4 (triage, exploratory)
- FP32: 'keep' images sent to discard at k=200: 82.0%
- FP16: 'keep' images sent to discard at k=200: 28.1%
- INT8: 'keep' images sent to discard at k=200: 4.5%

## H2 (equal bit-error rate): **inconclusive**
- fp32-fp16: inconclusive (CI below 0 at 3/6 informative points, above 0 at 0/6)
- fp16-int8: supported (CI below 0 at 4/6 informative points, above 0 at 0/6)

## H3 (mechanism)
- FP32: bit 30 = 100.0% of the total drop, 76.6 pp per flip -> supported
- FP16: bit 14 = 99.9% of the total drop, 29.1 pp per flip -> supported
- INT8 (no preregistered rule): largest |drop| over all bits = 0.029 pp, i.e. no measurable damage at any bit; the predicted growth with bit significance is not observed
- expected drop per random flip (mean over bit positions): FP32 2.39 pp, FP16 1.82 pp, INT8 -0.01 pp

## H5 (range check, addendum A)
Trials identical to the original sweep (unprotected half): k: FP32 68.8%, FP16 100.0%, INT8 99.8%; bit position: FP32 97.5%, FP16 100.0%, INT8 99.6%
- H5a FP32: supported (gain CI above 0 at 7/8 informative k)
- H5a FP16: supported (gain CI above 0 at 7/8 informative k)
- H5a overall: **supported**
  - FP32 at k=200: accuracy 0.048 -> 0.932 (gain +88.4 pp, CI +84.2 to +91.1); 'keep' sent to discard 86.2% -> 3.0%
  - FP16 at k=200: accuracy 0.113 -> 0.933 (gain +82.1 pp, CI +80.9 to +83.2); 'keep' sent to discard 28.1% -> 3.0%
  - INT8 at k=200: accuracy 0.906 -> 0.906 (gain +0.0 pp, CI +0.0 to +0.1); 'keep' sent to discard 4.5% -> 4.5%
- H5b FP32 bit 30: 39.6 pp -> -0.00 pp per flip
- H5b FP16 bit 14: 29.1 pp -> 0.05 pp per flip
- H5b: **supported**

## Note: FP32 bit 30 on two devices (same fault patterns)
- original sweep (Colab T4 GPU): drop 76.6 pp, critical 93%, NaN/Inf outputs 19%
- mitigation run (CPU): drop 39.6 pp, critical 47%, NaN/Inf outputs 19%

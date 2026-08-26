# Kaggle v23 — static native graph and FP16 rescale

- Hardware: 2× Tesla T4; release schedule: 48 persistent core steps.
- Native core graph replay: exact (`max replay delta = 0`).
- Native-vs-reference core: mean absolute error `0.00398865`, max `0.0585938`.
- Fused physical cell: `5.045M parents/s` on one T4.
- Persistent 24-step core: `243,598 parents/s` on one T4.
- Full hybrid release, 2×T4: `131,733 parents/s`, or `3,161,598 child scores/s`.
- Full hybrid release, one T4: `71,793 parents/s`, or `1,723,029 child scores/s`.
- Peak allocated memory: `152,971,264` bytes per rank.

The full path remained launch-bound outside the persistent core, so v24+ moves
the complete tokenizer→head hybrid forward into a fixed-batch CUDA Graph.

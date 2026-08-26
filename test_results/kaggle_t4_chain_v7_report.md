# Kaggle T4 Chain v7 report

- Kernel: `trydotatwo/t4-chain-machine-2xt4-cube4`, version 7, COMPLETE.
- Hardware: two Tesla T4 (`sm_75`).
- Existing direct MXFP4 WMMA primitive: parity passed, CUDA Graph replay passed,
  and no global dequantization buffer was used.
- New persistent exact route finalizer: sigmoid route mixing plus per-register
  RMS rescale matched the CPU reference and replayed through CUDA Graph on T4.
- Contract: 16 parents/CTA, 512 threads, 60,992 bytes dynamic shared memory,
  persistent grid capped at the SM count.

The full PyTorch timing in v7 used only one warmup and two iterations to keep
this validation short, so it is not a replacement for the v6 sweep. The v6
best point remains the performance baseline.

Raw evidence is retained locally under ignored `test_results/kaggle_t4_chain_v7/`.

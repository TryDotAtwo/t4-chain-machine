# Kaggle T4 Chain v22 report

- Private kernel version 22 completed on two Tesla T4 GPUs.
- Full release inference uses FP16 outer/middle/head parameters and the native
  packed-MXFP4 persistent core.
- Core parity remained stable: mean absolute error 0.002135, max 0.022832.
- 2xT4 end-to-end: 127,535.0 parents/s and 3,060,840.5 child scores/s.
- Single-T4 end-to-end: 71,404.1 parents/s and 1,713,698.2 child scores/s.
- Peak allocation fell from 286.3 MB/rank to 153.0 MB/rank.
- Dtype tracing found FP32 promotion in the two RMS-rescale skips; version 23
  casts the FP32 RMS ratio back to activation dtype and verifies CUDA Graph replay.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v22/`.

# Kaggle T4 Chain v20 report

- Private kernel version 20 completed on two Tesla T4 GPUs.
- Real 2xT4 teacher distillation ran on online legal p002 scrambles; metrics mark
  `synthetic=false`, `legal_scrambles=true`, and include all anchor/listwise/score losses.
- The exported release uses 24 learned route calls and 48 total core steps.
- Native/PyTorch core parity: mean absolute error 0.002107, max 0.022948.
- Release-backed full inference on 2xT4 at batch 2048/GPU: 126,518.2 parents/s
  and 3,036,437.9 child scores/s.
- Single-T4 measurement: 64,507.0 parents/s and 1,548,169.0 child scores/s.
- The native path is 1.62x faster than the same-run short PyTorch measurement,
  but below the historical well-warmed v6 PyTorch peak (5.155M scores/s), so
  kernel optimization continues.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v20/`.

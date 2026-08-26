# Kaggle T4 Chain v8 report

- Kernel version 8: COMPLETE on two Tesla T4 GPUs.
- Exact causal GQA CUDA stage passed numerical parity.
- Contract exercised two query heads, one shared KV head, four causal registers,
  Q/K/V/O projections, persistent SM-capped grid, and CUDA Graph replay.
- Existing direct MXFP4 and route-finalizer parity gates also remained green.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v8/`.

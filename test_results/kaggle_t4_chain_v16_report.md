# Kaggle T4 Chain v16 report

- Private kernel version 16 completed on two Tesla T4 GPUs.
- A 24-cell learned tape executes in one persistent CUDA kernel while keeping
  the four-register state inside the CTA.
- One-step persistent output matched the standalone fused cell bit-for-bit;
  the 24-step zero-gate identity contract passed.
- Saturated single-T4 throughput: 178,755.6 parents/s for the full 24-cell tape,
  equivalent to 4.290M child scores/s before stem/head and 8.580M across 2xT4.
- The one-cell reference in the same run measured 3,952,249.0 parents/s.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v16/`.

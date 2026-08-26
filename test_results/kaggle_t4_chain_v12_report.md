# Kaggle T4 Chain v12 report

- Version 12 completed on two Tesla T4 GPUs; physical-cell parity remained green.
- Saturated shape: 640 parents, 40 CTAs, 16 parents/CTA, one CTA per SM.
- Measured single-T4 throughput: 442,133.6 parents/s for one exact fused
  physical-cell call.
- The 17-parent latency probe measured 892.531 us and remains non-saturated.

At 48 physical-cell calls per parent, the scalar-dot implementation cannot meet
the end-to-end target. Warp occupancy alone is insufficient: Q/K/V/O and
gate/up/down must use Tensor Core WMMA tiles while keeping norms, causal softmax,
residuals and packed-weight decode fused around them.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v12/`.

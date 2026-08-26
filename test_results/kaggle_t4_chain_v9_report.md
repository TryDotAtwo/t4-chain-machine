# Kaggle T4 Chain v9 report

- Kernel version 9: COMPLETE on two Tesla T4 GPUs.
- Exact fused MXFP4 SwiGLU passed numerical parity and CUDA Graph replay.
- Gate/up/down use OCP E2M1 values with E8M0 block-32 scales.
- Packed values are decoded inside the persistent kernel; no global FP16
  dequantization buffer is created.
- GQA attention, route finalization, and the standalone WMMA primitive retained
  their parity gates.

The exact native core primitives now exist, but they are still separate launches.
The next phase is one fused physical-cell kernel containing normalization,
attention residual, SwiGLU residual, and call-site gates on the evolving state.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v9/`.

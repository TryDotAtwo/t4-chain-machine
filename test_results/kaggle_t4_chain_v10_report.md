# Kaggle T4 Chain v10 report

- Kernel version 10: COMPLETE on two Tesla T4 GPUs.
- A single physical-cell CUDA kernel now executes both RMSNorm stages, causal
  GQA, attention residual gate, direct packed MXFP4 SwiGLU, and MLP residual
  gate on the evolving 4x64 state.
- Numerical parity passed on SM75. Separate GQA, MXFP4 and route-finalizer gates
  remained green.
- Intermediate Q/K/V/context/SwiGLU tensors stay in the CTA shared arena; no
  global dequantization or layer-intermediate tensor is materialized.

This v10 kernel is the correctness foundation: one thread currently owns one
parent's arithmetic, so it is not yet the throughput implementation. The next
step is warp-cooperative WMMA execution under the same ABI and parity test.

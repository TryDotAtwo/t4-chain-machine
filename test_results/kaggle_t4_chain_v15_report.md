# Kaggle T4 Chain v15 report

- Private kernel version 15 completed on two Tesla T4 GPUs.
- The single fused physical-cell kernel uses WMMA for Q/K/V/O and for packed
  MXFP4 gate/up/down projections.
- E2M1/E8M0 weights are decoded tile-by-tile into shared memory; there is no
  global dequantized-weight buffer.
- Exact cell parity passed with the explicit FP16 Tensor Core boundary contract.
- SM75 build: 92 registers/thread, zero spills, 51 KiB live shared footprint.
- Saturated single-T4 throughput: 3,946,306.8 parents/s at 640 parents.
- Previous scalar v12: 442,133.6 parents/s; measured speedup: 8.93x.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v15/`.

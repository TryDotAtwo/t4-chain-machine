# Kaggle T4 Chain v13 report

- Private kernel version 13 completed on two Tesla T4 GPUs.
- Q, K, V, and output projections now use FP16 WMMA Tensor Core tiles while
  preserving PyTorch `[out, in]` weight storage.
- Exact causal GQA parity and CUDA Graph replay passed on T4.
- Saturated single-T4 throughput: 6,918,308.4 parents/s at 640 parents,
  40 CTAs, and 16 parents/CTA.
- The unchanged scalar fused physical cell measured 441,185.5 parents/s,
  confirming that the next step is integrating the proven WMMA projection path
  into the cell and then tensorizing packed-MXFP4 gate/up/down projections.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v13/`.

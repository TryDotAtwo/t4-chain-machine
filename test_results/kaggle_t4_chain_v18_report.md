# Kaggle T4 Chain v18 report

- Private kernel version 18 completed on two Tesla T4 GPUs.
- The exported release was loaded through the stable C ABI and executed inside
  the complete tokenizer/stem/outer/middle/native-core/head inference path.
- The smoke release selected 63 route calls (87 total core steps).
- Native versus restored PyTorch core: mean absolute error 0.002684 and maximum
  0.030052 after all 87 FP16/MXFP4 steps.
- Single-T4 end-to-end throughput at batch 2048: 50,259.7 parents/s or
  1,206,232.7 child scores/s.
- Version 19 corrects the release route budget to the intended 24 calls and
  measures the hybrid full model on both T4 GPUs.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v18/`.

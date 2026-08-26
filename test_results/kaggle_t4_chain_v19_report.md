# Kaggle T4 Chain v19 report

- The single-T4 release round-trip completed before the notebook failed:
  48 core steps, mean native/PyTorch error 0.002090, max 0.023426, and
  61,061.0 end-to-end parents/s (1.465M child scores/s).
- The 2xT4 subprocess did not start because Kaggle attached the previous dataset
  version while the newly uploaded `benchmark_native_2xt4.py` was still being
  processed. Both ranks reported file-not-found; this was not a CUDA/runtime
  failure.
- Version 20 adds an explicit dataset marker and verifies the uploaded package
  before pushing the kernel.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v19/`.

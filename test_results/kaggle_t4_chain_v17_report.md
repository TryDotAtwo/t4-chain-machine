# Kaggle T4 Chain v17 report

- Private kernel version 17 completed on two Tesla T4 GPUs.
- The compiled tape now includes exact base call-site norms/gates plus learned
  route start embeddings, position embeddings, local gates, route-end sigmoid
  mixing, and RMS rescaling.
- Route-boundary identity, one-step exact, and 24-step persistent tests passed.
- SM75 build: 86 registers/thread and zero spills.
- Saturated single-T4 24-step throughput: 323,878.2 parents/s, equivalent to
  7.773M child scores/s per T4 or 15.546M across 2xT4 before stem/head.
- The release contains hashed step-major native schedule files.

Raw output is retained under ignored `test_results/kaggle_t4_chain_v17/`.

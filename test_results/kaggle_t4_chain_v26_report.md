# Kaggle v24-v26 — recovery and profiler gates

- v24 exposed a dataset-version race before CUDA execution.
- v25 proved that Nsight Compute 2025.1.1 is installed, but Kaggle denies GPU
  performance counters with `ERR_NVGPUCTRPERM`; direct L2/HBM/bank counters
  therefore cannot be collected inside the hosted notebook.
- v26 completed legal-p002 frozen-teacher training on two Tesla T4s.
- Iterative pruning was nested: 330 routes → 24 routes / 48 calls → 12 routes /
  24 calls. Each structural removal was followed by a recovery-distillation step.
- Final recovery loss after the 24-call stage: `376.3649` (the smoke run is an
  execution proof, not a converged quality result).
- Teacher checkpoint SHA-256: `58af301a4f2b77d503b6e12d450589c64c076624d3e1ff291128c23663ad3164`.
- Persistent core CUDA Graph replay remained exact; native/reference mean
  absolute error `0.00398027`, max `0.0546875`.

The first whole-model graph capture correctly failed on a tokenizer `min/max`
host synchronization. v27 moves colour validation to ingress and keeps the
tokenizer hot path GPU-only.

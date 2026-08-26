# Kaggle v30 — quality-aware pruning gate (still failed)

- Route/activity gates were connected to forward/export and trained at 10× LR.
- Stage 1 selected by measured teacher singleton gain per cell call over all 330
  routes; stage 2 used measured leave-one-out loss over the 13 survivors.
- The final release contained six routes / 22 learned calls plus 24 base calls.
- Full graph/eager parity remained exact; best measured throughput was
  `4.634M child scores/s` at batch 2048/GPU.
- Held-out FP32 MSE: learned `219.958771`, no chains `219.946655`. The learned
  chain remained worse by `0.012116`; this run therefore did not pass the
  structural-memory quality gate.

The failure showed that joint training let the base path absorb the teacher
task. v31 implements the specified curriculum literally: base-only warmup,
freeze the base, train route-program parameters, measured quality pruning, then
recovery.

# Kaggle v31 — literal base→chain curriculum

- 400 base-only steps, then the base was frozen for 800 chain-only steps.
- Teacher singleton-gain pruning and leave-one-out pruning retained eight routes
  / 24 learned calls; both cuts were followed by 50 recovery steps.
- Training completed in `241.58 s`; final total loss `89.97`.
- Held-out FP32 MSE was marginally positive for chains: learned `195.269623`,
  no chains `195.269699` (improvement `0.000076`). Random-cell and random-length
  controls were clearly worse, but shuffled/reversed controls differed only in
  the fifth decimal. This is evidence of route content, not yet strong evidence
  that the learned sequential ordering matters.
- Full graph/eager parity remained exact. Best throughput was `4.656M child
  scores/s` at batch 2048/GPU; the p002 solve remained replay-valid.

v32 increases all route-parameter LR, extends recovery to 150 steps per cut,
and evaluates eight deterministic held-out batches with an explicit win rate.

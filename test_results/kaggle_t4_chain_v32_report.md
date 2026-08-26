# Kaggle v32 — accepted learned-chain release

Version 32 completed on two Tesla T4 GPUs and passed the structural-memory gate.

## Training and pruning

- 400 base-only steps, then frozen-base 800-step route training.
- Route parameters used 5× LR; gate/activity parameters used 10× LR.
- Teacher singleton-gain pruning: 330 routes → 18 routes / 48 calls.
- Teacher leave-one-out pruning: 18 routes → 7 routes / 23 calls.
- 150 recovery steps followed each cut; total run training time `279.31 s`.
- Final route gates ranged from `0.06697` to `0.18420`.

## Eight-batch FP32 ablation

| Program | Mean teacher MSE |
|---|---:|
| learned | **210.957899** |
| cyclic | 210.958076 |
| shuffled | 210.958334 |
| reversed | 210.959131 |
| random cells | 211.018406 |
| random lengths | 211.020102 |
| no chains | 211.021206 |

Learned beat no-chain on **8/8** deterministic legal-p002 held-out batches and
also beat every ordering/content control in mean loss.

## T4 release

- Persistent core: 24 base + 23 learned = 47 native steps.
- Full graph/eager max absolute difference: `0` at every batch.
- Best trained-release throughput: `189,560 parents/s`, or `4,549,439 child
  scores/s`, at batch 2048/GPU.
- Peak allocated memory at that batch: `40,482,304` bytes/rank.
- Native CayleyPy p002 integration solve remained replay-valid (`f0 -> -f0`).
- NCU counters remain unavailable because Kaggle returns `ERR_NVGPUCTRPERM`.

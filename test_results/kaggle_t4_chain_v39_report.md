# Kaggle v38/v39 — full training and quality comparison

## Training

Kaggle v38 completed the full 2xT4 training phase before its later quality-cell
packaging failure:

- 30,000 main steps: 5,000 base-only and 25,000 frozen-base chain steps.
- Legal p002 scrambles up to depth 128, batch 64 per GPU, four routes per step.
- Cosine learning rate from `3e-4` to `3e-5` with 500 warmup steps.
- Quality pruning at 64, 32 and 24 learned cell calls, with 1,000 recovery
  steps after every cut.
- Training wall time: `7,288.44 s` on two Tesla T4 GPUs.
- Final release: seven routes and 24 learned cell calls.

The full-training objective fell to `31.6815`, versus `89.9698` for the short
1,200-step v34 release.

## Matched quality suite

Kaggle v39 completed the quality-only evaluation. It used the same 21
deterministic scrambles (three each at depths 4, 6, 8, 10, 12, 16 and 20),
beam width 4,096, identical search-depth limits and replay validation for the
published teacher, short chain and fully trained chain.

| Model | Replay-valid solves | Solve rate | Mean wall time |
|---|---:|---:|---:|
| Published PieceTransformer | 20/21 | **95.2%** | 1.251 s |
| Full 30k chain | 6/21 | **28.6%** | 0.471 s |
| Short 1.2k chain | 4/21 | **19.0%** | 0.453 s |

Depth breakdown for the full chain was 3/3 at depth 4, 3/3 at depth 6 and
0/3 at every tested depth from 8 through 20. The teacher solved every case
through depth 16 and 2/3 at depth 20.

On 1,024 separate held-out legal states, teacher MSE improved from `206.173`
for the short chain to `44.303` for the full chain (4.65x lower). Teacher top-1
agreement remained poor: `5.27%` versus `4.88%` (random is about 4.17%).

## Conclusion

Full training materially improves the chain architecture over the short run,
including solve rate and teacher agreement. It does not yet match the old
PieceTransformer's search quality. The main bottleneck is action ordering:
absolute-score distillation improved strongly while top-1 agreement barely
moved, so the next training revision should emphasize ranking/top-k margins
rather than merely extending the same objective.

Raw evidence:

- `test_results/kaggle_t4_chain_v38/t4chain-production/training_metrics.json`
- `test_results/kaggle_t4_chain_v39/full_quality_2xt4.json`

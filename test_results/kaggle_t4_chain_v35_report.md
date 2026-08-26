# Kaggle v35 — trained 2xT4 beam-search benchmark

Private kernel `trydotatwo/t4-chain-machine-2xt4-cube4`, version 35,
completed on two Tesla T4 GPUs.

## Training artifact

- Real legal-p002 distillation: 400 base-only + 800 chain steps.
- Frozen-base chain phase, two quality-pruning stages and 150 recovery steps
  after each stage.
- Training wall time: `311.60 s` on 2xT4.
- Release schedule: 7 routes / 23 learned cell calls.
- Learned chain beat no-chain on 8/8 held-out batches.

## Matched beam search

Both evaluators used FP16, fixed-shape CUDA Graphs, the same legal frontiers,
20 search depths, 24-child expansion and the same GPU global top-k loop.

| Beam/GPU | Teacher parents/s | Chain parents/s | End-to-end speedup |
|---:|---:|---:|---:|
| 1,024 | 31,218 | 171,204 | **5.48x** |
| 2,048 | 30,322 | 162,809 | **5.37x** |
| 4,096 | 31,782 | 183,673 | **5.78x** |

Evaluator-only speedups were `5.56x`, `5.70x`, and `6.11x` respectively.

## Solve validation

The trained native-chain evaluator solved deterministic scrambles of depths
1, 2, 3 and 4. All four returned solutions replayed exactly to the solved
state. These are integration/short-depth quality checks, not a claim of
production-depth Cube4 solving strength.

Raw evidence: `test_results/kaggle_t4_chain_v35/beam_search_2xt4.json` and
`test_results/kaggle_t4_chain_v35/t4chain-smoke/training_metrics.json`.

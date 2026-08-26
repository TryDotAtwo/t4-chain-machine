# Kaggle v29 — learned-chain quality gate (failed, informative)

- 300 legal-p002 frozen-teacher steps plus 25 recovery steps at each of the
  48-call and 24-call pruning stages completed on 2×T4 in `90.50 s`.
- Training total loss improved from the earlier smoke's `411.7` to `128.63`;
  final recovery losses were `88.58` and `107.06`.
- Full graph inference remained exact and reached `4.528M child scores/s` at
  batch 4096/GPU for the learned schedule.
- The held-out FP32 ablation failed the structural-memory acceptance gate:
  learned MSE `287.050293`, no-chain MSE `287.049652` (learned is worse by
  `0.000641`). Shuffled/reversed/cyclic were indistinguishable.

Root cause: the previously disconnected activity gate was fixed, but the
effective exported route gates still remained around `0.0025`; ordinary AdamW
updates were too small, and pruning selected by gate magnitude rather than
measured teacher agreement. v30 uses a 10× gate/activity LR, `-3` route-gate
initialization, teacher singleton-gain pruning over all 330 routes, and
leave-one-out pruning after the first structural cut.

# Idea traceability: RuLaw CacheLoop -> Cube4/T4

Status meanings: **done** is code plus a passing test or captured Kaggle artifact;
**partial** is implemented but lacks the final real-data/latency gate; **pending**
is not represented as complete.

| Original section | Cube4/T4 adaptation | Status | Evidence |
|---|---|---|---|
| 1 Product output | 24 child costs, lower is better | done | `full_model.py`, shape tests |
| 2 Immutable data | p002 generator and teacher snapshot hashes | done | `cube4_moves.py`, teacher hash |
| 3 Tokenizer | reversible 96 facelets -> 56 pieces | done | 96/96 round-trip tests |
| 4 Teacher | published 3.383M Cube4 transformer, frozen | done | strict checkpoint load |
| 5 Teacher artifacts | checkpoint hash, costs and six anchors | done | Kaggle v4 metrics |
| 6 Multi-width student | 96 -> 80 -> 64 -> 80 -> 96 | done | topology tests |
| 7 Outer/middle/core | 8 outer, 4 middle, 6 core cells | done | topology tests |
| 8 Recurrent core | `C0x4...C5x4`, shared weights, step norms/gates | done | supernet tests |
| 9 Logical depth | 24 base core calls plus zones | done | topology tests |
| 10 Bottleneck skips | bounded trainable 80/96 skips + RMS rescale | done | gradient tests |
| 11 Parameter budget | 1,017,614 parameters, 1.873 MB packed | done | Kaggle export |
| 12 Chain placement | after base core, before up projection | done | anchor order |
| 13 Sequential semantics | evolving state, no reset/MoE aggregation | done | order test |
| 14 All pair chains | 330 routes, 1170 calls | done | catalog tests |
| 15 Not a DAG | only weights/templates reused | done | sequential implementation |
| 16 Route update | norm, route/position embeddings, local/route gates, activity | done | parameter tests |
| 17 Structural capacity | six cells plus 330 gated routes | done | supernet parameter test |
| 18 Cache-first order | fixed cache-aware pair order | done | catalog order test |
| 19 Pair working set | one cell 34,368 B; pair 68,736 B; six cells 206,208 B vs 4 MiB L2 | partial | size/latency measured; NCU counters denied |
| 20 Sliding window | adjacent pair segments share a cell | done | order test |
| 21 Memory levels | packed HBM/L2, tile shared, decoded MMA operands in registers | done | persistent native core |
| 22 Kernel contract | no global dequant, WMMA, single native schedule, full CUDA Graph | done | v28/v32 exact graph/eager parity |
| 23 Cache gates | bit-exact pack, parity, batch sweep, graph compatibility | partial | NCU counters blocked by Kaggle policy |
| 24 Trainable entities | cells, step/route params, zones and projectors | done | gradient tests |
| 25 Curriculum | base, L2, L3, L4, stabilize, prune, recovery, QAT | done | curriculum tests |
| 26 Stabilization | highway, RMS, clip, checkpoint, rank/cosine/norm telemetry | done | diagnostics tests |
| 27-29 Pruning | teacher singleton/leave-one-out pruning, nested cuts and recovery | done | Kaggle v32 |
| 30 Block distillation | post-residual zone projectors | done | objective and Kaggle v4 |
| 31 Long-middle distillation | core anchors + final score/listwise | done | Kaggle v4 |
| 32 Training losses | score, ranking/listwise, hard-state mining | done | tests |
| 33 Output contract | 24 costs; no Matryoshka analogue needed | done | release contract |
| 34 MXFP4 scope | only core FFN gate/up/down | done | manifest tests |
| 35 QAT | E2M1/E8M0 block32 fake quant with STE | done | bit-exact tests |
| 36 Final output | packed schedule + 24 costs | done | v27-v32 native p002 replay solve |
| 37 Universal extension | Cube4 policy/cost head selected; other heads remain out of scope | done | `NativeCube4Evaluator` |

## Blocking final gates

1. ~~Full fused SM75 end-to-end inference~~ — complete, v28/v32.
2. Nsight Compute L2/HBM/shared-bank counters cannot be read in Kaggle:
   Nsight 2025.1.1 returns `ERR_NVGPUCTRPERM`. No hit-rate claim is made.
3. ~~Real curriculum, iterative prune/recovery and learned-vs-ablated chains~~ —
   complete, v32: learned wins no-chain on 8/8 held-out batches.
4. ~~CayleyPy evaluator integration and replay-valid solve~~ — complete for the
   integration gate (`f0 -> -f0`); deep solve quality needs a production-length
   training run and is not represented by the short validation curriculum.

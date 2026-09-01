# Full66 Down + next-input RMSNorm fusion — 2026-09-01

## Controlled architecture change

This v22 experiment retains the complete 57-token program: three core cells
repeated eight times (24 base calls), all 66 sequential learned routes (234
route calls), and 258 total core calls. It stacks on the v20 offline-packed
Gate+Up and v21 Output+residual-RMSNorm paths.

For every legal transition, the fixed `[M,768] x [768,256]` Down GEMM now:

1. performs the existing FP16 `alpha * AB + residual` epilogue;
2. stores the exact same half-rounded hidden state;
3. adds the following call's embedding in FP32;
4. computes the following call's RMSNorm reduction; and
5. writes its normalized FP16 input.

Only transitions with no intervening route operation qualify: 23 base
transitions plus 168 route-interior transitions, 191 total. Route start and
route mix boundaries remain explicit. Hidden is still stored because the next
call needs it as its residual; the fusion removes the separate next-input norm
kernel and its hidden read, not the hidden write.

The SM75 operator uses CUTLASS Tensor Ops with CTA `128x256x32`, warp
`64x64x32`, instruction `16x8x8`, and two stages. Owning all 256 output columns
in one CTA permits an exact row reduction without an inter-CTA protocol. The
stock CUTLASS `LinearCombination<half>` remains responsible for Down rounding.
There is no PyTorch or runtime fallback.

## Correctness and provenance

Kaggle notebook `trydotatwo/t4-chain-e2e57-native`, version 22, ran on a
Tesla T4 / SM75. The immutable archive is
`kaggle-source-e2e57-v22-down-next-norm-upload/e2e57_source.zip.bin` with
SHA256 `867f51e9c5caac7156534c6219c8e4a8bf6728906860628e4047356a3ab68cc3`.
All 745 manifest entries and the downloaded benchmark/library hashes were
independently rechecked.

The completed run has 31 successful stages and no failed stage:

- 128 standalone eager/CUDA-Graph cases cover row tails around 128, multiple
  gates, aliased/non-aliased hidden storage, finite values and write guards;
- B5/B17/B31 full-native comparisons against v21 are byte exact with zero
  mismatched bytes and values;
- the baseline and half2 PyTorch numerical smoke gates still pass;
- ten memcheck/synccheck logs report `ERROR SUMMARY: 0 errors`;
- every eager, captured and final full-model check is finite, nonzero and
  byte-equal to the v21 control.

Downloaded artifacts are under
`test_results/kaggle_t4_e2e57_native_v22_down_next_norm/`. The independent
read-only audit and its script are under
`test_results/local_e2e57_down_next_norm/`.

## Paired full-model T4 results

Each run uses deterministic nonzero weights/states, three warmups, six measured
pairs, alternating AB/BA order, and a captured CUDA Graph. The table reports the
median of within-pair `output_norm / down_next_norm` ratios. Useful TFLOP/s
counts model GEMM and useful attention FLOPs; it is not a hardware counter.

| Pass | Parents | v21 control ms | v22 ms | Paired speedup | v22 useful TFLOP/s |
|---:|---:|---:|---:|---:|---:|
| 0 | 64  | 114.3839 | 112.9261 | 1.01328x | 13.0769 |
| 0 | 256 | 457.2586 | 452.4998 | 1.01048x | 13.0539 |
| 1 | 256 | 462.4035 | 457.1511 | 1.01201x | 12.9211 |
| 1 | 64  | 115.9301 | 115.2516 | 1.00735x | 12.8130 |

All four paired medians favor v22. Of 24 individual pairs, 23 favor v22; the
single loss is a near tie at `0.999869x` (approximately 0.013% slower). This is
therefore a small but replicated full-model gain, not an all-samples win.

Captured graph nodes fall `1741 -> 1550`, and kernel nodes fall `1739 -> 1548`,
exactly the 191 legal transitions. The target kernel compiles with 146
registers/thread, zero stack bytes and zero local-memory spills. Its 48 KiB
dynamic shared allocation is not represented by cuobjdump's static-shared
field.

## Isolated boundary result

The isolated fixture compares the v21 Down plus separate next-input norm with
the v22 fused operator. Eight alternating pairs are measured per shape, ten
CUDA-Graph replays per sample.

| Parents | Rows | Control ms | Fused ms | Paired speedup | Control/Fused GEMM-work TFLOP/s |
|---:|---:|---:|---:|---:|---:|
| 64 | 3,648 | 0.073288 | 0.068746 | 1.0650x | 19.57 / 20.87 |
| 256 | 14,592 | 0.262824 | 0.248618 | 1.0558x | 21.83 / 23.08 |
| 4,096 | 233,472 | 5.640662 | 5.142434 | 1.0984x | 16.28 / 17.85 |

The B4096 fixture has one large timing outlier, so its isolated median must not
be substituted for the full-model result. The isolated TFLOP/s numerator counts
only Down GEMM work while timing includes the norm.

## Decision and next experiment

Promote the explicit `launch_down_next_norm` path as the fastest verified
full66 synthetic nonzero evaluator. Keep `launch_output_norm` as its matched
control and preserve all legacy/default APIs. The local SM86 B5 smoke was about
1.6% slower and correctly was not used as T4 performance evidence.

The next bounded fusion is route-end Down plus `route_mix_rescale` for exactly
66 route endpoints. The route mix consumes the half-rounded Down candidate,
mixes it with the saved origin, restores the origin RMS, and immediately
overwrites the candidate. A full-row N256 Down epilogue can retain both
rounding boundaries while avoiding the candidate write/read and one graph
node. It must first pass an exact standalone oracle, B5/B17/B31 full66 byte
parity, both sanitizers, and paired B64/B256 T4 timing against v22.

No result here measures DRAM/L2/L1 traffic, proves peak Tensor Core occupancy,
uses a trained checkpoint, measures legal-scramble solve quality, or compares
against a matched classical transformer.

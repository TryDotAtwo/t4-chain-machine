# Full66 Down + route-mix fusion — 2026-09-01

## Change

V23 preserves the complete 57-token architecture, `3x8` base program, all 66
learned routes and all 258 core calls. It stacks on packed Gate+Up, fused
Output+residual-RMSNorm and the 191 Down+next-input-RMSNorm transitions.

At each of the 66 route endpoints the fixed `[M,768] x [768,256]` Down GEMM
now keeps its half-rounded result inside a full-row CUTLASS epilogue. The
epilogue performs the learned route mix against the saved origin, reproduces
the original RMS-restoration reduction tree and writes only the final state.
The dead Down candidate is no longer written to and reread from global memory.
There is no fallback and no changed route order.

The SM75 operator uses CTA `128x256x32`, warp `64x64x32`, instruction `16x8x8`
and two stages. It compiles to 146 registers/thread, zero stack bytes and zero
local-memory spills.

## Correctness and provenance

Kaggle notebook `trydotatwo/t4-chain-e2e57-native`, version 23, ran on a Tesla
T4 / SM75. The immutable archive is
`kaggle-source-e2e57-v23-down-route-mix-upload/e2e57_source.zip.bin`, SHA256
`1e812b39dff9a07467d719384fce659a1a3ca92c9be4cf91f345ae8f871be464`.
All 747 manifest entries and downloaded binary hashes were independently
rechecked.

- 35/35 run stages completed.
- 128 standalone eager/CUDA-Graph cases are bit exact, finite and guard-clean.
- Full B5/B17/B31 native comparison against v22 has zero mismatched bytes and
  values on deterministic nonzero weights.
- Twelve memcheck/synccheck logs report `ERROR SUMMARY: 0 errors`.
- All 24 full-model eager/captured/final checks are finite, nonzero and
  byte-equal to v22.

Downloaded evidence is in
`test_results/kaggle_t4_e2e57_native_v23_down_route_mix/`. The independent
audit is `test_results/local_e2e57_down_route_mix/v23_independent_audit.json`.

## Paired full-model T4 result

Each run uses three warmups, six alternating AB/BA pairs and captured CUDA
Graphs. Paired speedup is the median of within-pair `v22/v23` ratios.

| Pass | Parents | v22 ms | v23 ms | Paired speedup | v23 useful TFLOP/s |
|---:|---:|---:|---:|---:|---:|
| 0 | 64  | 121.7125 | 121.2955 | 1.00405x | 12.1746 |
| 0 | 256 | 491.8127 | 490.3358 | 1.00401x | 12.0466 |
| 1 | 256 | 514.9848 | 508.4168 | 1.00959x | 11.6182 |
| 1 | 64  | 127.3980 | 126.9255 | 1.00569x | 11.6345 |

All four paired medians favor v23; 19 of 24 individual pairs favor it.
Captured graph nodes fall `1550 -> 1484` and kernel nodes `1548 -> 1482`,
exactly the 66 fused endpoints. Promote explicit `launch_down_route_mix` as
the fastest verified synthetic-nonzero full66 path; retain v22 as its matched
control.

Useful TFLOP/s is workload-normalized, not a hardware-counter utilization
measurement.

## Isolated boundary

| Parents | Control ms | Fused ms | Paired speedup | Control/Fused GEMM-work TFLOP/s |
|---:|---:|---:|---:|---:|
| 64 | 0.080661 | 0.069403 | 1.1613x | 17.78 / 20.67 |
| 256 | 0.303955 | 0.260387 | 1.1663x | 18.88 / 22.04 |
| 4096 | 6.936515 | 5.863149 | 1.1806x | 13.24 / 15.66 |

The isolated numerator counts only Down GEMM work while its timing includes
route mixing. These figures are not substituted for full-model throughput.

## Next bounded fusion

For 65 of the 66 endpoints, the next operation is another route start. A
single full-row epilogue can additionally save the restored state as the next
route origin and produce the next route-start RMSNorm state, retaining both
FP16 rounding boundaries. This removes another 65 kernels plus the restored
state write/read pair. It requires a three-operation byte-exact oracle,
B5/B17/B31 full-model parity, sanitizers and paired T4 timing against v23.

No result here is trained-checkpoint quality, legal-scramble solve quality, a
matched classical-transformer comparison or measured DRAM/L2/L1 traffic.

# Route-end to next-route-start fusion and K16 geometry — 2026-09-01

## V24: remove the inter-route start kernel

V24 preserves 57 tokens, the `3x8` base, all 66 learned routes, all 234 route
calls and all 258 core calls. At 65 route-to-route boundaries, the fused Down
epilogue now performs route mixing, RMS restoration, saves the next immutable
route origin and emits the next route-start RMSNorm state. The two required
FP16 rounding boundaries remain explicit inside the epilogue. One graph/kernel
node per boundary disappears: `1484/1482 -> 1419/1417`.

The immutable source archive is
`kaggle-source-e2e57-v24-down-route-mix-next-start-upload/e2e57_source.zip.bin`,
SHA256 `4372259d754d79c1faf8cf74e6dad9e5bd95781884e24072b40b8213bff26d18`.
Two exact-source Kaggle executions were independently audited. Both have
byte-exact B5/B17/B31 native comparison, 256 standalone cases, zero errors in
all 14 sanitizer logs and a target T4 kernel with 148 registers, zero stack and
zero local spill.

| Run | Pass | B | Control ms | V24 ms | Paired speedup |
|---|---:|---:|---:|---:|---:|
| original | 0 | 64 | 114.6876 | 114.3157 | 1.00319x |
| original | 0 | 256 | 463.5965 | 461.0377 | 1.00474x |
| original | 1 | 256 | 480.8327 | 477.2983 | 1.00713x |
| original | 1 | 64 | 119.2788 | 119.2502 | 1.00135x |
| replication | 0 | 64 | 116.8927 | 117.0543 | 0.99925x |
| replication | 0 | 256 | 468.9659 | 467.1270 | 1.00351x |
| replication | 1 | 256 | 474.0523 | 473.8544 | 1.00347x |
| replication | 1 | 64 | 120.4037 | 120.4049 | 0.99999x |

The justified conclusion is narrow: V24 is a repeatable `0.35-0.71%` B256
improvement; B64 is a tie. Use explicit `launch_down_route_mix_next_start` as
the verified B256 path. Do not claim the isolated stage as a broad win: its
K32 fusion is faster at B64 but slower at B256/B4096 in both repetitions.

## V26: K=16 only on 65 route-to-route Down calls

V26 changes no model semantics or graph topology. It replaces the K32
`128x256x32` Down geometry with `128x256x16` only at the same 65 fused
route-to-route boundaries. Shared mainloop storage falls from 48 to 24 KiB.
The custom SM75 wrapper compiles to exactly 128 registers/thread, zero stack
and zero local spill, allowing two 256-thread CTAs to fit the T4 register and
shared-memory budgets.

Archive SHA256:
`4c7615bc8f63550534e4c083a08a921d29cfabf3a05c6bb5b8e5d2334e29e606`.
The independent audit verifies 43 successful stages, 256 standalone cases,
16 zero-error sanitizer logs, byte-exact B5/B17/B31 comparison and all 749
manifest hashes.

Isolated Down confirms the occupancy hypothesis:

| B | K32 ms | K16 ms | Paired speedup |
|---:|---:|---:|---:|
| 64 | 0.089867 | 0.100531 | 0.89490x |
| 256 | 0.358267 | 0.332310 | 1.05408x |
| 4096 | 6.626522 | 6.097235 | 1.08394x |

But 65 substitutions are too small to produce an end-to-end win:

| Pass | B | V24 ms | V26 ms | Paired speedup |
|---:|---:|---:|---:|---:|
| 0 | 64 | 115.5285 | 116.7973 | 0.98914x |
| 0 | 256 | 462.4128 | 464.6367 | 0.99525x |
| 1 | 256 | 472.3107 | 473.5307 | 0.99942x |
| 1 | 64 | 120.3112 | 121.3911 | 0.99173x |

Only 6/24 full-graph pairs favor V26. Therefore V26 is not promoted. The next
bounded experiment applies K16 to the additional 191 ordinary fused
Down-to-next-norm transitions and measures B64/128/192/256 against V24. Static
batch geometry is an architectural specialization, not a fallback and not a
deletion of routes or calls.

Raw evidence:

- `test_results/kaggle_t4_e2e57_native_v24_down_route_mix_next_start/`
- `test_results/kaggle_t4_e2e57_native_v24_down_route_mix_next_start_rep2/`
- `test_results/kaggle_t4_e2e57_native_v26_down_route_mix_next_start_k16/`
- `test_results/local_e2e57_down_route_mix_next_start_k16_fullgraph/v26_independent_audit.json`

Useful TFLOP/s remains workload-normalized arithmetic, not a hardware-counter
Tensor Core utilization measurement. These synthetic nonzero runs are not
trained-checkpoint or beam-search solve-quality evidence.

## V27: K=16 on 256 of 258 core Down calls

V27 extends the K16 geometry to all 191 ordinary fused Down-to-next-norm
transitions while retaining the 65 K16 route-to-next-start transitions. The
last base Down and last route-end Down remain K32, so the exact scope is
256/258 core Down calls. Model semantics and graph topology are unchanged.

Archive SHA256:
`140b004b193ee887e6348dead06085bd96069e88fc9d2667282506c7e2b7e61a`.
The independent audit verifies 48 successful stages, all 749 archived source
hashes, 384 standalone cases, 18 zero-error sanitizer logs, and byte-exact
B5/B17/B31 comparison with V24. The two K16 wrappers compile to 127 and 128
registers/thread respectively, with zero stack and local spill.

| Pass | B | V24 ms | V27 ms | Paired speedup | Pair wins |
|---:|---:|---:|---:|---:|---:|
| 0 | 64  | 119.72 | 122.50 | 0.98x | 1/6 |
| 0 | 128 | 252.26 | 249.31 | 1.01x | 6/6 |
| 0 | 192 | 381.84 | 387.17 | 0.99x | 0/6 |
| 0 | 256 | 521.49 | 527.83 | 0.99x | 0/6 |
| 1 | 256 | 547.65 | 556.22 | 0.99x | 0/6 |
| 1 | 192 | 433.54 | 439.98 | 0.99x | 0/6 |
| 1 | 128 | 292.52 | 294.07 | 0.99x | 1/6 |
| 1 | 64  | 136.23 | 138.95 | 0.98x | 0/6 |

Only 8/48 full-graph pairs favor V27; the isolated Down-to-next-norm K16
operator is also slower than K32 on the T4 at B64, B256 and B4096. The single
B128/pass0 win does not replicate in pass1. **Do not promote V27.** V24 remains
the fastest verified explicit path for B256, while B64 remains a statistical
tie versus its immediate control.

Artifacts:

- `test_results/kaggle_t4_e2e57_native_v27_down_fused_k16_256/`
- `test_results/local_e2e57_down_route_mix_next_start_k16_fullgraph/v27_independent_audit.json`

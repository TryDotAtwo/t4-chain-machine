# Full66 packed GateUp / compact SwiGLU epilogue — 2026-08-31

## Controlled change

The three core GateUp weight matrices are permuted once, outside inference:
planar output columns `[G0,...,G767,U0,...,U767]` become
`[G0,U0,G1,U1,...,G767,U767]`. Each column still stores 256 contiguous FP16
weights in ordinary ColumnMajor layout (not ColumnMajorInterleaved).

One SM75 CUTLASS GEMM computes `M x 1536 x 256`. Its stock mainloop and shared
accumulator shuffle are preserved. A paired output iterator reduces adjacent
Gate/Up values with the existing FP32 SwiGLU expression, then stores only
`M x 768` FP16 activation. No global Gate/Up intermediate is written.

Geometry remains CTA128x256x32, warp64x64x32, instruction16x8x8, two stages,
FP16 accumulation. The paired epilogue requires no cross-lane exchange. Its
whole fragment is 16 halfs/thread, reduced to eight halfs: two 8-to-4 accesses.
The iterator halves column coordinates only; row predicates/stepping retain
the library mapping. There is no split-K or fallback.

The explicit `launch_packed_gateup` API uses the full-batch half2-norm path.
Only core matrices are interpreted as packed; the same-size middle blocks
remain planar. Attention, Down, residuals, per-call gates/norms/embeddings,
pyramid, all57tokens, 3x8 base and all66 routes are unchanged: 258 core calls.
The original/default launch APIs remain available and unchanged.

## Expected effects, not measured traffic

- Same useful matrix FLOPs and six N-CTAs per M tile versus three Gate plus
  three Up CTAs. This is not reduced arithmetic or a doubled accumulator tile.
- One fewer kernel per core call, or 258 fewer kernel boundaries per full
  evaluation. Core-program launches change 2196 to1938, excluding stem/tail.
- Gate write/read removed: `4*768=3072` logical bytes/token, or
  `175104` bytes/parent/core call. Actual DRAM/L2 traffic needs counters.
- Final F-wide activation still goes to global memory for Down. Workspace
  allocation is unchanged. Benchmark keeps both original and packed weights
  allocated, though each variant consumes only its own layout.
- SM75 CUDA12.5 compilation:146 registers/thread, zero stack/spill bytes;
  dynamic shared-memory union48KiB. These are compiled resources, not measured
  occupancy or Tensor Core utilization.

This differs from the previous slow custom-WMMA dual GateUp and full-MLP
fusions: it preserves the large CUTLASS mainloop and only contracts the output
store. It also does not repeat the unsuccessful tiny-parent tiling experiment.

## Local validation

- TDD RED: unit compiled against an explicit unsupported stub and failed at
  the paired launch. GREEN:48 eager/captured cases pass byte-for-byte against
  the original two CUTLASS GEMMs; all outputs finite, guards intact, inputs and
  packed weights unchanged. M=1,2,7,17,57,64,127,128,129,456,1767,3648;
  two nonzero weight scales, 8-byte and16-byte output alignment.
- Unit graph has exactly one node. Invalid shape, null pointer and alignment
  requests fail explicitly. No fallback is used to satisfy these tests.
- Full66 B5/B31 native outputs match original half2 byte-for-byte. Both independent
  PyTorch numerical smoke oracles pass unchanged thresholds. The known
  RMSNorm-epsilon distinction is still reported separately.
- The benchmark's shared score buffer must be NaN-poisoned before eager and
  captured checks and before each final sample (outside its timed interval).
  Otherwise a missing writer could inherit valid half2 scores. This issue was
  found in review; separate Python parity already uses independent NaN-filled
  output buffers. A deliberately no-op benchmark writer is a negative gate
  test, never a performance candidate or runtime fallback.
- The negative regression was observed RED in all three phases (old benchmark
  accepted a no-op with exit0), then GREEN (fixed benchmark rejected it with
  exit3, not a CUDA error/crash). The actual candidate still passes all six
  eager/captured/final output checks. `test_e2e57_write_guard.cu` injects faults
  only through its test translation unit; production has no fault switch.
- Full CPU suite:293 passed. Notebook/packaging validation:18 passed after the
  final archive was generated.
- Standalone GateUp timing harness B64/B256/B4096 also passes pre/post
  byte/guard checks. Its local speed is not T4 evidence.
- Local device:RTX3070Laptop SM86, executing SM75-targeted builds. Local logs
  are under `test_results/local_e2e57_packed/`.

## T4 protocol and status

Kaggle runner `--experiment packed_gateup` gates timing behind standalone
unit tests, memcheck/synccheck, original/half2 numerical parity and packed
full66 parity at B5/B17/B31. Standalone GateUp and fullgraph timings are
reported separately. Both use matched nonzero weights and AB/BA ordering;
packing is outside timing. Fullgraph uses B64/B256, six pairs and two passes
with reversed batch order. No training, solving-quality claim or beam-search
speedup is inferred from synthetic score fixtures.

Useful full-model work is23,073,755,136 FLOP/parent, including strict causal
attention. Isolated GateUp work is `4*M*256*768` FLOP. Do not compare their
TFLOP/s numerators as if they were the same execution scope. T4 uses GDDR6,
not HBM; no memory-bandwidth or utilization counter claim is made.

Kaggle notebook version20: `trydotatwo/t4-chain-e2e57-native`.
Source archive: `kaggle-source-e2e57-v20b-packed-upload/e2e57_source.zip.bin`,
741 allowlisted files plus manifest, SHA256:
`b5d60ebe7c3cc3f77cdd90e8ab56d8f6d763222e628f75734e074de39783697b`.
The initial uploaded archive was superseded before notebook submission to
include the reviewed score-write guard. It was not timed as v20.

## Verified T4 result

Version20 completed all23 stages successfully. Artifacts are in
`test_results/kaggle_t4_e2e57_native_v20_packed_gateup/`.
The source manifest matches the pinned archive (all741 file hashes verified).
Downloaded benchmark/library hashes match `e2e57.json`:

- benchmark: `860ae04a2c7cdb5158fc9a8d1325419ec0a0799d9534bd14300af4ae0f9814b4`
- library: `c9b71146139410a590e04a98fdeb747125b9e1ac8c36ea8be4ddf03219bb7618`

T4 validation includes48 standalone eager/captured cases, full66 nonzero
native/PyTorch numerical parity at B5/B17/B31, and byte equality to original
half2 at all three sizes. All six memcheck/synccheck logs report zero errors.
The fullgraph's24 output checks are finite, nonzero, byte-exact and protected
against stale scores. Every one of its24 paired timing comparisons favors
the packed candidate. Both independent raw-log re-parses reproduce the saved
summary exactly (48 fullgraph timing samples).

### Full model, same nonzero weights and all258 core calls

Each entry is a separate process/pass, not an optimum pooled across runs.
Ratio is median of per-sample half2/packed ratios; throughput uses median time.

| B | Pass | Half2 ms | Packed ms | Paired speedup | Half2 TFLOP/s | Packed TFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|
|64|0|136.541|120.363|1.1320x|10.815|12.269|
|64|1|141.457|124.853|1.1339x|10.439|11.828|
|256|0|523.149|490.072|1.0681x|11.291|12.053|
|256|1|534.044|499.179|1.0684x|11.061|11.833|

This is13.2–13.4% more throughput at B64 and6.8% at B256. It is not the
comparison with a classical transformer, not a beam-step benchmark, and not
a trained puzzle-solving quality result. Earlier v17/v19 absolute times must
not replace these matched controls: GPU operating conditions differ.

### Isolated GateUp, same matrix FLOPs

Eight AB/BA pairs per size, ten graph replays per sample. Control includes two
GEMMs and SwiGLU epilogue; candidate includes one paired GEMM. Pre/post output
and buffer-guard checks pass at all three sizes.

| B | Control ms | Packed ms | Paired speedup | Control TFLOP/s | Packed TFLOP/s |
|---:|---:|---:|---:|---:|---:|
|64|0.163595|0.100586|1.6357x|17.537|28.522|
|256|0.630253|0.517536|1.2233x|18.208|22.174|
|4096|11.761378|10.329785|1.1515x|15.611|17.775|

B256 isolated timing has substantial within-run drift: packed0.410–0.726ms,
control0.567–0.821ms; per-pair speedups range1.103–1.384x. Do not present its
median as a clock-controlled constant. The isolated test has no synchronized
clock telemetry. The stable B64 median28.52TFLOP/s is an observed result for
this operation, not a sustained whole-model rate or a hardware ceiling.

### Resources and telemetry

Kaggle CUDA12.8 compilation confirms146 registers/thread and zero stack/local
bytes for both the original128x256 SwiGLU GEMM and the paired kernel. Dynamic
shared remains48KiB; cuobjdump's zero static shared bytes is not zero usage.

Fullgraph telemetry:32 successful external queries, zero query errors; GPU0
54–66C, SM885–1590MHz, memory5000MHz, power36.34–69.49W against70W limit.
GPU1 remains unused. These are polled operating conditions, not measured
Tensor Core utilization, DRAM/L2 traffic, or proof of a specific throttling
cause. In particular, they do not justify claiming65TFLOP/s for the full model.

## Decision and next experiment

Keep `launch_packed_gateup` as the faster, verified fullbatch candidate and
the baseline for the next controlled fusion. Do not silently change existing
launch APIs: their callers supply planar weights, while this API explicitly
requires offline packed core weights. Retain original half2 as the matched
control. No model/pruning/route-order change is needed for this gain.

Next candidate: core Output GEMM + residual RMSNorm. N256 gives each CTA full
row ownership; the stock epilogue maps each row to16 lanes in one warp, so a
warp-local reduction may avoid additional shared-memory capacity. Exact
half2 reduction order and the unrounded residual denominator/stored-FP16
numerator must be preserved. This is a feasibility result only: implementation,
compiled register usage, CUDA parity and T4 timings are still required.

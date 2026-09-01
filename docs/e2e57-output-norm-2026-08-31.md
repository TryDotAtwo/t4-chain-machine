# Full66 Output + residual RMSNorm fusion — 2026-08-31

## Controlled change

The explicit `launch_output_norm` / `t4chain_e2e57_launch_output_norm` path
uses the verified fullbatch half2 + packed GateUp implementation as its control.
Only the 258 core Output projections change: one CUTLASS GEMM now stores both
the residual update and its normalized version. The global intermediate
Output matrix and the separate residual-RMSNorm launch disappear. All57tokens,
3x8 base calls, all66 sequential routes/234 route calls, pyramid, attention,
Down, and per-call gates/embeddings/norms remain unchanged. Middle/outer blocks
remain on their prior path, including middle blocks with the same D256/F768.
No fallback, pruning, zero-weight substitution or route regrouping is used.

`native/include/t4chain_output_residual_norm_sm75.cuh` preserves stock
SM75 FP16-accumulating MMA and the accumulator shuffle: CTA128x256x32,
warp64x64x32, instruction16x8x8, two stages. N256 is the entire output width,
so a CTA owns complete rows. Each row is mapped to16 lanes in one warp;
each lane owns two eight-half accesses, separated by128 columns.

The epilogue keeps the exact existing rounding boundaries:

1. Output GEMM result is FP16, with the same accumulation order.
2. Residual plus gated update is computed in FP32.
3. The denominator uses that **unrounded** FP32 result.
4. The stored residual and numerator are rounded to FP16 first.
5. The original half2 sum-of-squares reduction tree is reproduced with width8
   and width16 warp shuffles, followed by the existing epsilon and gamma math.

No extra CTA barrier or shared-memory allocation is introduced. Predicated
M-tail loads are explicitly zero-initialized; masked threads still participate
in the warp shuffles. Residual input may exactly alias stored residual; all
other input/output overlap is forbidden. Output weights remain ordinary
ColumnMajor, while the three GateUp matrices retain the existing offline
interleaved layout. Existing/default entrypoints still accept planar weights
and are not silently redirected to the new path.

## Resource and traffic accounting

- Identical useful matrix FLOPs. Logical Output write+read removed:
  `4*256*57 = 58,368 bytes` (57KiB) per parent/core call. At B256 and258 calls
  this is3.59GiB of logical transfers, **not measured DRAM or L2 traffic**.
- Fullgraph local capture confirms1999→1741 total nodes and1997→1739 kernel
  nodes, a reduction of exactly258. The two non-kernel nodes remain unchanged.
- Local SM75 CUDA12.5 compilation:146 registers/thread, zero stack/spill
  stores/spill loads; shared-memory union48KiB. Target compiler resources are
  confirmed below independently.
- The48KiB CTA allocation allows one resident CTA per Turing SM's64KiB shared
  memory capacity. This is8 resident warps against32 possible, an analytical
  occupancy bound for this kernel, **not a Tensor Core utilization measurement**.
  Turing's96KiB shared/L1 pool is partitioned64/32 or32/64, not an extra96KiB
  L1 cache. [NVIDIA Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html#occupancy).

## Local correctness and harness validation

- TDD RED: the real unit compiled against an unsupported candidate stub and
  failed at candidate dispatch. GREEN:132 eager/captured output cases are
  byte-exact for both stored residual and normalized output.
- M=1,17,57,127,128,129,456,1767; gates0,.3,1.1,-.75; in-place/out-of-place
  residual; exact one-node graph; input immutability and output guard checks.
- Independent identity-GEMM fixture distinguishes the required unrounded
  denominator from an incorrect rounded denominator: stored1 but normalized
  half(.99951171875), with both signs tested.
- Full66 B5/B17/B31: zero differing bytes against packed GateUp. Both existing
  independent PyTorch numerical smoke oracles pass unchanged thresholds.
  Known near-tie argmin differences versus PyTorch remain; this is not trained
  quality evidence. Native-versus-native outputs and rankings are identical.
- Fullgraph shared score buffers are NaN-poisoned before eager, captured and
  final-timed checks. The existing no-op regression rejects all three phases
  with benchmark exit3; no production fault switch exists.
- Standalone stage timing validates final **timed** outputs of both variants
  after NaN poisoning outside events. B64/B256/B4096 prechecks and final checks
  pass locally. Separate stage timing never substitutes for whole-model timing.
- CPU suite321 passed; generated notebook/package checks22 passed.
- Local deviceRTX3070Laptop SM86 executes SM75-targeted builds. Its timings
  are not T4 performance evidence. Logs: `test_results/local_e2e57_output_norm/`.

## T4 protocol and provenance

Kaggle notebook version21 completed all27 stages. The downloaded GPU inventory
and every fullgraph metadata record explicitly identify **Tesla T4**. The
runner's CC7.5 gate alone would also accept other Turing GPUs; actual device
identity is therefore checked independently here.

Notebook `trydotatwo/t4-chain-e2e57-native`, experiment `output_norm`.
Source archive `kaggle-source-e2e57-v21-output-norm-upload/e2e57_source.zip.bin`,
743 allowlisted files plus manifest; SHA256:
`f8ec42cd68b69f151a4046e5539f2026b93fd238606a098729e6e6e76dac40cd`.

Runner gates measurement behind unit tests, eight memcheck/synccheck runs,
original/half2 PyTorch parity, and candidate parity B5/B17/B31 against packed
GateUp. Fullgraph comparison uses identical packed weights, B64/B256, six
AB/BA pairs per process, two passes with reversed batch order. It requires
exactly258 fewer graph/kernel nodes before collecting samples.

Useful full-model numerator:23,073,755,136 FLOP/parent, dense GEMMs plus useful
causal QK/AV only. Isolated Output+Norm numerator: `2*M*256*256` GEMM FLOPs;
RMSNorm, residual and reduction arithmetic remain in elapsed time but not
that GEMM-work numerator. Neither metric measures Tensor Core utilization.
The advertised [T4 mixed-precision65TFLOP/s](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf)
is a hardware peak, not a demonstrated full-model rate.

## Verified T4 results

Artifacts: `test_results/kaggle_t4_e2e57_native_v21_output_norm/`.
The743-file source manifest matches the pinned archive and embedded run
manifest. Downloaded binaries match the recorded SHA256 values:

- benchmark: `096c4200f8d3eb59aa289a12c922757c17bfc2b0009f683d57923b259db238e6`
- library: `f5200d165698c89713d66be75067f3815e6abe8721b477d4fefc4b16356c0f85`

All132 standalone eager/captured cases pass byte-for-byte for both outputs;
guards and finite-element counts pass. All eight sanitizer logs report zero
errors. Full66 B5/B17/B31 byte comparisons against packed GateUp have zero
mismatched bytes/values. Both PyTorch smoke oracles pass unchanged thresholds.
The fullgraph has24 finite/nonzero/byte-exact output checks, with score poison
outside timing; captured kernels1997→1739 and total nodes1999→1741 at both
batch sizes. Independent raw-log re-parsing reproduces the four saved summaries
exactly (48 timing records). All24 paired comparisons favor the candidate,
but B64 pass0 includes a near-noise pair of1.000344x.

### Full model: matched packed GateUp control

Each row is a separate process/pass; speedup is median of six paired ratios,
not the ratio of pooled medians. TFLOP/s uses the useful full-model numerator.

| B | Pass | Packed control ms | Output+Norm ms | Paired speedup | Control TFLOP/s | Fused TFLOP/s |
|---:|---:|---:|---:|---:|---:|---:|
|64|0|120.096|118.745|1.01108x|12.296|12.436|
|64|1|124.279|121.771|1.02035x|11.882|12.127|
|256|0|488.831|476.128|1.02736x|12.084|12.406|
|256|1|497.407|484.456|1.02636x|11.875|12.193|

The fullgraph gain is modest:1.1–2.0% at B64 and2.6–2.7% at B256, beyond the
already optimized packed GateUp control. It is not a multiple-fold speedup.
Do not multiply this result by a previous version's speedup as if measured
in one experiment, nor substitute an older absolute baseline with different
GPU conditions. No classical-transformer or trained beam-search comparison
was run here.

### Isolated Output + residual RMSNorm

Eight AB/BA pairs per size, ten graph replays per sample. Both variants use
identical nonzero context/weights/residual/gamma; prechecks and final-timed
byte/guard checks pass. The control consists of GEMM plus a separate norm;
the candidate is one GEMM with the fused epilogue.

| B | Control ms | Fused ms | Paired speedup | Control GEMM-work TFLOP/s | Fused GEMM-work TFLOP/s |
|---:|---:|---:|---:|---:|---:|
|64|0.054227|0.041787|1.29663x|8.818|11.443|
|256|0.205317|0.153451|1.33857x|9.315|12.464|
|4096|3.303762|2.710435|1.22733x|9.263|11.290|

This accelerates the selected operation22.7–33.9%, but not the rest of the
graph. It is a separate fixture and execution scope, so its times should not
be summed into a purported measured fullgraph breakdown. Its GEMM-work
TFLOP/s includes norm time but excludes norm arithmetic from the numerator.
No synchronized clock telemetry was collected for this isolated test.

### Target resources

Target `kernel_resources.log` confirms146 registers, zero stack and local
bytes for the new OutputNorm kernel; dynamic shared remains48KiB. The
cuobjdump static-shared field being zero does not mean zero shared memory.
No hardware tensor-pipe, DRAM/L2 or stall counters were collected, so a strict
compute-bound claim or measured percentage of Tensor Core utilization would
still be unsupported.

Fullgraph telemetry contains32 successful external queries and zero query
errors. GPU0 readings span62–74C, SM960–1590MHz, memory5000MHz; reported power
spans32.19–76.04W with a configured70W limit. These are polled sensor readings
(including transients above the configured limit), not proof of a specific
throttling cause. GPU1 remains unused in this per-card experiment. Clocks were
not locked; no fixed optimal batch or sustained maximum is established.

Two independent audit records preserve the checks:
`test_results/local_e2e57_output_norm/root_v21_artifact_audit.json` and
`test_results/local_e2e57_output_norm/v21_independent_audit.json`.

## Decision and next controlled experiment

Retain explicit `launch_output_norm` as the next verified fullbatch candidate,
with `launch_packed_gateup` as its matched control. The gain is real in this
run but small; it does not establish a throughput ceiling. Keep existing
planar/default APIs unchanged and retain all earlier success/failure reports.

The next candidate was to fuse Down's existing half-precision residual epilogue with
the following call's input RMSNorm and embedding. Only23 consecutive base
transitions and168 interior-route transitions qualify:191 total. Do not
cross a route start/mix boundary. Hidden must still be stored for the next
residual, so the estimated saving is only one hidden read (28.5KiB/parent
per eligible transition), not both a write and read. Preserve the exact
half-rounded Down result first, then the next input norm's own unrounded
embedding-sum numerator/denominator semantics. This experiment is now complete:
see [the v22 report](e2e57-down-next-norm-2026-09-01.md).

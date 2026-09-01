# Full66 compact core GEMM geometry — 2026-08-31

## Question and controlled change

The v18 compact parent traversal lost against ordinary full-batch half2.
At P8 the original 128x256 GEMMs launched only 4 Output/Down CTAs on 40 T4
SMs. This experiment changes only the five core GEMMs to CTA64x64x32 /
warp32x32x32, preserving the compact activation lifetimes from v18.

Matched modes:

- `half2`: ordinary full-batch native half2 control.
- `compact`: v18 compact parent tiles, original CTA128x256x32 GEMMs.
- `compact64`: identical compact traversal, core-only CTA64x64x32 GEMMs.

The stem/tail retain their original operators. Attention, route order, weights,
per-call parameters, epsilons, FP16 rounding, instruction16x8x8, Ktile32,
two pipeline stages and existing SwiGLU/residual epilogues remain unchanged.
There are still 57 tokens, 3x8 base calls plus all66 routes/234 route calls,
258 total core calls. No pruning, trained-quality claim, fallback or automatic
dispatch was added. `launch_core_compact64` is an explicit experimental API;
the default evaluator is unchanged.

## Resource and grid effects

| Resource | Original128x256 | Compact64x64 |
|---|---:|---:|
| Warp tile |64x64x32|32x32x32|
| Threads/CTA |256|128|
| Mainloop shared storage |48KiB|16KiB|
| Epilogue shared storage |8.5KiB|2.5KiB|
| Shared storage union |48KiB|16KiB|
| Local CUDA12.5 SM75 Linear registers/thread |146|68|
| Local CUDA12.5 SM75 SwiGLU registers/thread |146|70|
| Kaggle CUDA12.8 SM75 Linear registers/thread |146|67|
| Kaggle CUDA12.8 SM75 SwiGLU registers/thread |146|69|
| Local and Kaggle stack/local bytes |0/0|0/0|

The shared-storage sizes follow the instantiated CUTLASS types; cuobjdump
reports zero *static* shared bytes because the kernel requests dynamic shared
memory. Register numbers are compiled allocations, not measured occupancy or
Tensor Core utilization. Actual Kaggle compiled allocations are included above
and saved in `kernel_resources.log`; neither geometry spills to local memory.

At P8 (M456), CTA counts change QKV8->40, Output/Down4->32 and Gate/Up12->96.
Attention remains8 CTAs. This does not alter the number of CUDA Graph nodes:
2196 core kernels per parent tile, with the same 32-tile capture limit.

Smaller tiles also change padding and operand reload traffic. QKV N320 no
longer rounds up to512 columns at CTA level. Both modes perform the same useful
model work, but they need not execute identical padded FLOPs. Any speedup
cannot be attributed solely to cache locality or occupancy without counters.

Compact touched-address union remains171KiB/parent, not measured DRAM traffic
and not reduced Workspace allocation. All alias lifetimes and one-stream
ordering are unchanged from v18; multiplicand A never aliases destination D.

## Local verification

- SM75 DLL and benchmark compile successfully with CUDA12.5.
- 238 CPU tests pass. New CLI/ABI/parser checks had a verified failing state;
  packaging tests also catch experiment-name drift in the version marker.
- On RTX3070Laptop, B5/P2, B17/P8 and B31/P12 complete all66 routes and match
  ordinary native half2 byte-for-byte, including tail sizes1 and7.
- Both PyTorch numerical oracles pass unchanged smoke thresholds. Known
  near-tie argmin differences against PyTorch remain; native-vs-native has none.
- B5/P2 eager and captured-graph checks pass for all three modes, with finite,
  nonzero and byte-identical final outputs.
- Local Compute Sanitizer's earlier target-launch failure is not reclassified
  as a pass. Actual T4 memcheck/synccheck are mandatory before timing.

Artifacts: `test_results/local_e2e57_geometry/`. These SM86 correctness runs
are not T4 performance evidence.

## Kaggle v19 provenance and protocol

Kernel: `trydotatwo/t4-chain-e2e57-native`, version19.
Archive: `kaggle-source-e2e57-v19-upload/e2e57_source.zip.bin`.
SHA256: `39eab92f33d28b29bc924e71ee8ee24e44e4bf9a86a8c79297c80bcb7953d7b1`.
All737 manifest-listed files match the uploaded source. The notebook pins the
exact archive hash; no loose source or old runtime is selected.

Gates: attention/norm CUDA unit tests; attention memcheck/synccheck; baseline
and half2 dual-oracle parity; three compact64 tail-tile dual-oracle and strict
byte-exact comparisons; full geometry memcheck/synccheck; then timings.

Timings use B64/B256 x P8/P16/P32/P64, six measured rounds and three warmup
rounds, two reverse-order passes. Within each round the three modes rotate.
All variants must pass byte equality before and after CUDA Graph timing.
One T4 is active, the second unused. External 1-second clock/power telemetry
is retained but is not hardware traffic or utilization measurement.

## Completed T4 results

Downloaded75 JSON/log artifacts to
`test_results/kaggle_t4_e2e57_native_v19_core_geometry/`.
All18 stages returned0, including the full geometry memcheck and synccheck:
both report0 errors. All three compact64 tail-tile tests match native half2
byte-for-byte on T4. Unit tests and unchanged PyTorch numerical smoke gates
pass. The output is finite/nonzero; this remains synthetic performance and
numerical-equivalence evidence, not trained puzzle-solving quality.

All16 raw runs /288 timing samples /48 output checks were independently
reparsed; recomputed summaries match both standalone and embedded results.
The downloaded737-entry manifest equals the hash-verified immutable archive.

Median full-evaluator milliseconds, pass0 / pass1:

| B | Core tile | Half2 control | Compact128x256 | Compact64x64 |
|---:|---:|---:|---:|---:|
|64|8|155.2 /149.0|360.1 /355.4|269.5 /260.9|
|64|16|155.4 /150.1|218.9 /213.6|202.0 /195.5|
|64|32|155.6 /153.3|170.5 /168.1|186.5 /182.7|
|64|64|155.8 /156.2|153.4 /155.0|188.2 /187.7|
|256|8|594.2 /610.6|1373.9 /1374.0|1047.6 /1059.0|
|256|16|607.2 /610.6|822.4 /821.9|795.1 /794.7|
|256|32|613.1 /606.9|665.2 /663.3|743.8 /741.1|
|256|64|608.0 /603.6|617.3 /613.7|756.0 /752.7|

**Decision: do not promote compact64.** It loses against ordinary half2 in
all16 matched cases. The paired half2/compact64 median ratios range0.5666–0.8333;
even the best matched throughput gain is negative. The sign of the result is
stable across both passes, so pooling different clock conditions is unnecessary.

Within the same compact traversal, changing the GEMM geometry helps P8 by
1.2875–1.3326x and P16 by1.0278–1.0680x. It instead reduces throughput at P32
by8.3–11.1% and at P64 by17.4–18.6%. These are **medians of within-round paired
ratios**, not ratios of latency medians. For example, B64/P16/pass0 has paired
compact/compact64 median1.06181 whereas218.8646/202.0346=1.08330.

The fastest compact64 setting among these B256 cases is P32:741.1–743.8ms,
344–345 parents/s and7.94–7.97 useful TFLOP/s. Its matched half2 control is
606.9–613.1ms,418–422 parents/s and9.63–9.73 useful TFLOP/s. The work count is
23,073,755,136 useful GEMM+attention FLOP/parent, excluding padded instructions
and small auxiliary operators; this is not Tensor Core hardware utilization.
Do not compare these numbers directly with historical zero-weight timings.

All16 telemetry monitors stopped;281 queries succeeded. GPU0 samples range
75–82C,720–1590MHz SM clock,5000MHz memory clock and38.37–83.15W with a reported
70W power limit. This records changing operating conditions, not proof of
thermal throttling. Polled telemetry does not identify a kernel's bottleneck.

## Interpretation and next gate

The experiment verifies a real small-tile geometry benefit, but that benefit
does not make whole-program parent tiling competitive. Lower register/shared
footprints and a wider grid are therefore insufficient for this schedule.
This does not refute useful weight reuse, prove a compute limit, or establish
which memory level is the bottleneck.

Still unchanged: attention has onlyP CTAs, each tile pays2196 sequential kernel
boundaries, and activations cross kernel boundaries through global addresses.
More GEMM CTAs can also increase operand traffic. Their separate contributions
have not been measured by this experiment. Hardware memory/Tensor Core counters
are absent; cache residency must not be inferred from capacity alone.

Before another implementation change, obtain an operator/kernel-boundary
breakdown for the same full66 graph and small-tile regime. Distinguish attention,
GEMM, launch/dependency cost and actual DRAM/L2 traffic where counters are
available; preserve an uninstrumented matched control. Do not replace the graph
with grouped independent calls or repeat a previous failed fusion without new
evidence. Existing default and half2 APIs remain unchanged.

# Full66 core locality experiment — 2026-08-31

## Question and invariant graph

Does a chain-aware parent traversal and lifetime-aliased scratch improve the
full native evaluator over the existing half2 implementation? This is not a
comparison against a classical transformer and not a training/solve-quality run.

Unchanged: 57 tokens, widths384→256→256→256→384, FP16 CUDA/CUTLASS, 3×8 base,
all66 sequential learned routes /234 route calls, 258 total core calls, original
route order, per-call parameters, causal attention, rounding and epsilon choices.
The old4-register runtime is not involved. No pruning or fallback was added.

## Three matched modes

- `half2`: existing full-batch half2 control.
- `tiled`: full-batch stem and tail; each independent parent tile traverses
  the entire unchanged core program. Core scratch reuses its allocation prefix.
- `compact`: same tiling, plus the alias layout below.

Only hidden is offset by `parent0*57*256`. Route/step descriptors remain indexed
by program position, never by parent. Attention and RMSNorm do not reduce across
parents, so moving the parent-tile loop outside the core preserves dependencies.
There is one stream; concurrent tiles cannot share this arena.

## Compact lifetime layout

Let M=57×tile_parents; offsets and counts below are in FP16 elements.

| Storage | Size | Use |
|---|---:|---|
| hidden | 256M | persistent residual stream; residual normalization and Down C/D in place |
| route origin | 256M | saved until the current route finishes |
| normalized | 256M | RMSNorm/QKV input, output-projection update, normalized MLP input |
| arena | 768M | QKV[0,320M) and context[320M,576M); then gate; then activation |

QKV and context coexist without overlap. Both die before Gate. Up+SwiGLU reads
source C and writes the same C/D element; Down similarly supports C==D. No GEMM
multiplicand A aliases destination D. RMSNorm preserves the existing stored-FP16
numerator and unrounded-FP32 denominator boundary.

Touched address union: **349.125→171 KiB/parent**, not measured DRAM traffic and
not a reduction of total allocated VRAM. The public Workspace capacity contract
is unchanged; full-batch skip tensors remain allocated but untouched during core.

One current cell's five matrix tensors occupy1440KiB, with approximately2KiB
of active norm/embedding vectors. P8 gives an optimistic hot capacity estimate
of2810KiB; P12 gives3494KiB; P16 already gives4178KiB, exceeding4MiB T4 L2.
Cache capacity alone does not guarantee retention. Keeping a pair of cells is
a different budget; this estimate never assumes all three cells fit.

Important counter-pressure: P8 launches only4 output/Down CTAs,8 QKV CTAs,
12 Gate/Up CTAs and8 attention CTAs on40SMs. Shrinking the tile can sacrifice
parallelism. This is why the experiment includes both cache-fitting and larger
tiles and does not promise compute-bound execution.

Core traversal costs2196 kernels/tile (258×8 +66×2). The benchmark rejects more
than32tiles before allocation: at32tiles each candidate graph is approximately
70k nodes. Million-node B4096/P8 graphs are explicitly outside this experiment.

## Verification completed locally

- 214 CPU tests pass; initial missing `--locality` CLI exited2 before implementation.
- SM75 build succeeds with CUDA12.5; CUTLASS emits existing constexpr warnings.
- RTX3070Laptop full66 nonzero parity is byte-identical to ordinary native half2:
  tiled B5/P2; compact B5/P2, B17/P8 and B31/P12. Tail sizes1 and7 are covered.
- Both PyTorch epsilon oracles pass the unchanged numerical smoke gates.
  PyTorch near-tie argmin differences remain; there are no differences against
  the native half2 control. This is not trained-model quality evidence.
- B5/P2 eager and captured-graph checks pass before timing, and final graph
  outputs remain byte-identical, finite and nonzero for all three modes.
- Local Compute Sanitizer could not launch the target application (exit1/13),
  including absolute and short-path attempts. No local sanitizer pass is claimed.
  Target-T4 memcheck/synccheck are mandatory gates before the performance sweep.

Artifacts: `test_results/local_e2e57_locality/`. SM86 smoke timings are not T4
performance results and are not used to select a production schedule.

## Kaggle v18 protocol and state

Kernel: `trydotatwo/t4-chain-e2e57-native`, version18. Exact archive SHA256:
`63264cf689e55deb5041a927f7ce747f43e2a3ae7614692f30ec2567ec43f699`.
Source archive includes737 files and validates every archived source hash.

Order: CUDA unit tests and attention sanitizers; baseline/half2 dual-oracle
parity; four locality parity cases; full locality memcheck/synccheck; then
B64/B256 × P8/P16/P32/P64, two reverse-order passes, three warmup rounds and
six measured rounds with rotated half2/tiled/compact ordering. B64/P64 isolates
aliasing without changing core batch size. Each measured run gates byte equality
before and after timing. One T4 is active; the second is unused.

Raw samples, per-pass paired speed ratios, source/binary hashes and external
1-second GPU telemetry are preserved. Telemetry is outside CUDA-event intervals
but can still perturb execution. No DRAM/L2 hardware counters are collected;
capacity estimates must not be reported as measured cache hits or bandwidth.

## Completed T4 v18 results

Downloaded76 JSON/log artifacts to
`test_results/kaggle_t4_e2e57_native_v18_core_locality/`.
All18 stages pass. Four full-model locality parity cases are byte-exact against
native half2 on T4. Full locality memcheck and synccheck report0 errors. All737
source hashes match the uploaded archive and the current measured source files.
All16 raw runs /288 timing samples /48 output checks were reparsed; computed
summaries match the downloaded summaries. No fallback or changed tolerances.

Median full-evaluator milliseconds, pass0 / pass1:

| B | Core tile | Half2 control | Tiled | Compact |
|---:|---:|---:|---:|---:|
|64|8|148.5 /143.0|363.4 /362.6|343.2 /338.7|
|64|16|146.6 /144.0|217.9 /214.7|203.6 /200.4|
|64|32|146.1 /144.7|171.1 /169.5|159.3 /157.2|
|64|64|147.7 /148.4|148.1 /147.9|146.4 /146.7|
|256|8|557.2 /561.8|1398.5 /1401.1|1359.3 /1357.7|
|256|16|565.7 /559.1|838.7 /832.5|800.1 /794.5|
|256|32|558.0 /564.1|667.4 /673.1|633.8 /634.6|
|256|64|557.0 /562.7|594.1 /598.8|586.3 /591.9|

**Decision: reject this tiling schedule with the current GEMM geometry.** Every
configuration that actually splits the core batch loses in both passes.
B256/P8 is approximately2.4× slower. Even B256/P64 compact has paired
control/candidate ratios0.95006 /0.95031, approximately5% lower throughput.

Compaction alone helps relative to the corresponding tiled/unaliased schedule:
within-round paired median gains0.7–6.0%. It does not compensate for tiling.
B64/P64 performs no splitting and isolates aliasing: paired gains only0.85%
and1.35%. Do not equate ratios of latency medians with medians of paired ratios;
these differ under changing operating conditions.

For B256/P8 in pass1, useful-work throughput is10.51TF/s for half2 versus
4.35TF/s for compact (23,073,755,136 useful FLOP/parent). These are workload
rates, not Tensor Core hardware utilization.

Telemetry:276 successful queries, all monitors stopped. GPU0 samples74–82°C,
810–1590MHz and up to76.03W with a reported70W limit. This is evidence of
varying conditions, not proof of thermal throttling or a particular memory
bottleneck. One-second samples cannot resolve all short timed intervals.

The static grid-underfill limitation is real: P8 output/Down has only4 CTAs
for40SMs. The experiment does not partition the regression among grid underfill,
additional launches, padding and cache behavior; hardware counters remain absent.
No schedule is promoted; the default API remains unchanged.

## Next bounded option, not yet implemented

Test core-only64×64×32 CTA /32×32×32 warp GEMMs jointly with compact P8/P16,
keeping attention, all routes, epilogues and stem/tail unchanged. AtP8 this
changes QKV CTAs8→40, output/Down4→32 and Gate/Up12→96, without adding kernel
nodes. Attention would still have only8 CTAs, and smaller GEMM tiles increase
operand traffic, so speed is not guaranteed.

This geometry lost in old large-M tests atB4096; it is not globally untested.
However, the old microbenchmark used QKV N768 rather than320, plain Up rather
than SwiGLU/source-C, and Down without residual. No saved experiment tests the
joint small-parent/compact/full66 regime. Re-run the exact current operators,
not the old simplified microbenchmark.

## Expert review boundary

The native-inference expert was given exact dimensions, prior negative fusions,
register counts and the new171KiB/P layout. The reply cautioned against a
whole-parent persistent megakernel and suggested a same-cell eight-call
superstage. This is advice, not measured evidence: the proposed P8/CTA mapping
does not itself resolve limited CTA parallelism or prove weight residency.
It is not implemented or promoted in this experiment. Source/lifetime review
independently confirmed alias safety; real byte-exact tests verify the combined
aliases and tail processing.

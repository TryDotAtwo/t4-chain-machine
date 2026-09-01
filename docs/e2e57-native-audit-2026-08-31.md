# Full-chain native inference audit — 2026-08-31

## Scope and current evidence

This experiment retains **57 tokens**, widths **384→256→256→256→384**, the
**3×8 base**, and **all 66 sequential learned routes** (234 additional cell
calls). There are 258 core calls plus 4 outer and 2 middle transformer blocks.
No route pruning, learned-weight simplification, old `[B,4,64]` runtime, or
training is part of this experiment.

Existing v16 T4 graph measurements at B4096 are order-sensitive:

| Repetition | Scalar baseline, ms | Half2 norms, ms |
|---|---:|---:|
| 0 | 7404.381 | 7569.073 |
| 1 | 7928.690 | 7385.771 |

These were zero-weight runtime fixtures, not quality tests. They do not prove
a stable 6.85% gain. The current half2 route-boundary extension was not present
in that v16 library. No matched full-native classical-transformer baseline or
trained full66 quality comparison exists yet.

## Correctness issues repaired before further timing

1. **Half2 residual normalization changed a rounding boundary.** The scalar
   denominator uses the original FP32 residual, while its numerator uses the
   stored FP16 residual. Half2 used the FP32 numerator. It now keeps the FP16
   roundtrip in registers. A uniform-row regression fixture failed in all
   14,592 normalized entries before the patch; separate/aliased output both
   match exactly afterward.
2. **Two-group attention read beyond the exact 57-row QKV allocation.** The
   final WMMA Q tile loaded rows 48–63 globally. Only that tile is now staged
   into 2 KiB shared memory with rows 57–63 zeroed. Global tensors still have
   57 rows. Padded-query softmax no longer forms 0/0. Compute Sanitizer
   reproduced invalid global reads before the patch; memcheck and synccheck
   both report zero errors afterward on local SM86 with an SM75 build.

The attention test independently computes double-precision CPU causal GQA,
with exact-sized allocations at widths 256/384 and B1/B2. Maximum absolute
error is 0.000619, no invalid outputs. This is not target-T4 performance proof.

## Full nonzero numerical smoke

Local RTX 3070 Laptop, SM86; CUDA 12.5 SM75 build, PyTorch 2.8.0+cu128;
seed1729, B4, all 66 routes. Fixed pre-run gates: max absolute error≤0.025,
relative L2≤0.025, cosine≥0.999, all outputs finite and all rows nonzero.

| Native variant | Matched-epsilon max abs | Relative L2 | Raw-reference max abs | Argmin agreement |
|---|---:|---:|---:|---:|
| Baseline | 0.00292969 | 0.00208990 | 0.00830078 | 4/4 |
| Half2 + route boundaries | 0.00390625 | 0.00181125 | 0.00927734 | 4/4 |

Artifacts: `test_results/local_e2e57_audit/parity_baseline.json` and
`parity_half2.json`. These use random nonzero weights/colours, not trained
weights or a legal-scramble corpus.

**Unresolved contract difference:** native RMSNorm uses epsilon1e-5, while
128 PyTorch RMSNorm modules use eps=None. The runner reports the original
reference and a separately named native-epsilon oracle, changing only the
temporary reference's RMSNorm epsilon and restoring it. Manual route/skip
rescaling remains epsilon1e-6. Both references pass this smoke, which does
not prove the epsilon choices equivalent for other weights/inputs. Training
and export must explicitly agree on this before model-quality comparisons.

## Target experiment protocol

A core `[4096,57,256]` FP16 tensor is 119,537,664 bytes; full workspace is about
3.081 GiB. Reusing weights does not eliminate the activation traffic between
264 blocks. Small independent parent microbatches may improve cache reuse,
but overly small batches may underfill the GPU. This is an empirical tradeoff,
not a guarantee that all weights/activations stay in L1/L2.

The new runner sweeps B16,32,64,128,256,512,1024,4096; two passes in reverse
batch order; alternating baseline/half2 and half2/baseline pairs, six samples
per variant per pass. It uses deterministic nonzero weights, unchanged route
catalog, CUDA Graphs, and timing events outside host initialization/output
copies. Reports preserve raw samples, p50/p95, GPU/version metadata, source
and binary SHA256, allocated workspace, and nonzero/finite checks.

Useful GEMM + causal attention work is **23,073,755,136 FLOP/parent**. This
excludes padding, elementwise/SFU operations, normalization and memory traffic;
the resulting TFLOP/s is workload-normalized throughput, not measured Tensor
Core utilization. The script does not claim strict compute-bound execution.

The Kaggle notebook uses exactly one SHA256-pinned `e2e57_source.zip.bin`
(the `.bin` suffix prevents Kaggle automatic ZIP extraction), verifies every
source file hash, then runs unit CUDA tests, sanitizers, both nonzero parity
checks and only then the sweep. It refuses stale/missing sources and failed
checks. There is no alternate runtime fallback.

## Completed Kaggle T4 v17 results

Kaggle kernel `trydotatwo/t4-chain-e2e57-native/17` completed. Downloaded
artifacts are under `test_results/kaggle_t4_e2e57_native_v17_nonzero_sweep/`.
Source archive SHA256:
`169354e9afa9490ff0ac6e7badd1cf13f2e7923eeb6c58b1e018b3f562d8b497`.
All 89 native/Python source hashes still match the measured source manifest.
All **12 stages passed**; all **16 raw run logs / 192 timing samples** were
reparsed locally and their computed summaries match the downloaded results.

Actual Tesla T4, SM75, CUDA runtime12.8, driver580.159.04, PyTorch2.10.0+cu128;
reported L2 size **4,194,304 bytes**. Only GPU0 performs inference; GPU1 is idle.
Both attention sanitizers report zero errors on T4. Full-route parity passes:

| Variant | Matched-epsilon max abs | Relative L2 | Cosine | Argmin agreement |
|---|---:|---:|---:|---:|
| Scalar baseline | 0.00268555 | 0.00208118 | 0.999997856 | 4/4 |
| Half2 + route boundaries | 0.00328064 | 0.00222498 | 0.999997560 | 4/4 |

The raw-default references also pass the declared smoke thresholds. The
epsilon contract caveat and absence of trained/search-quality evidence remain.

### Matched-batch result

At **B4096**, pooled p50 latency changes from **12,392.34 ms** to
**11,669.29 ms**, or **330.53→351.01 parents/s**. Median within-pair speed
ratio is **1.06266×**. Both passes individually show approximately1.062×.
This is about **6.3% more throughput**, not 6.3% lower latency. Half2 wins
the within-pair comparison at every tested batch (about4–9% median gain).
Its B4096 useful-work rate is **8.10 TFLOP/s**, not hardware-counter utilization.

### Batch sizing remains a candidate, not a settled optimum

| Batch | Half2 p50, pass0 ms | Half2 p50, later pass1 ms | Pass1 parents/s |
|---:|---:|---:|---:|
| 16 | 48.59 | 54.13 | 295.57 |
| 32 | 77.27 | 88.01 | 363.58 |
| 64 | 138.82 | 159.57 | 401.08 |
| 128 | 278.49 | 333.69 | 383.59 |
| 256 | 534.97 | 676.61 | 378.36 |
| 512 | 1128.63 | 1365.55 | 374.94 |
| 1024 | 2684.12 | 2715.51 | 377.09 |
| 4096 | 11606.97 | 11680.51 | 350.67 |

Pass0 winner is B256; later pass1 winner is B64, with **14.38% observed
throughput advantage** over B4096. The winner changes, and medium-batch times
drift significantly, so pooled B64 statistics are not proof of a stable optimum.
GPU0 endpoint temperature rises49→76°C; endpoint clocks are870→1590MHz.
There is no per-sample telemetry. Warming is observed; **thermal throttling is
not established**. The older zero-weight ~7s and this nonzero ~12s are different
experiments; their gap cannot be causally assigned to input values alone.

### Decision and next experiment

- Keep the validated `launch_half2_norm` / `t4chain_launch_e2e57_half2_norm_abi`
  variant as the faster measured candidate. The default `launch` remains the
  explicit scalar control in this measured package; no hidden fallback exists.
- Do not hard-code B64 as the optimum yet. Next run should interleave
  B64/B128/B256/B4096 after sustained warmup and record per-sample clocks,
  temperature and power.
- Then profile Tensor Core activity and activation traffic on that steady
  workload. Strict compute-bound execution and a multi-fold advantage over a
  matched native classical transformer are **not demonstrated**.
- No chains were removed, no training started, and no beam-search quality or
  two-GPU scaling claim follows from this evaluator benchmark.

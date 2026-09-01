# T4 Chain Machine

Hardware-first learned-chain transformer evaluator for CayleyPy 4x4x4, tuned for
NVIDIA Tesla T4 (SM75). The model stores capacity both in shared physical cell
weights and in a learned sequential route program.

## Current architecture

- 57 tokens: 56 Cube4 piece tokens plus one summary token.
- Width pyramid: `384 -> 256 -> 256 -> 256 -> 384`.
- Three physical transformer cells.
- Fixed base program: `3 x 8 = 24` sequential cell calls.
- Complete learned route catalog: all 66 routes of lengths 2-4 over three cells,
  totaling 234 additional cell calls.
- Full evaluator: 258 sequential core calls, followed by the Cube4 value head.
- Per-route gates, embeddings and norms preserve chain identity while weights are
  shared between repeated calls.

The main production path is native CUDA/CUTLASS FP16 rather than a PyTorch
inference loop. It uses CUDA Graph replay, SM75-specific attention, fused
epilogues, and a fused route-start save plus RMSNorm kernel. Route order is
pair-cache-aware: `(0,1) -> (0,2) -> (1,2)`.

## Historical Kaggle Tesla T4 measurements (v10)

Full 66-route evaluator at batch 4096:

| Path | Time | Throughput |
| --- | ---: | ---: |
| Native evaluator | 7.12-7.27 s | 563-575 parents/s |
| Evaluator + synthetic sort/gather step | 7.29-7.35 s | 558-562 parents/s |

Nonzero-weight native-vs-PyTorch parity covers all 66 routes / 234 route calls:
maximum absolute error `0.0087890625`, mean absolute error `0.00224018`, all
outputs finite.

The throughput benchmark uses zero weights to isolate runtime cost. It is not a
quality result. Parity is tested separately with nonzero weights. The older
`[B,4,64]` runtime remains experimental and is not used for these claims.

The synthetic step uses identity moves and is not a complete solving benchmark.
Later v16 half2 timings were order-sensitive and do not establish a stable win.
See the [2026-08-31 native audit](docs/e2e57-native-audit-2026-08-31.md) for
the correctness fixes, strengthened dual-reference parity, and new nonzero
paired microbatch sweep.

## Current nonzero T4 benchmark (v17)

The full66 evaluator passes native/PyTorch numerical smoke and both attention
sanitizers on an actual T4. At B4096, scalar/half2 pooled median latency is
**12.392/11.669 seconds**; the paired throughput gain is about **6.3%**.
Half2 is available through `t4chain_launch_e2e57_half2_norm_abi`; the measured
package retains the scalar default as an explicit control, not a fallback.

In the later reverse pass, B64 achieves **401 parents/s**, versus **351** at
B4096. Batch ranking changes between passes as timings drift; a fixed optimal
batch and strict compute-bound behavior are not established. These nonzero
measurements are not directly comparable to the historical zero-weight table.

## Layout

- `native/include/t4chain_e2e57.h`: public native evaluator API.
- `native/src/e2e57_sm75.cu`: complete 57-token evaluator and route execution.
- `native/tests/benchmark_e2e57_sm75.cu`: evaluator and beam-step benchmark.
- `native/tests/parity_e2e57.py`: nonzero native/PyTorch parity check.
- `src/t4chain/`: model, route compiler, training and release logic.
- `scripts/train_2xt4.py`: two-T4 FP16/DDP training entrypoint.
- `kaggle_e2e57/`: reproducible Kaggle T4 build and benchmark notebook.

## Install and verify

```powershell
py -m pip install -e .
py -m pytest -q
py -m t4chain.preflight
```

CPU synthetic smoke training:

```powershell
py scripts/train_2xt4.py --device cpu --synthetic --steps 2 --batch-size 4 --route-count 2 --output exports/smoke
```

Kaggle two-T4 training:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train_2xt4.py \
  --data /kaggle/input/cube4-teacher/train.pt \
  --steps 1000 --batch-size 512 --output /kaggle/working/t4chain-export
```

The dataset is a `.pt` dictionary with integer `states [N,96]` in `[0,5]` and
floating-point teacher `targets [N,24]`.

## Status

The complete native route program is implemented and numerical smoke parity
passes. Native RMSNorm epsilon and the training reference's default epsilon
still need one explicit shared contract before trained-quality comparisons.
There is no matched full-native classical-transformer speed/quality comparison
yet. The remaining
performance work is profiling and reducing repeated full-activation traffic
between dependent cell calls; strict sequential dependencies prevent treating
the 258 calls as one grouped GEMM without changing model semantics.

The [core-locality experiment](docs/e2e57-core-locality-2026-08-31.md) adds
explicit `launch_core_tiled` / `launch_core_compact` candidates: full-batch
stem/tail with an unchanged full66 core traversed by parent tiles. Lifetime
aliasing reduces the touched core address union from349.125 to171KiB/parent;
this is not measured HBM traffic or reduced total allocated VRAM. Full nonzero
local and T4 parity is byte-exact against native half2; T4 sanitizers pass.
The v18 schedule experiment **loses**: B256/P8 is approximately2.4× slower,
and B256/P64 remains approximately5% lower throughput. Compact aliasing helps
relative to unaliased tiling but does not compensate for grid underfill and
other tiling costs. These experimental APIs are not promoted; the default
evaluator remains unchanged. See the report for both passes and the next
joint GEMM-geometry experiment.

The [v19 core-geometry experiment](docs/e2e57-core-geometry-2026-08-31.md)
keeps the exact full66 graph and adds explicit `launch_core_compact64`.
Core-only64x64 GEMMs improve P8 compact throughput by1.29–1.33x, but still
lose against ordinary half2 in all16 matched cases. At B256 the fastest
tested compact64 tile gives741–744ms versus607–613ms for its half2 control
(7.94–7.97 versus9.63–9.73 useful TFLOP/s, not hardware utilization).
T4 byte-exact comparisons and both sanitizers pass. The candidate is not
promoted; further work needs a kernel/dependency/traffic breakdown rather
than assuming that smaller GEMM tiles or a cache-capacity estimate prove speed.

The [v20 packed GateUp experiment](docs/e2e57-packed-gateup-2026-08-31.md)
preserves the full57-token/258-call model and combines core Gate+Up into one
CUTLASS GEMM with a compact SwiGLU store. Actual T4 matched fullgraph throughput
improves **13.2–13.4% at B64** and **6.8% at B256**; candidate throughput is
11.83–12.27 useful TFLOP/s. The isolated B64 GateUp stage reaches28.52TFLOP/s
versus17.54 for its control; this is not whole-model throughput. All numerical,
byte-equality and six sanitizer gates pass. Use explicit `launch_packed_gateup`
with offline interleaved core weights; planar-weight default APIs are unchanged.
There is still no matched classical-transformer or trained beam-search quality
comparison. The report preserves raw results, operating-condition limitations,
and the next Output+residual-RMSNorm fusion hypothesis.

The [v21 Output+residual RMSNorm experiment](docs/e2e57-output-norm-2026-08-31.md)
fuses another core kernel boundary without changing the model or chain order.
Against the matched packed-GateUp control, fullgraph throughput improves
**1.1–2.0% at B64** and **2.6–2.7% at B256**, reaching12.13–12.44 useful
TFLOP/s. All132 standalone cases, full66 byte equality, both PyTorch numerical
smoke oracles and eight sanitizer checks pass on T4. Captured kernel count
falls1997→1739. Use explicit `launch_output_norm` with the same offline-packed
core weights; legacy/default APIs remain unchanged. This is not proof of full
Tensor Core utilization or a trained/classical-transformer speed comparison.

The [v22 Down+next-input RMSNorm experiment](docs/e2e57-down-next-norm-2026-09-01.md)
fuses 191 legal cross-call boundaries while preserving all 57 tokens, 258 core
calls and exact FP16 rounding. Against v21 on T4, all four paired B64/B256
medians improve by **0.73–1.33%**, reaching up to **13.08 useful TFLOP/s**;
captured kernel count falls `1739→1548`. Full native B5/B17/B31 comparison is
byte exact, 128 standalone cases pass, and all ten sanitizer logs report zero
errors. Use explicit `launch_down_next_norm`; v21 remains the matched control.
This synthetic result is not trained solve quality or hardware-counter proof.

The [v23 Down+route-mix experiment](docs/e2e57-down-route-mix-2026-09-01.md)
fuses all 66 route endpoints without changing the 57-token/258-call program.
Against v22 on T4, all four paired B64/B256 medians improve by
**0.40–0.96%**; 19/24 individual pairs favor v23. Captured kernel count falls
`1548→1482`, the isolated boundary improves by **16.1–18.1%**, and the target
kernel has 146 registers with no local spill. Full B5/B17/B31 comparison is
byte exact and all twelve sanitizer logs are clean. Use explicit
`launch_down_route_mix`; v22 remains its matched control. This remains
synthetic nonzero timing, not trained solve quality or measured cache traffic.

The [v24/V26/V27 route-start and K16 report](docs/e2e57-down-route-mix-next-start-2026-09-01.md)
records both the win and the rejected geometry. V24 removes another 65 graph
nodes and repeats a **0.35-0.71% B256 gain**; B64 is a tie. K16 reduces the
target Down kernel to 24 KiB shared and 128 registers, and isolated T4 Down is
`1.054x/1.084x` faster at B256/B4096, but applying it to only 65 calls loses
end-to-end. V26 is therefore not promoted. V27 applies K16 to 256/258 core
Down calls and also loses in 40/48 pairs, so V24 remains the verified path.

The [V29 core-QKV geometry experiment](docs/e2e57-qkv-n128-2026-09-01.md)
keeps V24 semantics and changes only all 258 core QKV GEMMs from CTA
`128x256x32` to `128x128x32`. It reduces N-tail Tensor Core padding and shared
memory, compiles with zero spill, and is locally byte-exact to V24 at
B5/B17/B31 with unchanged `1419/1417` graph topology. The hash-pinned package
is ready, but T4 sanitizers and matched B64/B128/B192/B256 timings remain
pending because Kaggle API access currently returns HTTP 403. No speedup is
claimed yet.

## License

MIT.

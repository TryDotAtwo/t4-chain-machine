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

## Measured on Kaggle Tesla T4

Full 66-route evaluator at batch 4096:

| Path | Time | Throughput |
| --- | ---: | ---: |
| Native evaluator | 7.12-7.27 s | 563-575 parents/s |
| Native beam step | 7.29-7.35 s | 558-562 parents/s |

Nonzero-weight native-vs-PyTorch parity covers all 66 routes / 234 route calls:
maximum absolute error `0.0087890625`, mean absolute error `0.00224018`, all
outputs finite.

The throughput benchmark uses zero weights to isolate runtime cost. It is not a
quality result. Parity is tested separately with nonzero weights. The older
`[B,4,64]` runtime remains experimental and is not used for these claims.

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

The complete native route semantics and parity are implemented. The remaining
performance work is profiling and reducing repeated full-activation traffic
between dependent cell calls; strict sequential dependencies prevent treating
the 258 calls as one grouped GEMM without changing model semantics.

## License

MIT.

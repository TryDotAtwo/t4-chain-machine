# T4 Chain Machine: Hardware-First Design

## Goal

Replace the 3.38M-parameter 4x4x4 transformer evaluator with a sub-1M-parameter
chain machine whose learned information lives both in weights and in compact,
depth-indexed instruction tapes. The reference implementation must be trainable
with replicated DDP on two Tesla T4 GPUs and export an unambiguous contract for
a later persistent SM75 CUDA kernel.

## Fixed hardware target

- NVIDIA Tesla T4: 40 SMs, compute capability 7.5, 16 GiB GDDR6.
- 4 MiB shared L2 cache and 96 KiB unified L1/shared capacity per SM.
- FP16 tensor-core execution is the primary fast path; BF16 is not a T4 tensor-core
  training target.
- Static shapes and one depth tape per synchronized batch avoid warp divergence.

## Reference architecture

- Input: 96 facelet colours, each in `[0, 5]`.
- Stem: learned position-colour table `[96, 6, 64]`, plus optional pattern
  corrections, reduced into four latent registers of width 64.
- Primitive library: 8 grouped-query attention cells and 16 FFN cells.
- Attention cell: 2 query heads, 1 shared KV head, head dimension 32.
- FFN cell: `64 -> 96 -> 64`, ReLU.
- Program bank: 8 depth buckets, 64 one-byte instructions per bucket.
- Opcode: bits 0..2 attention id, bits 3..6 FFN id, bit 7 selects residual
  scale 0.5 or 1.0.
- Head: pooled latent register representation to 24 child costs; lower is better.

The base design has about 351k parameters and a roughly 686 KiB FP16 weight
footprint. The complete library is intended to remain resident in L2. A selected
attention+FFN pair is about 48 KiB FP16, permitting the CUDA hot path to stage
one half-cell at a time in shared/L1 rather than repeatedly streaming weights
from device memory.

## Learned chain memory

Programs are trainable discrete state, not merely execution metadata. Training
alternates gradient updates of the shared weights with tape mutations evaluated
under fixed weights. A candidate tape is accepted only when its validation loss
improves. The implementation must expose deterministic ablations: shuffled,
reversed, cyclic-shifted, random-attention, and random-FFN tapes. A tape-memory
claim requires the learned tape to outperform these controls with weights frozen.

## Training

- Cost regression/distillation over 24 children is the primary objective.
- Optional pairwise ranking loss preserves move ordering.
- DDP replicates the small model on each T4; each synchronized step uses the same
  depth bucket on both ranks.
- FP16 autocast plus GradScaler is used on CUDA. CPU tests use FP32.
- The notebook performs preflight, smoke training, tape ablation, export, and
  reports measured throughput separately from analytical projections.

## Export contract

Export consists of a versioned JSON manifest, a deterministic state dictionary,
and exactly 512 tape bytes. The manifest records tensor names, shapes, dtypes,
offsets, parameter/cache estimates, opcode layout, and SHA-256 hashes. The future
SM75 runtime may change storage layout but must consume an equivalent manifest and
match reference outputs within declared FP16 tolerances.

## Performance gates

The analytical core estimate is 12,845,056 FLOP per parent at 64 instructions,
about 29x below the published baseline arithmetic estimate. These are design
figures, not benchmark results. Runtime gates on two T4s are: minimum 10M,
good 30M, and stretch 50M candidates/s aggregate, where one parent produces
24 candidate child scores.

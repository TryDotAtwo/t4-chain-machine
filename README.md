# T4 Chain Machine for CayleyPy 4x4x4

This repository is a hardware-first reference implementation of a learned-chain
transformer evaluator for the 2x Tesla T4 Kaggle setup. It keeps the puzzle value
function in two places: six shared physical cells and a gated sequential program.

The T4 model has **1,017,614 trainable parameters** and an approximately
**1,872,796-byte packed image**. It contains the literal `C0x4...C5x4` base core
and all 330 ordered pair-routes of lengths 2-4. The output is 24 child costs;
lower is better, matching the CayleyPy evaluator.

## What is implemented

- Reversible 8-corner/24-wing/24-center Cube4 tokenizer.
- Multi-width 96/80/64 student with four width-64 core registers.
- All 330 sequential routes with gates, embeddings, norms and pruning activity.
- FP16/DDP `torchrun` training entrypoint for two T4s.
- Frozen published Cube4 teacher and six-zone distillation anchors.
- Cache-aware pruning and deterministic FP16/MXFP4 release.
- Kaggle notebook orchestration and analytical hardware preflight.

The SM75 WMMA kernel decodes E2M1/E8M0 blocks directly into shared tiles, uses no
global dequant buffer, and supports CUDA Graph replay. Full end-to-end fused
inference remains the performance gate; Python training speed is not an inference claim.

## Install and verify

```powershell
py -m pip install -e .
py -m pytest -q
py -m t4chain.preflight
```

CPU smoke training (synthetic data validates plumbing only):

```powershell
py scripts/train_2xt4.py --device cpu --synthetic --steps 2 --batch-size 4 --route-count 2 --output exports/smoke
```

Kaggle two-T4 launch:

```bash
torchrun --standalone --nproc_per_node=2 scripts/train_2xt4.py \
  --data /kaggle/input/cube4-teacher/train.pt \
  --steps 1000 --batch-size 512 --output /kaggle/working/t4chain-export
```

The `.pt` dataset is a dictionary containing integer `states [N,96]` in `[0,5]`
and floating-point teacher `targets [N,24]`. Both ranks use the same deterministic
depth-bucket schedule at every synchronized step.

## Hardware interpretation

`preflight` reports capacity, never a benchmark. The packed model is about
1.873 MB and one packed core cell is about 33.6 KiB, so the model fits T4 L2 and
the hot cell fits the preferred 64 KiB shared partition. Nsight and replay-valid
2xT4 measurements are still required for hit-rate and throughput claims.

The SM75 analytical selector chooses 16 parents per persistent CTA, 512 threads,
one CTA per each of 40 SMs, and 24 learned route-cell calls after the fixed 24
base calls. Its shared layout is 60,992 bytes; 24-parent and 32-parent CTAs do
not fit 64 KiB. At an explicitly assumed 20% of FP16 tensor peak this shape
models 30.5M Cube4 child scores/s across 2xT4; this is a target for native
profiling, not a measured result.

The hardware assumptions come from the [NVIDIA T4 product page](https://www.nvidia.com/en-us/data-center/tesla-t4/),
the [Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/), and
NVIDIA's [T4 cache microbenchmarks](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9839-discovering-the-turing-t4-gpu-architecture-with-microbenchmarks.pdf).

## Structural-memory acceptance rule

After a weight-training phase, freeze every parameter. Score the learned route schedule and
the shuffled, reversed, cyclic, random-cell and random-length controls on the
same held-out states. The chain is evidence of additional learned capacity only
if it wins consistently, not merely on one noisy batch. Prune routes under frozen
weights, then resume recovery distillation as a separate phase.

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
- Quality-aware singleton/leave-one-out pruning with recovery distillation.
- Stable C ABI persistent SM75 chain core and a whole-model CUDA Graph wrapper.
- CayleyPy-compatible 24-child evaluator plus replay validation.
- Kaggle notebook orchestration and analytical hardware preflight.

The SM75 WMMA kernel decodes E2M1/E8M0 blocks directly into shared tiles, uses no
global dequant buffer, and supports CUDA Graph replay. The complete hybrid
tokenizer-to-head graph is measured on Kaggle 2×T4; Python training speed is not
used as an inference claim.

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
1.873 MB. One native cell is 34,368 bytes, a pair is 68,736 bytes, and all six
native cell libraries total 206,208 bytes (4.9% of the T4's 4 MiB L2). Six cells
were retained because they provide the complete 330-route pair catalog inside
the 1M-class budget while the full native library is already far below L2
capacity; reducing the cell count would sacrifice structural capacity without
changing the 48-call release compute.

The SM75 analytical selector chooses 16 parents per persistent CTA, 512 threads,
one CTA per each of 40 SMs, and 24 learned route-cell calls after the fixed 24
base calls. Its shared layout is 60,992 bytes; 24-parent and 32-parent CTAs do
not fit 64 KiB. At an explicitly assumed 20% of FP16 tensor peak this shape
models 30.5M Cube4 child scores/s across 2xT4; this is a target for native
profiling, not a measured result.

The saturated v28 hardware sweep peaked at 4,096 parents/GPU: `200,570 parents/s`,
or `4,813,688` child scores/s across two T4s. The trained v32 release peaked at
2,048 parents/GPU with `4,549,439` child scores/s. Graph/eager parity was exact
at every measured batch. Kaggle
ships Nsight Compute 2025.1.1 but denies performance counters with
`ERR_NVGPUCTRPERM`, so no L2-hit/HBM-byte percentage is claimed.

The hardware assumptions come from the [NVIDIA T4 product page](https://www.nvidia.com/en-us/data-center/tesla-t4/),
the [Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/), and
NVIDIA's [T4 cache microbenchmarks](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9839-discovering-the-turing-t4-gpu-architecture-with-microbenchmarks.pdf).

## Structural-memory acceptance rule

After a weight-training phase, freeze every parameter. Score the learned route schedule and
the shuffled, reversed, cyclic, random-cell and random-length controls on the
same held-out states. The chain is evidence of additional learned capacity only
if it wins consistently, not merely on one noisy batch. Prune routes under frozen
weights, then resume recovery distillation as a separate phase.

Kaggle v32 passed this rule on eight deterministic legal-p002 held-out batches:
learned mean MSE `210.957899` versus no-chain `211.021206`, with 8/8 wins. The
learned order also beat shuffled, reversed, cyclic, random-cell and random-length
controls. This is the measured evidence that the released sequential program
stores useful learned structure beyond the shared physical weights.

# T4 Chain Machine for CayleyPy 4x4x4

This repository is a hardware-first reference implementation of a learned-chain
transformer evaluator for the 2x Tesla T4 Kaggle setup. It keeps the puzzle value
function in two places: a shared library of trainable primitives and 512 bytes of
depth-indexed instruction tapes.

The default model has **351,360 trainable parameters**, a **702,720-byte FP16
weight image**, and eight 64-byte programs. Each program instruction selects one
of eight GQA primitives, one of sixteen FFNs, and a residual scale. The output is
24 child costs; lower is better, matching the referenced CayleyPy evaluator.

## What is implemented

- Exact opcode, cache, parameter, and analytical FLOP contracts.
- PyTorch reference model with four width-64 latent registers.
- Static depth-bucket execution with no per-state routing.
- FP16/DDP `torchrun` training entrypoint for two T4s.
- Fixed-weight tape mutation, selection, and structural-memory ablations.
- Deterministic FP16 weights + raw tape export with SHA-256 verification.
- Kaggle notebook orchestration and analytical hardware preflight.

The persistent fused SM75 CUDA kernel is intentionally the next layer, not
pretended here: this reference and export format are its numerical oracle. A
native kernel must reproduce exported outputs before its speed is accepted.

## Install and verify

```powershell
py -m pip install -e .
py -m pytest -q
py -m t4chain.preflight
```

CPU smoke training (synthetic data validates plumbing only):

```powershell
py scripts/train_2xt4.py --device cpu --synthetic --steps 2 --batch-size 4 --program-length 2 --output exports/smoke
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

`preflight` reports design arithmetic and cache fit, never a benchmark. At P=64
the corrected analytical total is 12,845,056 FLOP per parent. With 16 parents per
CTA and a 48 KiB selected primitive pair, the modeled reuse intensity is about
65.33 FLOP/selected-weight-byte, above the approximate T4 L2 roofline balance of
51.18 FLOP/byte. This says the tiling is plausible; only Nsight and replay-valid
2xT4 measurements can say it is fast.

The hardware assumptions come from the [NVIDIA T4 product page](https://www.nvidia.com/en-us/data-center/tesla-t4/),
the [Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/), and
NVIDIA's [T4 cache microbenchmarks](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9839-discovering-the-turing-t4-gpu-architecture-with-microbenchmarks.pdf).

## Structural-memory acceptance rule

After a weight-training phase, freeze every parameter. Score the learned tape and
the shuffled, reversed, cyclic, random-attention, and random-FFN controls on the
same held-out states. The chain is evidence of additional learned capacity only
if it wins consistently, not merely on one noisy batch. Mutate/accept tapes under
frozen weights, then resume recovery training of weights as a separate phase.


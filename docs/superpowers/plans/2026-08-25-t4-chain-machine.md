# T4 Chain Machine Implementation Plan

> **For Codex:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement
> this plan task-by-task. Work on `codex/t4-chain-machine`, without subagents.

**Goal:** Build and verify a Kaggle-ready PyTorch reference of the T4-optimized
learned-chain evaluator and its stable export contract.

**Architecture:** A four-register width-64 recurrent machine executes static
depth-bucket tapes over a shared library of eight GQA attention and sixteen FFN
primitives. The learned program bank supplies discrete structural memory while
the small FP16 weight library is sized for T4 cache residency.

**Tech Stack:** Python 3.11, PyTorch 2.8, pytest, JSON, Jupyter notebook JSON.

---

### Task 1: Hardware and opcode contracts

**Files:** `tests/test_contracts.py`, `src/t4chain/config.py`,
`src/t4chain/program.py`, `src/t4chain/__init__.py`.

1. Write failing tests for opcode round trips, invalid configurations, exact tape
   byte size, parameter estimate, FLOP estimate, and cache-fit report.
2. Run `py -m pytest tests/test_contracts.py -q` and observe failure.
3. Implement the minimum configuration and program-bank contracts.
4. Re-run the test file to green.

### Task 2: Reference model

**Files:** `tests/test_model.py`, `src/t4chain/model.py`.

1. Write failing tests for `[B,96] -> [B,24]`, deterministic tape routing,
   gradient flow only through selected primitives, parameter ceiling, and input
   validation.
2. Run the focused tests and observe failure.
3. Implement the stem, GQA primitive, FFN primitive, chain execution, and head.
4. Re-run focused tests and a short optimizer smoke step.

### Task 3: Structural-memory evaluation and training

**Files:** `tests/test_training.py`, `src/t4chain/training.py`.

1. Write failing tests for regression/ranking loss, synchronized depth schedule,
   deterministic ablations, mutation, and fixed-weight tape selection.
2. Implement the training and tape-search utilities.
3. Verify focused tests and a CPU smoke epoch.

### Task 4: Deterministic export

**Files:** `tests/test_export.py`, `src/t4chain/export.py`.

1. Write failing tests for a 512-byte tape payload, stable hashes, offsets, tensor
   reconstruction, and manifest architecture guards.
2. Implement exporter and loader.
3. Verify exact reference/export output parity.

### Task 5: Kaggle 2xT4 entrypoint and notebook

**Files:** `src/t4chain/preflight.py`, `scripts/train_2xt4.py`,
`kaggle/t4_chain_machine_2xt4.ipynb`, `README.md`, `tests/test_preflight.py`.

1. Test the preflight report and CLI argument/config behavior.
2. Implement a `torchrun --nproc_per_node=2` entrypoint with static depth schedule,
   FP16 DDP, synthetic smoke mode, checkpoint/export, and measured throughput.
3. Add a notebook that installs/imports the source, runs preflight, smoke training,
   ablation, export, and prints hardware facts versus measured values.
4. Validate notebook JSON and CLI help/smoke mode.

### Task 6: Final verification

1. Run `py -m pytest -q` from a clean process.
2. Run CPU train/export/load parity smoke.
3. Run CUDA single-GPU FP16 forward benchmark if a local CUDA device is available;
   label it local hardware evidence, not a T4 benchmark.
4. Inspect `git diff --check`, status, parameter/cache report, and exported hashes.
5. Use `superpowers:finishing-a-development-branch` for final handoff.

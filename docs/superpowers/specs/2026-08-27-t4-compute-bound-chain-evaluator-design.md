# T4 Compute-Bound Chain Evaluator

## Goal

Build a native FP16 evaluator for Tesla T4 whose chain architecture is compute-bound at every relevant memory level. Against the published PieceTransformer evaluator, it must deliver at least 4x more states/s at an equal useful-FLOP budget. Reducing the model FLOP count is a separate multiplier. Beam-search itself is unchanged.

## Execution architecture

The evaluator uses a cell-major wavefront. A large tile of independent states executes the same physical cell before the schedule advances to another cell. Logical per-state chains are compiled into cell segments plus compact permutation, gate and route metadata; route-by-route execution is forbidden in the hot path.

Within a segment, one cell's weights are staged in shared memory and reused by many states. Active hidden values remain in registers/shared memory. Between segments, hidden values use preallocated FP16 ping-pong buffers sized for L2 residency. The steady-state path performs no allocation, CPU readback, Python dispatch or dynamic kernel construction.

The first implementation targets SM75 FP16 Tensor Cores. INT4/FP8 are out of scope because they do not provide the desired native execution path on T4.

## Mathematical cell

A physical cell contains fused pre-normalization, GQA attention, residual update and SwiGLU FFN. Width, FFN width, head dimensions, physical-cell count, states per CTA and segment reuse length are sweep variables rather than fixed architectural constants.

Every candidate must use tensor-core-compatible dimensions and preserve the exact compiled chain semantics. Route embeddings, normalization parameters and gates are small per-call data; dense matrices belong only to the reusable physical-cell library.

## Memory hierarchy contract

- HBM holds the model library, input/output batches and ping-pong allocation, but must not supply cell weights per state.
- L2 holds the compact physical-cell library and inter-segment hidden buffers.
- Shared/L1 stages the current cell weights and the active state tile.
- Registers hold MMA fragments and the hottest hidden accumulators.
- Q, K, V and FFN intermediates are fused or tiled; no full intermediate is written to global memory.

Arithmetic intensity is calculated independently against HBM bytes, L2 bytes and shared-memory bytes. A candidate is rejected analytically if any level's roofline predicts a memory-bound evaluator.

## Schedule compiler

The compiler converts learned chains into cell-major segments. It emits cell identifiers, state permutation/scatter metadata, route gates and segment boundaries. It minimizes cell switches subject to exact semantics and a bounded L2 hidden-buffer footprint. Pruning later optimizes quality per measured segment time, not merely quality per logical call.

## Sweep and acceptance

The sweep covers tensor-core-compatible widths, FFN widths, cell counts, CTA tiles and reuse lengths. It records useful FLOPs/state, bytes per memory level, predicted arithmetic intensity, shared memory, registers, occupancy and measured states/s.

Surviving configurations are benchmarked on the same T4, batch shape, precision, warmup and CUDA settings as the PieceTransformer baseline. A compute-matched comparison repeats chain segments to equalize useful FLOPs without adding artificial memory traffic.

A configuration is accepted only when all are true:

1. At least 4x states/s at equal useful FLOPs.
2. Nsight Compute identifies arithmetic/tensor-pipe work as the limiting resource rather than DRAM, L2 or shared-memory throughput.
3. Tensor Core utilization is near the best stable candidate from the sweep.
4. Occupancy is not limited below the chosen stable point by registers or shared memory.
5. Output matches a deterministic reference implementation within an FP16 tolerance.

If no candidate passes, the architecture is not trained; dimensions, fusion or scheduling are redesigned first.

## Components

- Analytical multi-level roofline and configuration enumerator.
- Exact chain-to-wavefront schedule compiler.
- Deterministic CPU/PyTorch correctness oracle used outside the hot path.
- Native SM75 fused cell-segment microkernel and benchmark runner.
- Nsight Compute capture and machine-readable acceptance report.

## Failure handling and tests

All capacities and alignments are explicit and checked before launch. Unsupported schedules, buffer overflow, excessive shared memory and invalid dimensions fail loudly. Tests cover schedule semantic equivalence, byte/FLOP accounting, capacity guards, deterministic kernel agreement and rejection of memory-bound candidates.

## Explicit non-goals

This phase does not retrain the model, change CayleyPy beam-search, optimize multi-GPU merge, or claim end-to-end solve speed. Its deliverable is a frozen, measured evaluator architecture suitable for subsequent training.

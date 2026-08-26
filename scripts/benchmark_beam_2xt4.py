from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch
import torch.distributed as dist

from t4chain.cayleypy_adapter import NativeCube4Evaluator, beam_search_solve, replay_actions
from t4chain.cube4_moves import Cube4Moves
from t4chain.native_runtime import NativeChainCore, capture_native_full_model, full_model_with_native_core
from t4chain.release import load_t4_release
from t4chain.teacher import Cube4TransformerTeacher


@torch.inference_mode()
def advance_beam(
    frontier: torch.Tensor,
    costs: torch.Tensor,
    moves: Cube4Moves,
    *,
    beam_width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand one frontier and retain the globally lowest-cost children."""
    if costs.shape != (frontier.shape[0], 24):
        raise ValueError("costs must have shape [parents, 24]")
    if beam_width <= 0:
        raise ValueError("beam_width must be positive")
    children = moves.children(frontier).reshape(-1, 96)
    keep = min(beam_width, children.shape[0])
    selected = torch.topk(costs.reshape(-1), keep, largest=False, sorted=False).indices
    return (
        children.index_select(0, selected),
        torch.div(selected, 24, rounding_mode="floor"),
        torch.remainder(selected, 24),
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched teacher/chain 2xT4 beam-search benchmark")
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--moves-json", type=Path, required=True)
    parser.add_argument("--beam-widths", default="1024,2048,4096")
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--solve-depths", default="1,2,3,4")
    parser.add_argument("--solve-beam", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("beam_search_2xt4.json"))
    return parser.parse_args()


def _legal_frontier(moves: Cube4Moves, count: int, depth: int, device: torch.device) -> torch.Tensor:
    states = torch.arange(6, device=device).repeat_interleave(16).expand(count, -1).clone()
    generator = torch.Generator(device=device).manual_seed(12017 + count + depth)
    for _ in range(depth):
        actions = torch.randint(24, (count,), generator=generator, device=device)
        children = moves.children(states)
        states = children[torch.arange(count, device=device), actions]
    return states.contiguous()


def _capture_teacher(
    teacher: Cube4TransformerTeacher, example: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Give the baseline the same fixed-shape CUDA Graph advantage as the chain model."""
    static_input = example.clone()
    stream = torch.cuda.Stream(device=example.device)
    stream.wait_stream(torch.cuda.current_stream(example.device))
    with torch.cuda.stream(stream), torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3):
            teacher(static_input, validate_states=False)
    torch.cuda.current_stream(example.device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        static_output = teacher(static_input, validate_states=False)

    def run(states: torch.Tensor) -> torch.Tensor:
        static_input.copy_(states)
        graph.replay()
        return static_output.float()

    return run


def _measure(
    name: str,
    evaluator: Callable[[torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    moves: Cube4Moves,
    depth: int,
    warmup: int,
    world_size: int,
    device: torch.device,
) -> dict[str, float | int | str]:
    frontier = initial
    for _ in range(warmup):
        frontier, _, _ = advance_beam(frontier, evaluator(frontier), moves, beam_width=initial.shape[0])
    torch.cuda.synchronize(device)
    evaluator_start, evaluator_stop = torch.cuda.Event(True), torch.cuda.Event(True)
    evaluator_start.record()
    for _ in range(depth):
        scores = evaluator(frontier)
    evaluator_stop.record(); evaluator_stop.synchronize()
    evaluator_ms = torch.tensor(evaluator_start.elapsed_time(evaluator_stop), dtype=torch.float64, device=device)

    frontier = initial
    search_start, search_stop = torch.cuda.Event(True), torch.cuda.Event(True)
    search_start.record()
    for _ in range(depth):
        frontier, _, _ = advance_beam(frontier, evaluator(frontier), moves, beam_width=initial.shape[0])
    search_stop.record(); search_stop.synchronize()
    search_ms = torch.tensor(search_start.elapsed_time(search_stop), dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(evaluator_ms, op=dist.ReduceOp.MAX)
        dist.all_reduce(search_ms, op=dist.ReduceOp.MAX)
    expanded = initial.shape[0] * depth * world_size
    return {
        "model": name,
        "beam_per_gpu": initial.shape[0],
        "depth": depth,
        "expanded_parents": expanded,
        "evaluator_ms_max_rank": evaluator_ms.item(),
        "search_ms_max_rank": search_ms.item(),
        "evaluator_parents_per_second": expanded * 1000.0 / evaluator_ms.item(),
        "end_to_end_parents_per_second": expanded * 1000.0 / search_ms.item(),
        "checksum": float(frontier[:, :8].float().sum()),
    }


def main() -> None:
    args = _arguments()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    moves = Cube4Moves.from_json(args.moves_json).to(device)
    teacher = Cube4TransformerTeacher.from_checkpoint(args.teacher_checkpoint).freeze().to(device)
    teacher = teacher.to(dtype=torch.float16)
    # Cube4PieceTokenizer is intentionally stateless/non-Module, so pin its
    # constant tables on the capture device once instead of copying in-graph.
    teacher.tokenizer.positions = teacher.tokenizer.positions.to(device)
    teacher.tokenizer.mask = teacher.tokenizer.mask.to(device)
    teacher.tokenizer.types = teacher.tokenizer.types.to(device)
    model, _ = load_t4_release(args.release)
    model = model.to(device=device, dtype=torch.float16).eval()
    core = NativeChainCore.load(args.release, args.library, device=str(device))
    rows: list[dict[str, float | int | str]] = []
    for beam in (int(value) for value in args.beam_widths.split(",")):
        initial = _legal_frontier(moves, beam, 24, device)
        chain_graph = capture_native_full_model(model, initial, core)
        teacher_graph = _capture_teacher(teacher, initial)

        def chain_eval(states: torch.Tensor) -> torch.Tensor:
            return chain_graph(states).float()

        def teacher_eval(states: torch.Tensor) -> torch.Tensor:
            return teacher_graph(states)

        teacher_row = _measure("teacher", teacher_eval, initial, moves, args.depth, args.warmup, world_size, device)
        chain_row = _measure("chain", chain_eval, initial, moves, args.depth, args.warmup, world_size, device)
        rows.extend((teacher_row, chain_row))
        if rank == 0:
            speedup = teacher_row["search_ms_max_rank"] / chain_row["search_ms_max_rank"]
            print(json.dumps({"beam_per_gpu": beam, "end_to_end_speedup": speedup}), flush=True)

    solves = []
    if rank == 0:
        solved = torch.arange(6, device=device).repeat_interleave(16).unsqueeze(0)
        # Solve correctness uses the same trained native chain without a fixed-batch graph.
        evaluator = NativeCube4Evaluator(
            lambda states: full_model_with_native_core(model, states, core).float()
        )
        for scramble_depth in (int(value) for value in args.solve_depths.split(",")):
            scrambled = solved
            scramble_actions = tuple((index * 5 + 1) % 24 for index in range(scramble_depth))
            for action in scramble_actions:
                scrambled = moves.apply(scrambled, action)
            started = perf_counter()
            result = beam_search_solve(scrambled, solved, moves, evaluator, beam_width=args.solve_beam, max_depth=scramble_depth + 2)
            wall_s = perf_counter() - started
            valid = result.solved and torch.equal(replay_actions(scrambled, moves, result.actions), solved)
            solves.append({"scramble_depth": scramble_depth, "solved": result.solved, "replay_valid": valid,
                           "solution_depth": len(result.actions), "expanded_parents": result.expanded_parents, "wall_s": wall_s})

        paired = []
        for beam in sorted({int(row["beam_per_gpu"]) for row in rows}):
            teacher_row = next(row for row in rows if row["model"] == "teacher" and row["beam_per_gpu"] == beam)
            chain_row = next(row for row in rows if row["model"] == "chain" and row["beam_per_gpu"] == beam)
            paired.append({"beam_per_gpu": beam,
                           "evaluator_speedup": teacher_row["evaluator_ms_max_rank"] / chain_row["evaluator_ms_max_rank"],
                           "end_to_end_speedup": teacher_row["search_ms_max_rank"] / chain_row["search_ms_max_rank"]})
        payload = {"status": "measured_matched_2xt4_beam_search", "world_size": world_size,
                   "gpus": [torch.cuda.get_device_name(index) for index in range(world_size)],
                   "rows": rows, "speedups": paired, "chain_solves": solves}
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

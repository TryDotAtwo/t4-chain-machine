from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Callable

import torch
import torch.distributed as dist

from t4chain.cayleypy_adapter import NativeCube4Evaluator, beam_search_solve, replay_actions
from t4chain.cube4_moves import Cube4Moves
from t4chain.native_runtime import NativeChainCore, full_model_with_native_core
from t4chain.release import load_t4_release
from t4chain.teacher import Cube4TransformerTeacher


def build_scramble(
    solved: torch.Tensor, moves: Cube4Moves, *, depth: int, seed: int
) -> tuple[torch.Tensor, tuple[int, ...]]:
    if depth <= 0:
        raise ValueError("depth must be positive")
    generator = torch.Generator(device=solved.device).manual_seed(seed)
    state = solved
    actions: list[int] = []
    previous = -1
    for _ in range(depth):
        action = int(torch.randint(24, (), generator=generator, device=solved.device))
        if previous >= 0 and action == (previous ^ 1):
            action = (action + 2) % 24
        state = moves.apply(state, action)
        actions.append(action)
        previous = action
    return state, tuple(actions)


def summarize_records(records: list[dict]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[str(record["model"])].append(record)
    summary: dict[str, dict[str, float | int]] = {}
    for model, rows in grouped.items():
        valid = sum(bool(row["solved"] and row["replay_valid"]) for row in rows)
        summary[model] = {
            "attempts": len(rows),
            "replay_valid_solves": valid,
            "solve_rate": valid / len(rows),
            "mean_wall_s": sum(float(row["wall_s"]) for row in rows) / len(rows),
            "mean_expanded_parents": sum(int(row["expanded_parents"]) for row in rows) / len(rows),
        }
    return summary


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched teacher/short/full quality suite on 2xT4")
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--short-release", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--moves-json", type=Path, required=True)
    parser.add_argument("--depths", default="4,6,8,10,12")
    parser.add_argument("--cases-per-depth", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=4096)
    parser.add_argument("--extra-search-depth", type=int, default=3)
    parser.add_argument("--agreement-states", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("quality_2xt4.json"))
    return parser.parse_args()


def _pin_teacher(teacher: Cube4TransformerTeacher, device: torch.device) -> None:
    teacher.tokenizer.positions = teacher.tokenizer.positions.to(device)
    teacher.tokenizer.mask = teacher.tokenizer.mask.to(device)
    teacher.tokenizer.types = teacher.tokenizer.types.to(device)


def _agreement(
    name: str,
    evaluator: Callable[[torch.Tensor], torch.Tensor],
    teacher: Cube4TransformerTeacher,
    moves: Cube4Moves,
    count: int,
    rank: int,
    device: torch.device,
) -> dict[str, float | str]:
    solved = torch.arange(6, device=device).repeat_interleave(16).unsqueeze(0)
    states = torch.cat([
        build_scramble(solved, moves, depth=1 + (index * 17) % 64, seed=700000 + rank * count + index)[0]
        for index in range(count)
    ])
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        target = teacher(states, validate_states=False).float()
        predicted = evaluator(states).float()
    return {
        "model": name,
        "mse_sum": float(torch.nn.functional.mse_loss(predicted, target, reduction="sum")),
        "elements": target.numel(),
        "top1_matches": int((predicted.argmin(1) == target.argmin(1)).sum()),
        "states": states.shape[0],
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
    teacher = Cube4TransformerTeacher.from_checkpoint(args.teacher_checkpoint).freeze().to(device=device, dtype=torch.float16)
    _pin_teacher(teacher, device)
    model, _ = load_t4_release(args.release)
    model = model.to(device=device, dtype=torch.float16).eval()
    core = NativeChainCore.load(args.release, args.library, device=str(device))
    evaluators: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        "teacher": lambda states: teacher(states, validate_states=False).float(),
        "full_chain": lambda states: full_model_with_native_core(model, states, core, validate_states=False).float(),
    }
    if args.short_release is not None:
        short_model, _ = load_t4_release(args.short_release)
        short_model = short_model.to(device=device, dtype=torch.float16).eval()
        short_core = NativeChainCore.load(args.short_release, args.library, device=str(device))
        evaluators["short_chain"] = lambda states: full_model_with_native_core(
            short_model, states, short_core, validate_states=False
        ).float()

    solved = torch.arange(6, device=device).repeat_interleave(16).unsqueeze(0)
    cases = [(depth, case) for depth in map(int, args.depths.split(",")) for case in range(args.cases_per_depth)]
    local_records: list[dict] = []
    for case_index, (depth, case) in enumerate(cases):
        if case_index % world_size != rank:
            continue
        scrambled, scramble_actions = build_scramble(solved, moves, depth=depth, seed=910000 + depth * 100 + case)
        for name, runner in evaluators.items():
            evaluator = NativeCube4Evaluator(runner)
            started = perf_counter()
            result = beam_search_solve(
                scrambled, solved, moves, evaluator,
                beam_width=args.beam_width, max_depth=depth + args.extra_search_depth,
            )
            torch.cuda.synchronize(device)
            wall_s = perf_counter() - started
            replay_valid = result.solved and torch.equal(
                replay_actions(scrambled, moves, result.actions), solved
            )
            local_records.append({
                "model": name, "scramble_depth": depth, "case": case,
                "scramble_actions": list(scramble_actions), "solved": result.solved,
                "replay_valid": replay_valid, "solution_depth": len(result.actions),
                "expanded_parents": result.expanded_parents, "wall_s": wall_s,
            })
            print(json.dumps(local_records[-1]), flush=True)

    per_rank_agreement = max(1, args.agreement_states // world_size)
    local_agreement = [
        _agreement(name, runner, teacher, moves, per_rank_agreement, rank, device)
        for name, runner in evaluators.items() if name != "teacher"
    ]
    gathered_records: list[list[dict] | None] = [None] * world_size
    gathered_agreement: list[list[dict] | None] = [None] * world_size
    if world_size > 1:
        dist.all_gather_object(gathered_records, local_records)
        dist.all_gather_object(gathered_agreement, local_agreement)
    else:
        gathered_records, gathered_agreement = [local_records], [local_agreement]
    if rank == 0:
        records = [row for shard in gathered_records if shard for row in shard]
        agreement_rows = [row for shard in gathered_agreement if shard for row in shard]
        agreement = {}
        for name in {str(row["model"]) for row in agreement_rows}:
            selected = [row for row in agreement_rows if row["model"] == name]
            elements = sum(int(row["elements"]) for row in selected)
            states = sum(int(row["states"]) for row in selected)
            agreement[name] = {
                "teacher_mse": sum(float(row["mse_sum"]) for row in selected) / elements,
                "teacher_top1_agreement": sum(int(row["top1_matches"]) for row in selected) / states,
                "states": states,
            }
        payload = {
            "status": "measured_full_quality_suite", "world_size": world_size,
            "gpus": [torch.cuda.get_device_name(index) for index in range(world_size)],
            "beam_width": args.beam_width, "records": records,
            "summary": summarize_records(records), "agreement": agreement,
        }
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

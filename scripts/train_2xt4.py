from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from t4chain.full_model import T4CacheLoopModel, T4ModelConfig
from t4chain.cube4_moves import Cube4Moves
from t4chain.distillation import DistillationObjective
from t4chain.release import export_t4_release
from t4chain.routes import build_pair_route_catalog
from t4chain.teacher import Cube4TransformerTeacher
from t4chain.training import chain_loss, depth_bucket_for_step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train T4 Chain Machine with static depth tapes")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512, help="per-rank parent states")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--route-count", type=int, default=4, help="routes executed per cache-segment microbatch")
    parser.add_argument("--max-release-cell-calls", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--data", type=Path, help="torch .pt dict with states, targets, optional depths")
    parser.add_argument("--teacher-checkpoint", type=Path, help="published Cube4 transformer model.pth")
    parser.add_argument("--synthetic", action="store_true", help="hardware smoke data, not puzzle training")
    parser.add_argument("--legal-scrambles", action="store_true", help="generate reachable p002 scrambles online")
    parser.add_argument("--moves-json", type=Path, help="p002.json used by --legal-scrambles")
    parser.add_argument("--max-scramble-depth", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("exports/latest"))
    return parser


def _setup_device(requested: str) -> tuple[torch.device, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = requested == "cuda" or (requested == "auto" and torch.cuda.is_available())
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    distributed = world_size > 1
    if distributed:
        if not use_cuda:
            raise RuntimeError("the 2xT4 entrypoint requires CUDA for distributed execution")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return torch.device(f"cuda:{local_rank}" if use_cuda else "cpu"), rank, world_size, distributed


def _synthetic_batch(batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.randint(0, 6, (batch_size, 96), device=device)
    base = state.float().mean(dim=1, keepdim=True)
    offsets = torch.linspace(-1.0, 1.0, 24, device=device)
    return state, base + offsets


def _legal_scramble_batch(
    batch_size: int, device: torch.device, moves: Cube4Moves, max_depth: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if max_depth <= 0:
        raise ValueError("max scramble depth must be positive")
    state = (torch.arange(96, device=device) // 16).expand(batch_size, -1).clone()
    depths = torch.randint(1, max_depth + 1, (batch_size,), device=device)
    previous = torch.full((batch_size,), -1, dtype=torch.long, device=device)
    permutations = moves.permutations.to(device)
    for step in range(max_depth):
        actions = torch.randint(0, 24, (batch_size,), device=device)
        inverse = previous ^ 1
        actions = torch.where(actions == inverse, (actions + 2) % 24, actions)
        candidate = torch.gather(state, 1, permutations[actions])
        active = (step < depths).unsqueeze(1)
        state = torch.where(active, candidate, state)
        previous = torch.where(active.squeeze(1), actions, previous)
    return state, torch.zeros((batch_size, 24), device=device)


def _load_data(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    states = payload["states"]
    targets = payload["targets"]
    if states.ndim != 2 or states.shape[1] != 96 or targets.shape != (states.shape[0], 24):
        raise ValueError("data must contain states [N,96] and targets [N,24]")
    return states.to(device), targets.to(device)


def run(args: argparse.Namespace) -> dict:
    if sum((bool(args.synthetic), args.data is not None, bool(args.legal_scrambles))) != 1:
        raise ValueError("select exactly one of --data, --legal-scrambles, or --synthetic")
    if args.legal_scrambles and (args.moves_json is None or args.teacher_checkpoint is None):
        raise ValueError("legal scrambles require --moves-json and --teacher-checkpoint")
    torch.manual_seed(args.seed)
    device, rank, world_size, distributed = _setup_device(args.device)
    config = T4ModelConfig(activation_checkpointing=device.type == "cuda")
    model = T4CacheLoopModel(config).to(device)
    trainable = DistributedDataParallel(
        model, device_ids=[device.index], find_unused_parameters=True
    ) if distributed else model
    teacher = None
    objective = None
    objective_trainable = None
    if args.teacher_checkpoint is not None:
        teacher = Cube4TransformerTeacher.from_checkpoint(args.teacher_checkpoint).freeze().to(device)
        student_widths = {
            "outer_entry": 96, "middle_entry": 80, "core_base": 64,
            "core_chain": 64, "middle_exit": 80, "outer_exit": 96,
        }
        objective = DistillationObjective(
            teacher_widths={zone: 256 for zone in student_widths},
            student_widths=student_widths,
        ).to(device)
        objective_trainable = DistributedDataParallel(
            objective, device_ids=[device.index]
        ) if distributed else objective
    optimizer_parameters = list(trainable.parameters())
    if objective_trainable is not None:
        optimizer_parameters += list(objective_trainable.parameters())
    optimizer = torch.optim.AdamW(optimizer_parameters, lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    dataset = None if args.data is None else _load_data(args.data, device)
    moves = Cube4Moves.from_json(args.moves_json).to(device) if args.legal_scrambles else None
    processed = 0
    started = time.perf_counter()
    last_metrics: dict[str, float] = {}
    for step in range(args.steps):
        catalog = build_pair_route_catalog()
        segment = depth_bucket_for_step(step, 15, seed=args.seed)
        segment_routes = [route.route_id for route in catalog if route.pair == catalog[segment * 22].pair]
        start_route = (step * args.route_count) % len(segment_routes)
        route_ids = tuple(
            segment_routes[(start_route + offset) % len(segment_routes)]
            for offset in range(min(args.route_count, len(segment_routes)))
        )
        if moves is not None:
            state, target = _legal_scramble_batch(args.batch_size, device, moves, args.max_scramble_depth)
        elif dataset is None:
            state, target = _synthetic_batch(args.batch_size, device)
        else:
            states, targets = dataset
            start = (step * args.batch_size + rank * args.batch_size) % states.shape[0]
            indices = torch.arange(start, start + args.batch_size, device=device) % states.shape[0]
            state, target = states[indices], targets[indices]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            if teacher is None:
                predicted = trainable(state, route_ids)
                loss, last_metrics = chain_loss(predicted, target, ranking_weight=args.ranking_weight)
            else:
                with torch.no_grad():
                    teacher_costs, teacher_anchors = teacher(state, return_anchors=True)
                predicted, student_anchors = trainable(
                    state, route_ids, return_anchors=True
                )
                loss, last_metrics = objective_trainable(
                    predicted, teacher_costs, student_anchors, teacher_anchors
                )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable.parameters(), args.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        processed += state.shape[0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    global_parents = processed * world_size
    metrics = {
        "measured": True,
        "measurement_scope": f"{world_size}x{device.type}",
        "synthetic": bool(args.synthetic),
        "legal_scrambles": bool(args.legal_scrambles),
        "steps": args.steps,
        "world_size": world_size,
        "parents_per_second": global_parents / elapsed,
        "candidates_per_second": global_parents * 24 / elapsed,
        "routes_per_microbatch": args.route_count,
        "teacher_checkpoint_sha256": None if teacher is None else teacher.checkpoint_sha256,
        "elapsed_seconds": elapsed,
        **last_metrics,
    }
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        reference = trainable.module if distributed else trainable
        schedule = reference.core.compile_schedule(
            max_cell_calls=args.max_release_cell_calls, minimum_routes=1
        )
        export_t4_release(reference, schedule, args.output)
        (args.output / "training_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return metrics


def main() -> None:
    metrics = run(build_parser().parse_args())
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

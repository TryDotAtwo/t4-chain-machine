from __future__ import annotations

import argparse
import json
import math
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
from t4chain.routes import build_pair_route_catalog, cache_aware_pair_order
from t4chain.teacher import Cube4TransformerTeacher
from t4chain.training import chain_loss, depth_bucket_for_step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train T4 Chain Machine with static depth tapes")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--base-only-steps", type=int, default=0)
    parser.add_argument("--freeze-base-after-warmup", action="store_true")
    parser.add_argument("--batch-size", type=int, default=512, help="per-rank parent states")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--route-count", type=int, default=4, help="routes executed per cache-segment microbatch")
    parser.add_argument("--max-release-cell-calls", type=int, default=64)
    parser.add_argument("--prune-stages", default="", help="comma-separated descending cell-call budgets")
    parser.add_argument("--recovery-steps", type=int, default=0)
    parser.add_argument("--route-gate-lr-multiplier", type=float, default=10.0)
    parser.add_argument("--route-lr-multiplier", type=float, default=5.0)
    parser.add_argument("--quality-prune-batch-size", type=int, default=0)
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
    if not 0 <= args.base_only_steps <= args.steps:
        raise ValueError("base-only steps must be within the total training steps")
    if sum((bool(args.synthetic), args.data is not None, bool(args.legal_scrambles))) != 1:
        raise ValueError("select exactly one of --data, --legal-scrambles, or --synthetic")
    if args.legal_scrambles and (args.moves_json is None or args.teacher_checkpoint is None):
        raise ValueError("legal scrambles require --moves-json and --teacher-checkpoint")
    if not 0 <= args.warmup_steps < args.steps:
        raise ValueError("warmup steps must be non-negative and below total steps")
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
    gate_ids = {
        id(parameter)
        for name, parameter in trainable.named_parameters()
        if name.endswith(("route_gate_logit", "activity_logit"))
    }
    gate_parameters = [parameter for parameter in trainable.parameters() if id(parameter) in gate_ids]
    route_ids = {
        id(parameter)
        for name, parameter in trainable.named_parameters()
        if "core.routes." in name and id(parameter) not in gate_ids
    }
    route_parameters = [parameter for parameter in trainable.parameters() if id(parameter) in route_ids]
    optimizer_parameters = [
        parameter for parameter in trainable.parameters()
        if id(parameter) not in gate_ids and id(parameter) not in route_ids
    ]
    if objective_trainable is not None:
        optimizer_parameters += list(objective_trainable.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": optimizer_parameters},
            {"params": route_parameters, "lr": args.learning_rate * args.route_lr_multiplier},
            {
                "params": gate_parameters,
                "lr": args.learning_rate * args.route_gate_lr_multiplier,
                "weight_decay": 0.0,
            },
        ],
        lr=args.learning_rate,
    )
    def lr_factor(step: int) -> float:
        if args.warmup_steps and step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        if args.lr_schedule == "constant":
            return 1.0
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    dataset = None if args.data is None else _load_data(args.data, device)
    moves = Cube4Moves.from_json(args.moves_json).to(device) if args.legal_scrambles else None
    processed = 0
    started = time.perf_counter()
    last_metrics: dict[str, float] = {}
    for step in range(args.steps):
        if step == args.base_only_steps and args.freeze_base_after_warmup:
            reference = trainable.module if distributed else trainable
            for name, parameter in reference.named_parameters():
                parameter.requires_grad_(name.startswith("core.routes."))
        catalog = build_pair_route_catalog(config.physical_cells)
        pairs = cache_aware_pair_order(config.physical_cells)
        segment = depth_bucket_for_step(step, len(pairs), seed=args.seed)
        segment_routes = [route.route_id for route in catalog if route.pair == pairs[segment]]
        start_route = (step * args.route_count) % len(segment_routes)
        route_ids = () if step < args.base_only_steps else tuple(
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
        scheduler.step()
        processed += state.shape[0]
        if rank == 0 and args.progress_every > 0 and (step + 1) % args.progress_every == 0:
            print(json.dumps({
                "phase": "training", "step": step + 1, "steps": args.steps,
                "loss": float(loss.detach()), "lr": optimizer.param_groups[0]["lr"],
            }), flush=True)
    recovery_metrics: list[dict] = []
    final_schedule = None
    prune_stages = [int(value) for value in args.prune_stages.split(",") if value]
    if prune_stages:
        if args.recovery_steps <= 0 or any(budget <= 0 for budget in prune_stages):
            raise ValueError("prune stages require positive budgets and recovery steps")
        if prune_stages != sorted(prune_stages, reverse=True):
            raise ValueError("prune stages must be descending")
        reference = trainable.module if distributed else trainable
        surviving = tuple(range(len(reference.core.routes)))
        for stage_index, budget in enumerate(prune_stages):
            previous = surviving
            selection_metric = "gate_activity"
            selection_reference_loss = None
            if args.quality_prune_batch_size > 0 and teacher is not None:
                reference_was_training = reference.training
                reference.eval()
                torch.manual_seed(args.seed + 1000 + stage_index)
                eval_state, _ = _legal_scramble_batch(
                    args.quality_prune_batch_size, device, moves, args.max_scramble_depth
                )
                with torch.no_grad(), torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
                ):
                    teacher_costs = teacher(eval_state)

                    def agreement_loss(schedule: tuple[int, ...]) -> float:
                        return float(torch.nn.functional.mse_loss(reference(eval_state, schedule), teacher_costs))

                    if len(previous) > 64:
                        selection_metric = "teacher_singleton_gain_per_call"
                        selection_reference_loss = agreement_loss(())
                        ranked = sorted(
                            previous,
                            key=lambda route_id: (
                                selection_reference_loss - agreement_loss((route_id,))
                            ) / len(reference.core.routes[route_id].spec.cells),
                            reverse=True,
                        )
                    else:
                        selection_metric = "teacher_leave_one_out_drop_per_call"
                        selection_reference_loss = agreement_loss(previous)
                        ranked = sorted(
                            previous,
                            key=lambda route_id: (
                                agreement_loss(tuple(item for item in previous if item != route_id))
                                - selection_reference_loss
                            ) / len(reference.core.routes[route_id].spec.cells),
                            reverse=True,
                        )
                selected, calls = [], 0
                for route_id in ranked:
                    cost = len(reference.core.routes[route_id].spec.cells)
                    if calls + cost <= budget:
                        selected.append(route_id); calls += cost
                final_schedule = tuple(sorted(selected))
                reference.train(reference_was_training)
            else:
                final_schedule = reference.core.compile_schedule(
                    max_cell_calls=budget, minimum_routes=1, candidate_route_ids=previous
                )
            surviving = final_schedule
            recovery_loss = 0.0
            for recovery_step in range(args.recovery_steps):
                if moves is not None:
                    state, target = _legal_scramble_batch(
                        args.batch_size, device, moves, args.max_scramble_depth
                    )
                elif dataset is not None:
                    states, targets = dataset
                    indices = torch.arange(args.batch_size, device=device) % states.shape[0]
                    state, target = states[indices], targets[indices]
                else:
                    state, target = _synthetic_batch(args.batch_size, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    if teacher is None:
                        predicted = trainable(state, final_schedule)
                        loss, _ = chain_loss(predicted, target, ranking_weight=args.ranking_weight)
                    else:
                        with torch.no_grad():
                            teacher_costs, teacher_anchors = teacher(state, return_anchors=True)
                        predicted, student_anchors = trainable(state, final_schedule, return_anchors=True)
                        loss, _ = objective_trainable(
                            predicted, teacher_costs, student_anchors, teacher_anchors
                        )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable.parameters(), args.gradient_clip)
                scaler.step(optimizer); scaler.update()
                scheduler.step()
                recovery_loss = float(loss.detach())
                processed += state.shape[0]
            recovery_metrics.append({
                "cell_call_budget": budget,
                "route_ids": list(final_schedule),
                "removed_route_ids": sorted(set(previous) - set(final_schedule)),
                "nested_from_previous_stage": set(final_schedule).issubset(previous),
                "selection_metric": selection_metric,
                "selection_reference_loss": selection_reference_loss,
                "actual_cell_calls": sum(len(reference.core.routes[index].spec.cells) for index in final_schedule),
                "recovery_steps": args.recovery_steps,
                "final_loss": recovery_loss,
            })
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    global_parents = processed * world_size
    metrics = {
        "measured": True,
        "measurement_scope": f"{world_size}x{device.type}",
        "synthetic": bool(args.synthetic),
        "legal_scrambles": bool(args.legal_scrambles),
        "prune_recovery": recovery_metrics,
        "steps": args.steps,
        "base_only_steps": args.base_only_steps,
        "chain_training_steps": args.steps - args.base_only_steps,
        "base_frozen_after_warmup": bool(args.freeze_base_after_warmup),
        "world_size": world_size,
        "parents_per_second": global_parents / elapsed,
        "candidates_per_second": global_parents * 24 / elapsed,
        "routes_per_microbatch": args.route_count,
        "teacher_checkpoint_sha256": None if teacher is None else teacher.checkpoint_sha256,
        "elapsed_seconds": elapsed,
        "lr_schedule": args.lr_schedule,
        "warmup_steps": args.warmup_steps,
        "final_learning_rate": optimizer.param_groups[0]["lr"],
        **last_metrics,
    }
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        reference = trainable.module if distributed else trainable
        schedule = final_schedule or reference.core.compile_schedule(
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

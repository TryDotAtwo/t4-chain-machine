from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from t4chain.config import ChainConfig
from t4chain.export import export_model
from t4chain.model import T4ChainModel
from t4chain.program import ProgramBank
from t4chain.training import chain_loss, depth_bucket_for_step


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train T4 Chain Machine with static depth tapes")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512, help="per-rank parent states")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ranking-weight", type=float, default=0.1)
    parser.add_argument("--program-length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--data", type=Path, help="torch .pt dict with states, targets, optional depths")
    parser.add_argument("--synthetic", action="store_true", help="hardware smoke data, not puzzle training")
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


def _synthetic_batch(batch_size: int, config: ChainConfig, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.randint(0, config.colours, (batch_size, config.state_positions), device=device)
    base = state.float().mean(dim=1, keepdim=True)
    offsets = torch.linspace(-1.0, 1.0, config.output_actions, device=device)
    return state, base + offsets


def _load_data(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    states = payload["states"]
    targets = payload["targets"]
    if states.ndim != 2 or states.shape[1] != 96 or targets.shape != (states.shape[0], 24):
        raise ValueError("data must contain states [N,96] and targets [N,24]")
    return states.to(device), targets.to(device)


def run(args: argparse.Namespace) -> dict:
    if not args.synthetic and args.data is None:
        raise ValueError("provide --data for real training or explicitly select --synthetic")
    torch.manual_seed(args.seed)
    device, rank, world_size, distributed = _setup_device(args.device)
    config = ChainConfig(program_length=args.program_length)
    model = T4ChainModel(config, ProgramBank.identity(config)).to(device)
    trainable = DistributedDataParallel(model, device_ids=[device.index]) if distributed else model
    optimizer = torch.optim.AdamW(trainable.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    dataset = None if args.data is None else _load_data(args.data, device)
    processed = 0
    started = time.perf_counter()
    last_metrics: dict[str, float] = {}
    for step in range(args.steps):
        depth_bucket = depth_bucket_for_step(step, config.program_buckets, seed=args.seed)
        if dataset is None:
            state, target = _synthetic_batch(args.batch_size, config, device)
        else:
            states, targets = dataset
            start = (step * args.batch_size + rank * args.batch_size) % states.shape[0]
            indices = torch.arange(start, start + args.batch_size, device=device) % states.shape[0]
            state, target = states[indices], targets[indices]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            predicted = trainable(state, depth_bucket)
            loss, last_metrics = chain_loss(predicted, target, ranking_weight=args.ranking_weight)
        scaler.scale(loss).backward()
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
        "steps": args.steps,
        "world_size": world_size,
        "parents_per_second": global_parents / elapsed,
        "candidates_per_second": global_parents * config.output_actions / elapsed,
        "elapsed_seconds": elapsed,
        **last_metrics,
    }
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        reference = trainable.module if distributed else trainable
        export_model(reference, args.output)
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

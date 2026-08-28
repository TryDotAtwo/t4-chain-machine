from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from t4chain.full_model import T4CacheLoopModel, T4ModelConfig
from t4chain.routes import build_pair_route_catalog, cache_aware_pair_order


def select_route_schedule(cell_call_budget: int, cell_count: int = 3) -> tuple[int, ...]:
    catalog = build_pair_route_catalog(cell_count)
    by_pair: dict[tuple[int, int], list[int]] = {}
    for route in catalog:
        by_pair.setdefault(route.pair, []).append(route.route_id)
    ordered = [
        route_id
        for pair in cache_aware_pair_order(cell_count)
        for route_id in sorted(
            by_pair[pair], key=lambda index: (-len(catalog[index].cells), index)
        )
    ]
    selected: list[int] = []
    remaining = cell_call_budget
    for route_id in ordered:
        cost = len(catalog[route_id].cells)
        if cost <= remaining:
            selected.append(route_id)
            remaining -= cost
        if remaining == 0:
            return tuple(selected)
    raise ValueError(f"cannot exactly represent a {cell_call_budget}-cell budget")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact full-model 2xT4 inference sweep")
    parser.add_argument("--batches", default="64,128,256")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--route-cell-calls", type=int, default=24)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmark_2xt4.json"))
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires CUDA")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    config = T4ModelConfig()
    schedule = select_route_schedule(args.route_cell_calls, config.physical_cells)
    model = T4CacheLoopModel(config).to(device=device, dtype=torch.float16).eval()
    if args.compile:
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)

    rows = []
    for batch in (int(value) for value in args.batches.split(",")):
        states = torch.randint(0, 6, (batch, 96), dtype=torch.long, device=device)
        with torch.inference_mode():
            for _ in range(args.warmup):
                output = model(states, schedule)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iterations):
                output = model(states, schedule)
            end.record()
            end.synchronize()
        elapsed_ms = start.elapsed_time(end)
        elapsed = torch.tensor(elapsed_ms, dtype=torch.float64, device=device)
        if world_size > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        wall_seconds = float(elapsed.item()) / 1000.0
        parents_per_second = batch * args.iterations * world_size / wall_seconds
        row = {
            "batch_per_gpu": batch,
            "elapsed_ms_max_rank": float(elapsed.item()),
            "parents_per_second_2xt4": parents_per_second,
            "candidate_scores_per_second_2xt4": parents_per_second * 24,
            "peak_allocated_bytes_per_rank": torch.cuda.max_memory_allocated(device),
            "checksum": float(output.float().sum().item()),
        }
        if rank == 0:
            print(json.dumps(row, sort_keys=True), flush=True)
            rows.append(row)

    if rank == 0:
        payload = {
            "status": "measured_full_pytorch_fp16_not_native_mxfp4",
            "world_size": world_size,
            "gpus": [torch.cuda.get_device_name(index) for index in range(world_size)],
            "route_cell_calls": args.route_cell_calls,
            "route_ids": list(schedule),
            "compiled": args.compile,
            "rows": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

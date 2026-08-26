from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from t4chain.native_runtime import NativeChainCore, capture_native_full_model, full_model_with_native_core
from t4chain.release import load_t4_release


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Release-backed native-core 2xT4 benchmark")
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--batches", default="512,1024,2048")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("native_full_model_2xt4.json"))
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    model, schedule = load_t4_release(args.release)
    model = model.to(device=device, dtype=torch.float16).eval()
    core = NativeChainCore.load(args.release, args.library, device=str(device))
    rows = []
    for batch in (int(value) for value in args.batches.split(",")):
        states = torch.randint(0, 6, (batch, 96), device=device)
        runner = capture_native_full_model(model, states, core) if args.cuda_graph else None
        graph_eager_max_abs = 0.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            if runner is not None:
                eager_reference = full_model_with_native_core(
                    model, states, core, validate_states=False
                ).clone()
                graph_eager_max_abs = float((runner(states) - eager_reference).abs().max())
            for _ in range(args.warmup):
                scores = runner(states) if runner is not None else full_model_with_native_core(model, states, core, validate_states=False)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
            start.record()
            for _ in range(args.iterations):
                scores = runner(states) if runner is not None else full_model_with_native_core(model, states, core, validate_states=False)
            stop.record(); stop.synchronize()
        elapsed = torch.tensor(start.elapsed_time(stop), dtype=torch.float64, device=device)
        if world_size > 1:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        parents_per_second = batch * args.iterations * world_size * 1000.0 / elapsed.item()
        row = {
            "batch_per_gpu": batch,
            "elapsed_ms_max_rank": elapsed.item(),
            "parents_per_second_2xt4": parents_per_second,
            "candidate_scores_per_second_2xt4": parents_per_second * 24,
            "peak_allocated_bytes_per_rank": torch.cuda.max_memory_allocated(device),
            "checksum": float(scores.float().sum()),
            "graph_eager_max_abs": graph_eager_max_abs,
        }
        if rank == 0:
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    if rank == 0:
        args.output.write_text(json.dumps({
            "status": "measured_release_native_persistent_core",
            "world_size": world_size,
            "gpus": [torch.cuda.get_device_name(index) for index in range(world_size)],
            "route_ids": list(schedule),
            "core_steps": core.step_count,
            "cuda_graph": args.cuda_graph,
            "rows": rows,
        }, indent=2) + "\n", encoding="utf-8")
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

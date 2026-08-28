from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from t4chain.config import T4Hardware
from t4chain.full_model import T4CacheLoopModel, T4ModelConfig
from t4chain.t4_optimizer import T4InferencePolicy, optimize_t4_inference
from t4chain.teacher import Cube4TransformerTeacher, TeacherConfig
from t4chain.supernet import PhysicalCell, SupernetConfig


class DistinctCellCore(nn.Module):
    """Matched 24-layer control: same call-site math, no physical weight reuse."""

    def __init__(self, config: SupernetConfig) -> None:
        super().__init__()
        self.config = config
        self.logical_calls = config.physical_cells * config.base_steps
        self.cells = nn.ModuleList(PhysicalCell(config) for _ in range(self.logical_calls))
        self.step_embeddings = nn.Parameter(torch.zeros(config.base_steps, config.width))
        nn.init.normal_(self.step_embeddings, std=0.02)
        self.base_attention_norms = nn.ModuleList(
            nn.RMSNorm(config.width) for _ in range(self.logical_calls)
        )
        self.base_mlp_norms = nn.ModuleList(
            nn.RMSNorm(config.width) for _ in range(self.logical_calls)
        )
        self.base_attention_gates = nn.Parameter(
            torch.full((config.physical_cells, config.base_steps), 0.5)
        )
        self.base_mlp_gates = nn.Parameter(
            torch.full((config.physical_cells, config.base_steps), 0.5)
        )

    def forward_base(self, hidden: torch.Tensor) -> torch.Tensor:
        for cell_id in range(self.config.physical_cells):
            for step in range(self.config.base_steps):
                call = cell_id * self.config.base_steps + step
                cell = self.cells[call]
                attended = cell.attention(
                    self.base_attention_norms[call](hidden + self.step_embeddings[step])
                )
                hidden = hidden + self.base_attention_gates[cell_id, step] * attended
                mlp = cell.mlp(self.base_mlp_norms[call](hidden))
                hidden = hidden + self.base_mlp_gates[cell_id, step] * mlp
        return hidden

    @staticmethod
    def forward_routes(hidden: torch.Tensor, route_ids: tuple[int, ...]) -> torch.Tensor:
        if route_ids:
            raise ValueError("distinct matched baseline has no chain routes")
        return hidden


def candidate_configs() -> dict[str, T4ModelConfig]:
    common = dict(
        outer_width=256,
        middle_width=192,
        core_width=128,
        outer_ffn=1024,
        middle_ffn=768,
        outer_blocks_per_side=1,
        middle_blocks_per_side=1,
    )
    return {
        "p256_192_128_c2s1_f512": T4ModelConfig(
            **common, core_ffn=512, physical_cells=2, base_steps=1
        ),
        "p256_192_128_c4s2_f384": T4ModelConfig(
            **common, core_ffn=384, physical_cells=4, base_steps=2
        ),
        "p256_192_128_c4s2_f512": T4ModelConfig(
            **common, core_ffn=512, physical_cells=4, base_steps=2
        ),
        "p256_192_128_c6s4_f384": T4ModelConfig(
            **common, core_ffn=384, physical_cells=6, base_steps=4
        ),
        "p256_192_128_c6s4_f512": T4ModelConfig(
            **common, core_ffn=512, physical_cells=6, base_steps=4
        ),
    }


def _measure(model: torch.nn.Module, states: torch.Tensor, warmup: int, iterations: int) -> dict:
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(warmup):
            model(states)
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(iterations):
            output = model(states)
    stop.record()
    stop.synchronize()
    elapsed_ms = start.elapsed_time(stop)
    return {
        "elapsed_ms": elapsed_ms,
        "ms_per_batch": elapsed_ms / iterations,
        "parents_per_second": states.shape[0] * iterations * 1000.0 / elapsed_ms,
        "child_scores_per_second": states.shape[0] * 24 * iterations * 1000.0 / elapsed_ms,
        "checksum": float(output.float().sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full 57-token architecture sweep on one T4")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("architecture_t4.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    states = torch.randint(0, 6, (args.batch, 96), device=device)
    rows = []
    teacher = Cube4TransformerTeacher(TeacherConfig()).to(device=device, dtype=torch.float16).eval()
    rows.append({"name": "published_piece_transformer", **_measure(teacher, states, args.warmup, args.iterations)})
    del teacher
    torch.cuda.empty_cache()
    for name, config in candidate_configs().items():
        model = T4CacheLoopModel(config).to(device=device, dtype=torch.float16).eval()
        analytical = optimize_t4_inference(
            config, T4Hardware(), T4InferencePolicy(route_cell_calls=0)
        )["selected"]
        rows.append(
            {
                "name": name,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "packed_core_bytes": model.packed_core_weight_bytes(),
                "base_core_cell_calls": analytical["base_core_cell_calls"],
                "flops_per_parent": analytical["flops_per_parent"],
                **_measure(model, states, args.warmup, args.iterations),
            }
        )
        del model
        torch.cuda.empty_cache()
    matched_config = candidate_configs()["p256_192_128_c6s4_f512"]
    distinct_model = T4CacheLoopModel(matched_config)
    distinct_model.core = DistinctCellCore(distinct_model.core.config)
    distinct_model = distinct_model.to(device=device, dtype=torch.float16).eval()
    distinct_row = {
        "name": "p256_192_128_distinct24_f512",
        "parameters": sum(parameter.numel() for parameter in distinct_model.parameters()),
        "logical_core_cell_calls": distinct_model.core.logical_calls,
        **_measure(distinct_model, states, args.warmup, args.iterations),
    }
    rows.append(distinct_row)
    del distinct_model
    torch.cuda.empty_cache()
    teacher_speed = rows[0]["parents_per_second"]
    for row in rows[1:]:
        row["speedup_vs_teacher"] = row["parents_per_second"] / teacher_speed
    shared_row = next(row for row in rows if row["name"] == "p256_192_128_c6s4_f512")
    distinct_row["shared_6x4_speedup_at_equal_flops"] = (
        shared_row["parents_per_second"] / distinct_row["parents_per_second"]
    )
    payload = {
        "status": "diagnostic_pytorch_full_57_token_sweep",
        "gpu": torch.cuda.get_device_name(0),
        "batch": args.batch,
        "rows": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

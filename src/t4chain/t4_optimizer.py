from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import T4Hardware
from .full_model import T4ModelConfig


@dataclass(frozen=True, slots=True)
class T4InferencePolicy:
    route_cell_calls: int = 24
    assumed_tensor_peak_fraction: float = 0.20
    target_candidates_per_second_2xt4: int = 30_000_000
    child_candidates_per_parent: int = 24
    shared_overhead_bytes: int = 2 * 1024


def _block_flops(width: int, ffn_width: int, head_dim: int, registers: int) -> int:
    # Q/K/V/O + SwiGLU GEMMs + QK/AV. Elementwise work is deliberately
    # excluded from the tensor-core roofline and must be measured separately.
    projections_and_ffn = registers * 2 * (
        2 * width * width + 2 * width * head_dim + 3 * width * ffn_width
    )
    attention = 4 * registers * registers * width
    return projections_and_ffn + attention


def _full_model_flops(config: T4ModelConfig, route_cell_calls: int) -> dict[str, int]:
    registers = config.registers
    outer = 8 * _block_flops(
        config.outer_width, config.outer_ffn, config.head_dim, registers
    )
    middle = 4 * _block_flops(
        config.middle_width, config.middle_ffn, config.head_dim, registers
    )
    core_cell = _block_flops(config.core_width, 96, 32, registers)
    base_core_cell_calls = 6 * 4
    core = (base_core_cell_calls + route_cell_calls) * core_cell
    stem = 2 * 56 * (3 * config.outer_width) * config.outer_width
    bottlenecks = 2 * registers * (
        2 * config.outer_width * config.middle_width
        + 2 * config.middle_width * config.core_width
    )
    head = 2 * config.outer_width * config.output_actions
    return {
        "stem": stem,
        "outer": outer,
        "middle": middle,
        "core": core,
        "bottlenecks_and_head": bottlenecks + head,
        "core_cell": core_cell,
        "base_core_cell_calls": base_core_cell_calls,
        "total": stem + outer + middle + core + bottlenecks + head,
    }


def optimize_t4_inference(
    config: T4ModelConfig,
    hardware: T4Hardware,
    policy: T4InferencePolicy = T4InferencePolicy(),
) -> dict:
    if policy.route_cell_calls < 0:
        raise ValueError("route cell-call budget cannot be negative")
    if not 0 < policy.assumed_tensor_peak_fraction <= 1:
        raise ValueError("peak fraction must be in (0, 1]")

    # Packed core cell: FP16 GQA plus block-32 MXFP4 SwiGLU matrices/scales.
    attention_bytes = (64 * 64 + 2 * 64 * 32 + 64 * 64) * 2
    ffn_parameters = 3 * 64 * 96
    staged_cell_bytes = attention_bytes + ffn_parameters // 2 + ffn_parameters // 32
    rows = []
    for parents_per_cta in (8, 16, 24, 32):
        state_bytes = 2 * parents_per_cta * config.registers * config.outer_width * 2
        shared_bytes = state_bytes + staged_cell_bytes + policy.shared_overhead_bytes
        rows.append(
            {
                "parents_per_cta": parents_per_cta,
                "state_ping_pong_bytes": state_bytes,
                "staged_core_cell_bytes": staged_cell_bytes,
                "shared_bytes": shared_bytes,
                "fits_shared": shared_bytes <= hardware.preferred_shared_bytes,
            }
        )
    viable = [row for row in rows if row["fits_shared"]]
    if not viable:
        raise RuntimeError("no CTA shape fits the T4 shared-memory contract")
    chosen = max(viable, key=lambda row: row["parents_per_cta"])

    flops = _full_model_flops(config, policy.route_cell_calls)
    modeled_parents_per_second = (
        2
        * hardware.fp16_tensor_flops_per_second
        * policy.assumed_tensor_peak_fraction
        / flops["total"]
    )
    modeled_candidates = modeled_parents_per_second * policy.child_candidates_per_parent
    required_fraction = (
        policy.target_candidates_per_second_2xt4
        * flops["total"]
        / (2 * hardware.fp16_tensor_flops_per_second * policy.child_candidates_per_parent)
    )
    threads = 16 * 32
    selected = {
        **chosen,
        "extra_route_cell_calls": policy.route_cell_calls,
        "base_core_cell_calls": flops["base_core_cell_calls"],
        "flops_per_parent": flops["total"],
        "flop_breakdown": flops,
        "child_candidates_per_parent": policy.child_candidates_per_parent,
        "modeled_candidates_per_second_2xt4": modeled_candidates,
        "required_peak_fraction_for_30m": required_fraction,
        "core_cell_arithmetic_intensity_flops_per_l2_byte": (
            flops["core_cell"] * chosen["parents_per_cta"] / staged_cell_bytes
        ),
        "threads_per_block": threads,
        "active_warps_per_sm": threads // 32,
        "blocks_per_gpu": hardware.sm_count,
        "parents_per_gpu_microtile": hardware.sm_count * chosen["parents_per_cta"],
        "max_registers_per_thread": 65_536 // threads,
        "dynamic_shared_opt_in_required": chosen["shared_bytes"] > 48 * 1024,
    }
    return {
        "hardware": asdict(hardware),
        "policy": asdict(policy),
        "cta_sweep": rows,
        "selected": selected,
        "multi_gpu": {
            "ownership": "independent parent shards",
            "hot_path_collective": "none",
            "merge_boundary": "after local select",
        },
        "measurement_status": "analytical_only_requires_sm75_end_to_end_profile",
    }

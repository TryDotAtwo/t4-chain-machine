from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

from .config import T4Hardware
from .full_model import T4ModelConfig


@dataclass(frozen=True, slots=True)
class T4InferencePolicy:
    route_cell_calls: int = 24
    assumed_tensor_peak_fraction: float = 0.20
    target_candidates_per_second_2xt4: int = 30_000_000
    child_candidates_per_parent: int = 24
    shared_overhead_bytes: int = 2 * 1024


@dataclass(frozen=True, slots=True)
class ComputeBoundSweep:
    widths: tuple[int, ...] = (96, 128, 160, 192)
    ffn_widths: tuple[int, ...] = (256, 384, 512, 768)
    physical_cells: tuple[int, ...] = (2, 3, 4, 6)
    states_per_cta: tuple[int, ...] = (8, 16, 24, 32)
    segment_calls: tuple[int, ...] = (4, 8, 16, 32)
    sequence_tokens: int = 57
    head_dim: int = 32
    shared_overhead_bytes: int = 2 * 1024
    roofline_headroom: float = 1.25


def _fp16_cell_parameters(width: int, ffn_width: int, head_dim: int) -> int:
    return 2 * width * width + 2 * width * head_dim + 3 * width * ffn_width


def enumerate_compute_bound_candidates(
    hardware: T4Hardware, sweep: ComputeBoundSweep = ComputeBoundSweep()
) -> list[dict]:
    """Enumerate SM75 cell-major shapes with distinct HBM/L2/shared rooflines.

    HBM accounting is deliberately pessimistic: every segment reads and writes
    its hidden tile. L2 additionally supplies one physical cell per CTA/segment.
    Shared accounting includes every per-call weight consumption plus active
    vectors; only a double-buffered K-panel, not the whole cell, is staged at once.
    """
    rows: list[dict] = []
    balances = {
        "hbm": hardware.fp16_tensor_flops_per_second / hardware.hbm_bytes_per_second,
        "l2": hardware.fp16_tensor_flops_per_second / hardware.measured_l2_bytes_per_second,
        "l1": hardware.fp16_tensor_flops_per_second / hardware.measured_l1_bytes_per_second,
        "shared": hardware.fp16_tensor_flops_per_second
        / hardware.measured_shared_bytes_per_second,
    }
    for width, ffn, cells, states, calls in product(
        sweep.widths,
        sweep.ffn_widths,
        sweep.physical_cells,
        sweep.states_per_cta,
        sweep.segment_calls,
    ):
        tensor_core_compatible = width % 16 == 0 and ffn % 16 == 0 and sweep.head_dim % 16 == 0
        parameters = _fp16_cell_parameters(width, ffn, sweep.head_dim)
        cell_bytes = 2 * parameters
        model_bytes = cells * cell_bytes
        state_bytes = sweep.sequence_tokens * width * 2
        active_state_bytes = states * width * 2
        largest_panel_axis = max(width, ffn)
        double_buffered_weight_panel = 2 * 16 * largest_panel_axis * 2
        shared_bytes = active_state_bytes + double_buffered_weight_panel + sweep.shared_overhead_bytes
        flops_per_call = _block_flops(width, ffn, sweep.head_dim, sweep.sequence_tokens)
        useful_flops = calls * flops_per_call

        hbm_bytes_per_state = 2 * state_bytes
        l2_bytes_per_state = 2 * state_bytes + cell_bytes / states
        l1_bytes_per_state = calls * (cell_bytes / states + 2 * state_bytes)
        shared_bytes_per_state = calls * 4 * state_bytes
        transferred = {
            "hbm": hbm_bytes_per_state,
            "l2": l2_bytes_per_state,
            "l1": l1_bytes_per_state,
            "shared": shared_bytes_per_state,
        }
        intensity = {level: useful_flops / amount for level, amount in transferred.items()}
        compute_bound = {
            level: intensity[level] >= balance * sweep.roofline_headroom
            for level, balance in balances.items()
        }
        reasons = []
        if not tensor_core_compatible:
            reasons.append("tensor_core_shape")
        if model_bytes > hardware.l2_bytes:
            reasons.append("l2_capacity")
        if shared_bytes > hardware.preferred_shared_bytes:
            reasons.append("shared_capacity")
        reasons.extend(f"{level}_roofline" for level, ok in compute_bound.items() if not ok)
        rows.append(
            {
                "width": width,
                "ffn_width": ffn,
                "physical_cells": cells,
                "states_per_cta": states,
                "segment_calls": calls,
                "tensor_core_compatible": tensor_core_compatible,
                "cell_bytes": cell_bytes,
                "model_bytes": model_bytes,
                "shared_bytes": shared_bytes,
                "useful_flops_per_state": useful_flops,
                "bytes_per_state": transferred,
                "roofline_balance_flops_per_byte": balances,
                "intensity_flops_per_byte": intensity,
                "compute_bound_at": compute_bound,
                "rejection_reasons": reasons,
                "accepted_analytically": not reasons,
            }
        )
    return rows


def _block_flops(width: int, ffn_width: int, head_dim: int, tokens: int) -> int:
    # Q/K/V/O + SwiGLU GEMMs + QK/AV. Elementwise work is deliberately
    # excluded from the tensor-core roofline and must be measured separately.
    projections_and_ffn = tokens * 2 * (
        2 * width * width + 2 * width * head_dim + 3 * width * ffn_width
    )
    attention = 4 * tokens * tokens * width
    return projections_and_ffn + attention


def _full_model_flops(config: T4ModelConfig, route_cell_calls: int) -> dict[str, int]:
    tokens = config.sequence_tokens
    outer = 2 * config.outer_blocks_per_side * _block_flops(
        config.outer_width, config.outer_ffn, config.head_dim, tokens
    )
    middle = 2 * config.middle_blocks_per_side * _block_flops(
        config.middle_width, config.middle_ffn, config.head_dim, tokens
    )
    core_cell = _block_flops(config.core_width, config.core_ffn, config.head_dim, tokens)
    base_core_cell_calls = config.physical_cells * config.base_steps
    core = (base_core_cell_calls + route_cell_calls) * core_cell
    stem = 2 * 56 * (3 * config.outer_width) * config.outer_width
    bottlenecks = 2 * tokens * (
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
    kv_width = config.head_dim
    attention_bytes = (
        2 * config.core_width * config.core_width
        + 2 * config.core_width * kv_width
    ) * 2
    ffn_parameters = 3 * config.core_width * config.core_ffn
    staged_cell_bytes = attention_bytes + ffn_parameters // 2 + ffn_parameters // 32
    rows = []
    # SM75 has no asynchronous global-to-shared copy pipeline.  A second
    # decoded weight panel consumes capacity without overlapping WMMA work, so
    # the T4 kernel reuses one 16-column panel across K phases.
    panel_bytes = 16 * max(config.core_width, config.core_ffn) * 2
    for token_rows_per_cta in (16, 32, 64, 128):
        state_bytes = 2 * token_rows_per_cta * config.core_width * 2
        shared_bytes = state_bytes + panel_bytes + policy.shared_overhead_bytes
        rows.append(
            {
                "token_rows_per_cta": token_rows_per_cta,
                "state_ping_pong_bytes": state_bytes,
                "staged_core_cell_bytes": staged_cell_bytes,
                "resident_weight_panel_bytes": panel_bytes,
                "shared_bytes": shared_bytes,
                "fits_shared": shared_bytes <= hardware.preferred_shared_bytes,
            }
        )
    viable = [row for row in rows if row["fits_shared"]]
    if not viable:
        raise RuntimeError("no CTA shape fits the T4 shared-memory contract")
    chosen = max(viable, key=lambda row: row["token_rows_per_cta"])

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
    threads = 8 * 32
    selected = {
        **chosen,
        "extra_route_cell_calls": policy.route_cell_calls,
        "base_core_cell_calls": flops["base_core_cell_calls"],
        "flops_per_parent": flops["total"],
        "flop_breakdown": flops,
        "child_candidates_per_parent": policy.child_candidates_per_parent,
        "sequence_tokens": config.sequence_tokens,
        "modeled_candidates_per_second_2xt4": modeled_candidates,
        "required_peak_fraction_for_30m": required_fraction,
        "core_cell_arithmetic_intensity_flops_per_l2_byte": (
            flops["core_cell"] / staged_cell_bytes
        ),
        "stages_full_cell_in_shared": False,
        "threads_per_block": threads,
        "active_warps_per_sm": threads // 32,
        "blocks_per_gpu": hardware.sm_count * 2,
        "token_rows_per_gpu_wave": hardware.sm_count * 2 * chosen["token_rows_per_cta"],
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

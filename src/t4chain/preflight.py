from __future__ import annotations

import json

from .config import T4Hardware
from .full_model import T4CacheLoopModel, T4ModelConfig
from .t4_optimizer import optimize_t4_inference


def build_preflight(config: T4ModelConfig, hardware: T4Hardware) -> dict:
    model = T4CacheLoopModel(config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    core_ffn_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("core.cells.")
        and any(part in name for part in (".gate.weight", ".up.weight", ".down.weight"))
    )
    scale_bytes = core_ffn_parameters // 32
    packed_model_bytes = (
        (parameter_count - core_ffn_parameters) * 2
        + core_ffn_parameters // 2
        + scale_bytes
    )
    attention_cell_bytes = (
        2 * config.core_width * config.core_width
        + 2 * config.core_width * config.head_dim
    ) * 2
    ffn_cell_parameters = 3 * config.core_width * config.core_ffn
    selected_cell_bytes = (
        attention_cell_bytes + ffn_cell_parameters // 2 + ffn_cell_parameters // 32
    )
    return {
        "architecture": "t4-cacheloop-cube4-v1",
        "status": "analytical_preflight_not_end_to_end_benchmark",
        "cache": {
            "parameter_count": parameter_count,
            "fp16_model_bytes": parameter_count * 2,
            "packed_model_bytes": packed_model_bytes,
            "packed_core_bytes": model.packed_core_weight_bytes(),
            "selected_core_cell_bytes": selected_cell_bytes,
            "l2_bytes": hardware.l2_bytes,
            "preferred_shared_bytes": hardware.preferred_shared_bytes,
            "model_fits_l2": packed_model_bytes <= hardware.l2_bytes,
            "packed_core_fits_l2": model.packed_core_weight_bytes() <= hardware.l2_bytes,
            "selected_cell_fits_l2": selected_cell_bytes <= hardware.l2_bytes,
            "program_routes": 330,
            "route_catalog_bytes": 1170 + 331 * 2,
            "tape_fits_constant_cache": 1170 + 331 * 2
            <= hardware.constant_cache_bytes_per_sm,
        },
        "roofline": {
            "t4_l2_balance_flops_per_byte": hardware.fp16_tensor_flops_per_second
            / hardware.measured_l2_bytes_per_second,
        },
        "t4_optimizer": optimize_t4_inference(config, hardware),
        "throughput_gates_candidates_per_second_2xt4": {
            "minimum": 10_000_000,
            "good": 30_000_000,
            "stretch": 50_000_000,
            "measured_end_to_end_native": None,
        },
    }


def main() -> None:
    print(json.dumps(build_preflight(T4ModelConfig(), T4Hardware()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

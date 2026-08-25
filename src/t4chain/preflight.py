from __future__ import annotations

import json

from .config import ChainConfig, T4Hardware


BASELINE_FLOPS_PER_PARENT = 371_933_184


def build_preflight(config: ChainConfig, hardware: T4Hardware) -> dict:
    cache = config.cache_report(hardware)
    cta_parents = 16
    selected_weight_bytes = int(cache["selected_pair_fp16_bytes"])
    intensity = config.flops_per_instruction_per_parent * cta_parents / selected_weight_bytes
    l2_balance = hardware.fp16_tensor_flops_per_second / hardware.measured_l2_bytes_per_second
    return {
        "architecture": "t4-chain-machine-v1",
        "status": "analytical_preflight_not_t4_benchmark",
        "cache": cache,
        "compute": {
            "flops_per_instruction_per_parent": config.flops_per_instruction_per_parent,
            "instructions_per_parent": config.program_length,
            "flops_per_parent": config.flops_per_parent,
            "cta_parents": cta_parents,
        },
        "roofline": {
            "cta_flops_per_selected_weight_byte": intensity,
            "t4_l2_balance_flops_per_byte": l2_balance,
            "above_l2_balance": intensity > l2_balance,
        },
        "comparison": {
            "published_baseline_flops_per_parent": BASELINE_FLOPS_PER_PARENT,
            "baseline_arithmetic_ratio": BASELINE_FLOPS_PER_PARENT / config.flops_per_parent,
        },
        "throughput_gates_candidates_per_second_2xt4": {
            "minimum": 10_000_000,
            "good": 30_000_000,
            "stretch": 50_000_000,
            "measured": None,
        },
    }


def main() -> None:
    print(json.dumps(build_preflight(ChainConfig(), T4Hardware()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


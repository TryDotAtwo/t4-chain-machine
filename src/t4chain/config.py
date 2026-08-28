from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class T4Hardware:
    """Stable hardware facts used by the analytical preflight."""

    sm_count: int = 40
    compute_capability: tuple[int, int] = (7, 5)
    l2_bytes: int = 4 * 1024 * 1024
    unified_l1_shared_bytes: int = 96 * 1024
    preferred_shared_bytes: int = 64 * 1024
    constant_cache_bytes_per_sm: int = 8 * 1024
    hbm_bytes_per_second: int = 320_000_000_000
    measured_l2_bytes_per_second: int = 1_270_000_000_000
    measured_l1_bytes_per_second: int = 4_000_000_000_000
    measured_shared_bytes_per_second: int = 8_000_000_000_000
    fp16_tensor_flops_per_second: int = 65_000_000_000_000


@dataclass(frozen=True, slots=True)
class ChainConfig:
    state_positions: int = 96
    colours: int = 6
    registers: int = 4
    width: int = 64
    q_heads: int = 2
    kv_heads: int = 1
    head_dim: int = 32
    ffn_width: int = 96
    attention_primitives: int = 8
    ffn_primitives: int = 16
    program_buckets: int = 8
    program_length: int = 64
    output_actions: int = 24
    pattern_rows: int = 258

    def __post_init__(self) -> None:
        if not 1 <= self.attention_primitives <= 8:
            raise ValueError("attention primitives must fit in opcode bits 0..2")
        if not 1 <= self.ffn_primitives <= 16:
            raise ValueError("FFN primitives must fit in opcode bits 3..6")
        if self.width != self.q_heads * self.head_dim:
            raise ValueError("width must equal q_heads * head dimensions")
        if self.kv_heads * self.head_dim > self.width:
            raise ValueError("KV head dimensions cannot exceed width")
        if min(self.registers, self.program_buckets, self.program_length) <= 0:
            raise ValueError("register and program dimensions must be positive")

    @property
    def program_bytes(self) -> int:
        return self.program_buckets * self.program_length

    @property
    def analytical_parameter_count(self) -> int:
        # Frozen v1 pack contract. It includes stem, primitive library, primitive
        # normalization/scalars, and the output head.
        return 351_360

    @property
    def flops_per_instruction_per_parent(self) -> int:
        # CTA-level arithmetic model for four registers, including projections,
        # attention, FFN and fused residual/normalization work.
        return 200_704

    @property
    def flops_per_parent(self) -> int:
        return self.program_length * self.flops_per_instruction_per_parent

    def cache_report(self, hardware: T4Hardware) -> dict[str, int | bool]:
        library_bytes = (
            self.attention_primitives + self.ffn_primitives
        ) * 24 * 1024
        model_bytes = self.analytical_parameter_count * 2
        return {
            **asdict(hardware),
            "program_bytes": self.program_bytes,
            "model_fp16_bytes": model_bytes,
            "primitive_library_fp16_bytes": library_bytes,
            "selected_pair_fp16_bytes": 48 * 1024,
            "selected_half_cell_fp16_bytes": 24 * 1024,
            "model_fits_l2": model_bytes <= hardware.l2_bytes,
            "tape_fits_constant_cache": self.program_bytes
            <= hardware.constant_cache_bytes_per_sm,
        }

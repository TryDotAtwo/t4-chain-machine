from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import ChainConfig


def encode_opcode(attention: int, ffn: int, scale: float) -> int:
    if not 0 <= attention <= 7:
        raise ValueError("attention must be in [0, 7]")
    if not 0 <= ffn <= 15:
        raise ValueError("ffn must be in [0, 15]")
    if scale not in (0.5, 1.0):
        raise ValueError("scale must be 0.5 or 1.0")
    return attention | (ffn << 3) | ((1 if scale == 1.0 else 0) << 7)


def decode_opcode(opcode: int) -> tuple[int, int, float]:
    if not 0 <= opcode <= 255:
        raise ValueError("opcode must be one byte")
    return opcode & 0b111, (opcode >> 3) & 0b1111, 1.0 if opcode & 0x80 else 0.5


@dataclass(slots=True)
class ProgramBank:
    tapes: torch.Tensor
    config: ChainConfig

    def __post_init__(self) -> None:
        expected = (self.config.program_buckets, self.config.program_length)
        if tuple(self.tapes.shape) != expected:
            raise ValueError(f"tapes must have shape {expected}")
        if self.tapes.dtype != torch.uint8:
            raise ValueError("tapes must use torch.uint8")
        self.tapes = self.tapes.detach().cpu().contiguous()

    @classmethod
    def identity(cls, config: ChainConfig) -> "ProgramBank":
        rows = []
        for bucket in range(config.program_buckets):
            rows.append(
                [
                    encode_opcode(
                        step % config.attention_primitives,
                        (step + bucket) % config.ffn_primitives,
                        0.5 if step % 2 == 0 else 1.0,
                    )
                    for step in range(config.program_length)
                ]
            )
        return cls(torch.tensor(rows, dtype=torch.uint8), config)

    @classmethod
    def from_bytes(cls, payload: bytes, config: ChainConfig) -> "ProgramBank":
        if len(payload) != config.program_bytes:
            raise ValueError(f"program payload must contain {config.program_bytes} bytes")
        return cls(torch.tensor(list(payload), dtype=torch.uint8).reshape(
            config.program_buckets, config.program_length
        ), config)

    def to_bytes(self) -> bytes:
        return self.tapes.numpy().tobytes(order="C")

    def opcode(self, bucket: int, step: int) -> tuple[int, int, float]:
        return decode_opcode(int(self.tapes[bucket, step]))

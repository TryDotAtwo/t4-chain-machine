from __future__ import annotations

import math
from dataclasses import dataclass

import torch


E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


@dataclass(frozen=True, slots=True)
class MXFP4Tensor:
    values: torch.Tensor
    scales_e8m0: torch.Tensor
    original_shape: tuple[int, ...]
    padded_elements: int
    block_size: int = 32


def pack_mxfp4(weight: torch.Tensor, *, block_size: int = 32) -> MXFP4Tensor:
    if block_size != 32:
        raise ValueError("MXFP4 uses OCP block size 32")
    flat = weight.detach().float().flatten()
    padded_elements = math.ceil(flat.numel() / block_size) * block_size
    padded = torch.zeros(padded_elements, dtype=torch.float32, device=flat.device)
    padded[: flat.numel()] = flat
    blocks = padded.reshape(-1, block_size)
    maximum = blocks.abs().amax(dim=1)
    raw_scale = maximum / 6.0
    exponent = torch.ceil(torch.log2(raw_scale.clamp_min(torch.finfo(torch.float32).tiny)))
    exponent = exponent.clamp(-127, 127)
    exponent = torch.where(maximum == 0, torch.full_like(exponent, -127), exponent)
    scales = torch.pow(2.0, exponent).unsqueeze(1)
    normalized = (blocks / scales).clamp(-6.0, 6.0)
    levels = E2M1_LEVELS.to(flat.device)
    magnitude_codes = (normalized.abs().unsqueeze(-1) - levels).abs().argmin(dim=-1).to(torch.uint8)
    sign = ((normalized < 0) & (magnitude_codes != 0)).to(torch.uint8) << 3
    nibbles = (magnitude_codes | sign).flatten()
    packed = nibbles[0::2] | (nibbles[1::2] << 4)
    return MXFP4Tensor(
        values=packed.cpu(),
        scales_e8m0=(exponent.to(torch.int16) + 127).to(torch.uint8).cpu(),
        original_shape=tuple(weight.shape),
        padded_elements=padded_elements,
        block_size=block_size,
    )


def unpack_mxfp4(packed: MXFP4Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    target = torch.device("cpu" if device is None else device)
    values = packed.values.to(target)
    nibbles = torch.empty(values.numel() * 2, dtype=torch.uint8, device=target)
    nibbles[0::2] = values & 0x0F
    nibbles[1::2] = values >> 4
    magnitudes = E2M1_LEVELS.to(target)[(nibbles & 0x07).long()]
    signs = torch.where(nibbles & 0x08 != 0, -1.0, 1.0)
    scales = torch.pow(2.0, packed.scales_e8m0.to(target).float() - 127)
    restored = magnitudes.reshape(-1, packed.block_size) * signs.reshape(-1, packed.block_size)
    restored = restored * scales.unsqueeze(1)
    elements = math.prod(packed.original_shape)
    return restored.flatten()[:elements].reshape(packed.original_shape)


def fake_quantize_mxfp4(weight: torch.Tensor) -> torch.Tensor:
    dequantized = unpack_mxfp4(pack_mxfp4(weight), device=weight.device).to(weight.dtype)
    return weight + (dequantized - weight).detach()

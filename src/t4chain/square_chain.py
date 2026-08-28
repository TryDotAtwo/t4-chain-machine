from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class SquareChainConfig:
    width: int = 1280
    calls: int = 29
    registers: int = 4

    def __post_init__(self) -> None:
        if self.width <= 0 or self.width % 16:
            raise ValueError("width must be a positive Tensor Core multiple of 16")
        if self.calls <= 0 or self.registers <= 0:
            raise ValueError("calls and registers must be positive")

    @property
    def parameter_count(self) -> int:
        return self.width * self.width + 2 * self.calls * self.width + self.calls

    @property
    def fp16_parameter_bytes(self) -> int:
        return 2 * self.parameter_count

    @property
    def flops_per_state(self) -> int:
        return self.calls * self.registers * 2 * self.width * self.width


class SquareRecurrentChain(nn.Module):
    """One L2-resident dense cell programmed by cheap per-call parameters."""

    def __init__(self, config: SquareChainConfig = SquareChainConfig()) -> None:
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.empty(config.width, config.width))
        self.call_scales = nn.Parameter(torch.ones(config.calls, config.width))
        self.call_biases = nn.Parameter(torch.zeros(config.calls, config.width))
        self.call_gates = nn.Parameter(torch.full((config.calls,), -3.0))
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(config.width))

    def forward(self, hidden: torch.Tensor, *, calls: int | None = None) -> torch.Tensor:
        count = self.config.calls if calls is None else calls
        if not 0 < count <= self.config.calls:
            raise ValueError("call count must be within the compiled chain capacity")
        if hidden.ndim != 3 or hidden.shape[1:] != (self.config.registers, self.config.width):
            raise ValueError("hidden must have shape [batch, registers, width]")
        for step in range(count):
            mixed = F.linear(hidden, self.weight)
            programmed = mixed * self.call_scales[step] + self.call_biases[step]
            hidden = hidden + torch.sigmoid(self.call_gates[step]) * F.silu(programmed)
        return hidden

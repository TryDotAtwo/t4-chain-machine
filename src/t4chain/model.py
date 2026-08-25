from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ChainConfig
from .program import ProgramBank


class PositionColourPatternStem(nn.Module):
    """Exactly 53,376 parameters: 36,864 direct + 16,512 pattern rows."""

    def __init__(self, config: ChainConfig) -> None:
        super().__init__()
        self.config = config
        self.position_colour = nn.Parameter(
            torch.empty(config.state_positions, config.colours, config.width)
        )
        self.pattern = nn.Embedding(config.pattern_rows, config.width)
        nn.init.normal_(self.position_colour, std=0.02)
        nn.init.normal_(self.pattern.weight, std=0.02)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        batch = state.shape[0]
        positions = torch.arange(self.config.state_positions, device=state.device)
        embedded = self.position_colour[positions.unsqueeze(0), state]
        registers = embedded.reshape(
            batch, self.config.registers, -1, self.config.width
        ).sum(dim=2) / math.sqrt(self.config.state_positions / self.config.registers)

        corner = state[:, 0] * 36 + state[:, 1] * 6 + state[:, 2]
        wing = 216 + state[:, 3] * 6 + state[:, 4]
        centre = 252 + state[:, 5]
        corrections = self.pattern(torch.stack((corner, wing, centre), dim=1))
        registers = registers.clone()
        registers[:, :3] = registers[:, :3] + corrections
        registers[:, 3] = registers[:, 3] + corrections.mean(dim=1)
        return registers


class AttentionPrimitive(nn.Module):
    def __init__(self, config: ChainConfig) -> None:
        super().__init__()
        kv_width = config.kv_heads * config.head_dim
        self.config = config
        self.norm = nn.RMSNorm(config.width)
        self.q = nn.Linear(config.width, config.width, bias=False)
        self.k = nn.Linear(config.width, kv_width, bias=False)
        self.v = nn.Linear(config.width, kv_width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, registers: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = registers.shape
        normalized = self.norm(registers)
        q = self.q(normalized).view(
            batch, tokens, self.config.q_heads, self.config.head_dim
        ).transpose(1, 2)
        k = self.k(normalized).view(
            batch, tokens, self.config.kv_heads, self.config.head_dim
        ).transpose(1, 2)
        v = self.v(normalized).view(
            batch, tokens, self.config.kv_heads, self.config.head_dim
        ).transpose(1, 2)
        if self.config.q_heads != self.config.kv_heads:
            repeats = self.config.q_heads // self.config.kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(
            self.config.head_dim
        )
        attended = torch.matmul(scores.softmax(dim=-1), v)
        attended = attended.transpose(1, 2).contiguous().view(
            batch, tokens, self.config.width
        )
        return self.out(attended)


class FFNPrimitive(nn.Module):
    def __init__(self, config: ChainConfig) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(config.width)
        self.up = nn.Linear(config.width, config.ffn_width, bias=False)
        self.down = nn.Linear(config.ffn_width, config.width, bias=False)

    def forward(self, registers: torch.Tensor) -> torch.Tensor:
        return self.down(F.relu(self.up(self.norm(registers))))


class T4ChainModel(nn.Module):
    def __init__(self, config: ChainConfig, programs: ProgramBank) -> None:
        super().__init__()
        if programs.config != config:
            raise ValueError("program bank config must match model config")
        self.config = config
        self.programs = programs
        self.stem = PositionColourPatternStem(config)
        self.attention = nn.ModuleList(
            AttentionPrimitive(config) for _ in range(config.attention_primitives)
        )
        self.ffn = nn.ModuleList(
            FFNPrimitive(config) for _ in range(config.ffn_primitives)
        )
        self.head = nn.Linear(config.width, config.output_actions, bias=False)

    def _validate(self, state: torch.Tensor, depth_bucket: int) -> None:
        if state.ndim != 2 or state.shape[1] != self.config.state_positions:
            raise ValueError(f"state must have shape [batch, {self.config.state_positions}]")
        if state.dtype not in (torch.int32, torch.int64):
            raise ValueError("state must use an integer dtype")
        if state.numel() and (int(state.min()) < 0 or int(state.max()) >= self.config.colours):
            raise ValueError(f"state colours must be in [0, {self.config.colours - 1}]")
        if not 0 <= depth_bucket < self.config.program_buckets:
            raise ValueError("depth bucket is outside the program bank")

    def forward(self, state: torch.Tensor, depth_bucket: int) -> torch.Tensor:
        self._validate(state, depth_bucket)
        registers = self.stem(state)
        for step in range(self.config.program_length):
            attention_id, ffn_id, scale = self.programs.opcode(depth_bucket, step)
            registers = registers + scale * self.attention[attention_id](registers)
            registers = registers + scale * self.ffn[ffn_id](registers)
        return self.head(registers.mean(dim=1))

    def parameter_bytes(self, dtype: torch.dtype = torch.float16) -> int:
        bytes_per_element = torch.empty((), dtype=dtype).element_size()
        return sum(parameter.numel() for parameter in self.parameters()) * bytes_per_element

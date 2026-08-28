from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from .cube4_tokenizer import Cube4PieceTokenizer
from .full_model import CausalGQASwiGLUBlock
from .square_chain import SquareChainConfig, SquareRecurrentChain
from .t4_optimizer import _block_flops


@dataclass(frozen=True, slots=True)
class SquareEvaluatorConfig:
    outer_width: int = 96
    outer_ffn: int = 128
    head_dim: int = 16
    registers: int = 4
    output_actions: int = 24
    core: SquareChainConfig = field(default_factory=SquareChainConfig)

    def __post_init__(self) -> None:
        if self.outer_width % 16 or self.outer_ffn % 16 or self.head_dim % 16:
            raise ValueError("outer dimensions must be Tensor Core multiples of 16")
        if self.registers != self.core.registers:
            raise ValueError("outer and core register counts must match")

    @property
    def flops_per_state(self) -> int:
        stem = 2 * 56 * (3 * self.outer_width) * self.outer_width
        outer = 2 * _block_flops(
            self.outer_width, self.outer_ffn, self.head_dim, self.registers
        )
        bottlenecks = 4 * self.registers * self.outer_width * self.core.width
        head = 2 * self.outer_width * self.output_actions
        return stem + outer + bottlenecks + self.core.flops_per_state + head


class T4SquareChainEvaluator(nn.Module):
    """Small Cube4 evaluator whose compute is dominated by one L2-resident cell."""

    def __init__(self, config: SquareEvaluatorConfig = SquareEvaluatorConfig()) -> None:
        super().__init__()
        self.config = config
        self.tokenizer = Cube4PieceTokenizer()
        self.local_value_embedding = nn.Embedding(18, config.outer_width)
        self.piece_projection = nn.Linear(3 * config.outer_width, config.outer_width, bias=False)
        self.piece_position_embedding = nn.Embedding(56, config.outer_width)
        self.piece_type_embedding = nn.Embedding(3, config.outer_width)
        self.input_norm = nn.RMSNorm(config.outer_width)
        self.entry = CausalGQASwiGLUBlock(config.outer_width, config.outer_ffn, config.head_dim)
        self.up = nn.Linear(config.outer_width, config.core.width, bias=False)
        self.core = SquareRecurrentChain(config.core)
        self.down = nn.Linear(config.core.width, config.outer_width, bias=False)
        self.exit = CausalGQASwiGLUBlock(config.outer_width, config.outer_ffn, config.head_dim)
        self.final_norm = nn.RMSNorm(config.outer_width)
        self.output = nn.Linear(config.outer_width, config.output_actions, bias=False)
        self.register_buffer("local_offsets", torch.arange(3) * 6, persistent=False)
        self.register_buffer("piece_positions", self.tokenizer.positions.flatten().clone(), persistent=False)
        self.register_buffer("piece_mask", self.tokenizer.mask.clone(), persistent=False)
        self.register_buffer("piece_types", self.tokenizer.types.clone(), persistent=False)

    def _stem(self, states: torch.Tensor, *, validate_states: bool) -> torch.Tensor:
        if validate_states:
            states = self.tokenizer._validate(states)
        elif states.ndim != 2 or states.shape[1] != 96 or states.dtype != torch.long:
            raise ValueError("hot-path Cube4 states must be int64 [batch, 96]")
        colours = states.index_select(1, self.piece_positions).reshape(states.shape[0], 56, 3)
        colours = colours.masked_fill(~self.piece_mask.unsqueeze(0), 0)
        ids = colours + self.local_offsets.view(1, 1, 3)
        local = self.local_value_embedding(ids) * self.piece_mask.view(1, 56, 3, 1)
        pieces = self.piece_projection(local.reshape(states.shape[0], 56, -1))
        pieces = pieces + self.piece_position_embedding.weight.unsqueeze(0)
        pieces = pieces + self.piece_type_embedding(self.piece_types).unsqueeze(0)
        return self.input_norm(
            pieces.reshape(states.shape[0], self.config.registers, 14, -1).mean(dim=2)
        )

    def forward(self, states: torch.Tensor, *, validate_states: bool = True) -> torch.Tensor:
        outer = self.entry(self._stem(states, validate_states=validate_states))
        core = self.core(self.up(outer))
        outer = outer + self.down(core)
        outer = self.exit(outer)
        return self.output(self.final_norm(outer).mean(dim=1))

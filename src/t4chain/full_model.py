from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .cube4_tokenizer import Cube4PieceTokenizer
from .supernet import RecurrentChainSupernet, SupernetConfig


@dataclass(frozen=True, slots=True)
class T4ModelConfig:
    outer_width: int = 96
    middle_width: int = 80
    core_width: int = 64
    outer_ffn: int = 128
    middle_ffn: int = 112
    head_dim: int = 16
    registers: int = 4
    output_actions: int = 24
    default_route_ids: tuple[int, ...] = ()
    activation_checkpointing: bool = False

    def __post_init__(self) -> None:
        if any(width % self.head_dim for width in (self.outer_width, self.middle_width)):
            raise ValueError("outer and middle widths must use complete tensor-core heads")
        if self.core_width != 64 or self.registers != 4:
            raise ValueError("the T4 core contract is four width-64 registers")


class CausalGQASwiGLUBlock(nn.Module):
    def __init__(self, width: int, ffn_width: int, head_dim: int) -> None:
        super().__init__()
        self.width = width
        self.head_dim = head_dim
        self.q_heads = width // head_dim
        self.norm_a = nn.RMSNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, head_dim, bias=False)
        self.v = nn.Linear(width, head_dim, bias=False)
        self.o = nn.Linear(width, width, bias=False)
        self.norm_m = nn.RMSNorm(width)
        self.gate = nn.Linear(width, ffn_width, bias=False)
        self.up = nn.Linear(width, ffn_width, bias=False)
        self.down = nn.Linear(ffn_width, width, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = hidden.shape
        normalized = self.norm_a(hidden)
        q = self.q(normalized).view(batch, tokens, self.q_heads, self.head_dim).transpose(1, 2)
        k = self.k(normalized).view(batch, tokens, 1, self.head_dim).transpose(1, 2).expand(-1, self.q_heads, -1, -1)
        v = self.v(normalized).view(batch, tokens, 1, self.head_dim).transpose(1, 2).expand(-1, self.q_heads, -1, -1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.ones(tokens, tokens, dtype=torch.bool, device=hidden.device).triu(1)
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        attended = torch.matmul(scores.softmax(dim=-1), v)
        hidden = hidden + self.o(attended.transpose(1, 2).reshape(batch, tokens, self.width))
        normalized = self.norm_m(hidden)
        return hidden + self.down(F.silu(self.gate(normalized)) * self.up(normalized))


class T4CacheLoopModel(nn.Module):
    def __init__(self, config: T4ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tokenizer = Cube4PieceTokenizer()
        self.local_value_embedding = nn.Embedding(18, config.outer_width)
        self.piece_projection = nn.Linear(3 * config.outer_width, config.outer_width, bias=False)
        self.piece_position_embedding = nn.Embedding(56, config.outer_width)
        self.piece_type_embedding = nn.Embedding(3, config.outer_width)
        self.input_norm = nn.RMSNorm(config.outer_width)
        self.entry_outer = nn.ModuleList(
            CausalGQASwiGLUBlock(config.outer_width, config.outer_ffn, config.head_dim) for _ in range(4)
        )
        self.down_outer_middle = nn.Linear(config.outer_width, config.middle_width, bias=False)
        self.entry_middle = nn.ModuleList(
            CausalGQASwiGLUBlock(config.middle_width, config.middle_ffn, config.head_dim) for _ in range(2)
        )
        self.down_middle_core = nn.Linear(config.middle_width, config.core_width, bias=False)
        self.core = RecurrentChainSupernet(SupernetConfig())
        self.up_core_middle = nn.Linear(config.core_width, config.middle_width, bias=False)
        self.middle_skip_logit = nn.Parameter(torch.tensor(0.0))
        self.exit_middle = nn.ModuleList(
            CausalGQASwiGLUBlock(config.middle_width, config.middle_ffn, config.head_dim) for _ in range(2)
        )
        self.up_middle_outer = nn.Linear(config.middle_width, config.outer_width, bias=False)
        self.outer_skip_logit = nn.Parameter(torch.tensor(0.0))
        self.exit_outer = nn.ModuleList(
            CausalGQASwiGLUBlock(config.outer_width, config.outer_ffn, config.head_dim) for _ in range(4)
        )
        self.final_norm = nn.RMSNorm(config.outer_width)
        self.output = nn.Linear(config.outer_width, config.output_actions, bias=False)
        self.register_buffer("local_offsets", torch.arange(3) * 6, persistent=False)
        self.register_buffer("piece_indices", torch.arange(56), persistent=False)
        self.register_buffer("piece_positions", self.tokenizer.positions.flatten().clone(), persistent=False)
        self.register_buffer("piece_mask", self.tokenizer.mask.clone(), persistent=False)
        self.register_buffer("piece_types", self.tokenizer.types.clone(), persistent=False)

    @staticmethod
    def _rescale(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        reference_rms = reference.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        value_rms = value.square().mean(-1, keepdim=True).add(1e-6).sqrt()
        return value * (reference_rms / value_rms).to(value.dtype)

    def _block(self, block: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
        if self.config.activation_checkpointing and self.training:
            return checkpoint(block, hidden, use_reentrant=False)
        return block(hidden)

    def _stem(self, states: torch.Tensor, *, validate_states: bool = True) -> torch.Tensor:
        if validate_states:
            states = self.tokenizer._validate(states)
        elif states.ndim != 2 or states.shape[1] != 96 or states.dtype != torch.long:
            raise ValueError("hot-path Cube4 states must be int64 [batch, 96]")
        colours = states.index_select(1, self.piece_positions).reshape(states.shape[0], 56, 3)
        colours = colours.masked_fill(~self.piece_mask.unsqueeze(0), 0)
        ids = colours + self.local_offsets.view(1, 1, 3)
        local = self.local_value_embedding(ids)
        local = local * self.piece_mask.view(1, 56, 3, 1)
        pieces = self.piece_projection(local.reshape(states.shape[0], 56, -1))
        pieces = pieces + self.piece_position_embedding(self.piece_indices).unsqueeze(0)
        pieces = pieces + self.piece_type_embedding(self.piece_types).unsqueeze(0)
        # Fixed, allocation-free 56 -> 4 reduction; every register owns 14 pieces.
        return self.input_norm(pieces.reshape(states.shape[0], 4, 14, -1).mean(dim=2))

    def forward(
        self,
        states: torch.Tensor,
        route_ids: tuple[int, ...] | None = None,
        *,
        return_anchors: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden = self._stem(states)
        for block in self.entry_outer:
            hidden = self._block(block, hidden)
        outer_skip = hidden
        anchors = {"outer_entry": hidden}
        hidden = self.down_outer_middle(hidden)
        for block in self.entry_middle:
            hidden = self._block(block, hidden)
        middle_skip = hidden
        anchors["middle_entry"] = hidden
        hidden = self.down_middle_core(hidden)
        hidden = self.core.forward_base(hidden)
        anchors["core_base"] = hidden
        hidden = self.core.forward_routes(
            hidden, self.config.default_route_ids if route_ids is None else route_ids
        )
        anchors["core_chain"] = hidden
        hidden = self.up_core_middle(hidden)
        hidden = self._rescale(hidden + torch.sigmoid(self.middle_skip_logit) * middle_skip, middle_skip)
        for block in self.exit_middle:
            hidden = self._block(block, hidden)
        anchors["middle_exit"] = hidden
        hidden = self.up_middle_outer(hidden)
        hidden = self._rescale(hidden + torch.sigmoid(self.outer_skip_logit) * outer_skip, outer_skip)
        for block in self.exit_outer:
            hidden = self._block(block, hidden)
        anchors["outer_exit"] = hidden
        costs = self.output(self.final_norm(hidden).mean(dim=1))
        return (costs, anchors) if return_anchors else costs

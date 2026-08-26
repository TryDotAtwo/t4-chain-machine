from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .cube4_tokenizer import Cube4PieceTokenizer


@dataclass(frozen=True, slots=True)
class TeacherConfig:
    width: int = 256
    heads: int = 8
    layers: int = 4
    ffn_width: int = 1024
    output_actions: int = 24


class TeacherBlock(nn.Module):
    def __init__(self, config: TeacherConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.width)
        self.attn = nn.MultiheadAttention(config.width, config.heads, batch_first=True)
        self.dropout = nn.Dropout(0.0)
        self.norm2 = nn.LayerNorm(config.width)
        self.ff = nn.Sequential(
            nn.Linear(config.width, config.ffn_width),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(config.ffn_width, config.width),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(hidden)
        attended, _ = self.attn(normalized, normalized, normalized, need_weights=False)
        hidden = hidden + self.dropout(attended)
        return hidden + self.dropout(self.ff(self.norm2(hidden)))


class Cube4TransformerTeacher(nn.Module):
    """Exact published Cube4 PieceTransformer topology used as frozen teacher."""

    def __init__(self, config: TeacherConfig) -> None:
        super().__init__()
        self.config = config
        self.tokenizer = Cube4PieceTokenizer()
        self.local_value_embedding = nn.Embedding(18, config.width)
        self.piece_projection = nn.Linear(3 * config.width, config.width)
        self.piece_position_embedding = nn.Embedding(56, config.width)
        self.piece_type_embedding = nn.Embedding(3, config.width)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.width))
        self.input_norm = nn.LayerNorm(config.width)
        self.dropout = nn.Dropout(0.0)
        self.blocks = nn.ModuleList(TeacherBlock(config) for _ in range(config.layers))
        self.output_norm = nn.LayerNorm(config.width)
        self.output_layer = nn.Linear(config.width, config.output_actions)
        self.register_buffer("local_offsets", torch.arange(3) * 6, persistent=False)
        self.register_buffer("piece_indices", torch.arange(56), persistent=False)
        self.checkpoint_sha256: str | None = None
        nn.init.normal_(self.cls_token, std=0.02)

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "Cube4TransformerTeacher":
        checkpoint = Path(path)
        model = cls(TeacherConfig())
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return model

    def freeze(self) -> "Cube4TransformerTeacher":
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        return self

    @staticmethod
    def _four_register_anchor(hidden: torch.Tensor) -> torch.Tensor:
        return hidden[:, 1:].reshape(hidden.shape[0], 4, 14, hidden.shape[-1]).mean(dim=2)

    def forward(
        self,
        states: torch.Tensor,
        *,
        return_anchors: bool = False,
        validate_states: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        encoded = (
            self.tokenizer.encode(states)
            if validate_states
            else self.tokenizer.encode_unchecked(states)
        )
        ids = encoded.colours + self.local_offsets.view(1, 1, 3)
        local = self.local_value_embedding(ids) * encoded.mask.view(1, 56, 3, 1)
        hidden = self.piece_projection(local.reshape(states.shape[0], 56, -1))
        hidden = hidden + self.piece_position_embedding(self.piece_indices).unsqueeze(0)
        hidden = hidden + self.piece_type_embedding(encoded.types).unsqueeze(0)
        hidden = torch.cat((self.cls_token.expand(states.shape[0], -1, -1), hidden), dim=1)
        hidden = self.dropout(self.input_norm(hidden))
        states_by_block = []
        for block in self.blocks:
            hidden = block(hidden)
            states_by_block.append(self._four_register_anchor(hidden))
        anchors = {
            "outer_entry": states_by_block[0],
            "middle_entry": states_by_block[1],
            "core_base": states_by_block[2],
            "core_chain": states_by_block[2],
            "middle_exit": states_by_block[3],
            "outer_exit": states_by_block[3],
        }
        costs = self.output_layer(self.output_norm(hidden[:, 0]))
        return (costs, anchors) if return_anchors else costs

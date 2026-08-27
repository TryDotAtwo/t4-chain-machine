from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


CUBE4_POSITIONS = torch.tensor(
    [
        [0, 51, 64], [3, 35, 48], [12, 16, 67], [15, 19, 32],
        [28, 79, 80], [31, 44, 83], [47, 60, 95], [63, 76, 92],
        [1, 50, 0], [2, 49, 0], [4, 65, 0], [7, 34, 0],
        [8, 66, 0], [11, 33, 0], [13, 17, 0], [14, 18, 0],
        [20, 71, 0], [23, 36, 0], [24, 75, 0], [27, 40, 0],
        [29, 81, 0], [30, 82, 0], [39, 52, 0], [43, 56, 0],
        [45, 87, 0], [46, 91, 0], [55, 68, 0], [59, 72, 0],
        [61, 94, 0], [62, 93, 0], [77, 88, 0], [78, 84, 0],
        *[[face * 16 + offset, 0, 0] for face in range(6) for offset in (5, 6, 9, 10)],
    ],
    dtype=torch.int64,
)
CUBE4_MASK = torch.cat(
    (
        torch.ones((8, 3), dtype=torch.bool),
        torch.tensor([True, True, False]).expand(24, 3),
        torch.tensor([True, False, False]).expand(24, 3),
    )
)
CUBE4_TYPES = torch.cat(
    (
        torch.zeros(8, dtype=torch.int64),
        torch.ones(24, dtype=torch.int64),
        torch.full((24,), 2, dtype=torch.int64),
    )
)


@dataclass(frozen=True, slots=True)
class EncodedCube4:
    colours: torch.Tensor
    mask: torch.Tensor
    types: torch.Tensor


class Cube4PieceTokenizer(nn.Module):
    """Reversible 96-facelet to 56-piece tokenizer matching CayleyPy's layout."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("positions", CUBE4_POSITIONS.clone(), persistent=False)
        self.register_buffer("mask", CUBE4_MASK.clone(), persistent=False)
        self.register_buffer("types", CUBE4_TYPES.clone(), persistent=False)

    @staticmethod
    def _validate(states: torch.Tensor) -> torch.Tensor:
        if states.ndim != 2 or states.shape[1] != 96:
            raise ValueError("Cube4 states must have shape [batch, 96]")
        if states.dtype not in (torch.int32, torch.int64):
            raise ValueError("Cube4 states must use an integer dtype")
        if states.numel() and (int(states.min()) < 0 or int(states.max()) > 5):
            raise ValueError("Cube4 colours must be in [0, 5]")
        return states.long()

    def encode(self, states: torch.Tensor) -> EncodedCube4:
        states = self._validate(states)
        return self.encode_unchecked(states)

    def encode_unchecked(self, states: torch.Tensor) -> EncodedCube4:
        """Graph-safe hot path; callers must validate the colour range once at ingress."""
        if states.ndim != 2 or states.shape[1] != 96 or states.dtype not in (torch.int32, torch.int64):
            raise ValueError("unchecked Cube4 states still require integer [batch, 96]")
        states = states.long()
        positions = self.positions.to(states.device)
        colours = states.index_select(1, positions.flatten()).reshape(states.shape[0], 56, 3)
        colours = colours.masked_fill(~self.mask.to(states.device).unsqueeze(0), 0)
        return EncodedCube4(colours, self.mask.to(states.device), self.types.to(states.device))

    def decode(self, encoded: EncodedCube4) -> torch.Tensor:
        if encoded.colours.ndim != 3 or tuple(encoded.colours.shape[1:]) != (56, 3):
            raise ValueError("encoded Cube4 colours must have shape [batch, 56, 3]")
        batch = encoded.colours.shape[0]
        output = torch.empty((batch, 96), dtype=encoded.colours.dtype, device=encoded.colours.device)
        positions = self.positions.to(encoded.colours.device)
        mask = self.mask.to(encoded.colours.device)
        output[:, positions[mask]] = encoded.colours[:, mask]
        return output

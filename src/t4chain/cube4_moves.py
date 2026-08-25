from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True, slots=True)
class Cube4Moves:
    permutations: torch.Tensor
    names: tuple[str, ...]

    @classmethod
    def from_json(cls, path: str | Path) -> "Cube4Moves":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        permutations = torch.tensor(payload["moves"], dtype=torch.int64)
        names = tuple(payload["move_names"])
        if permutations.shape != (24, 96) or len(names) != 24:
            raise ValueError("Cube4 p002 generator must contain 24 permutations of 96 facelets")
        expected = torch.arange(96).expand(24, -1)
        if not torch.equal(permutations.sort(dim=1).values, expected):
            raise ValueError("generator contains a non-permutation action")
        return cls(permutations, names)

    def to(self, device: torch.device | str) -> "Cube4Moves":
        return Cube4Moves(self.permutations.to(device), self.names)

    def apply(self, states: torch.Tensor, action: int) -> torch.Tensor:
        if states.ndim != 2 or states.shape[1] != 96:
            raise ValueError("states must have shape [batch, 96]")
        if not 0 <= action < 24:
            raise ValueError("action must be in [0, 23]")
        return states.index_select(1, self.permutations[action].to(states.device))

    def children(self, states: torch.Tensor) -> torch.Tensor:
        if states.ndim != 2 or states.shape[1] != 96:
            raise ValueError("states must have shape [batch, 96]")
        return states[:, self.permutations.to(states.device)]

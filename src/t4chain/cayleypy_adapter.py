from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from .cube4_moves import Cube4Moves


@dataclass(frozen=True, slots=True)
class BeamSolveResult:
    solved: bool
    actions: tuple[int, ...]
    expanded_parents: int


class NativeCube4Evaluator:
    """CayleyPy-style 24-child cost callback backed by a fixed-batch runner."""

    def __init__(self, runner: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.runner = runner

    @torch.inference_mode()
    def score_children(self, states: torch.Tensor) -> torch.Tensor:
        costs = self.runner(states)
        if costs.shape != (states.shape[0], 24):
            raise ValueError("Cube4 evaluator must return [parents, 24] costs")
        return costs.float()


@torch.inference_mode()
def beam_search_solve(
    initial: torch.Tensor,
    goal: torch.Tensor,
    moves: Cube4Moves,
    evaluator: NativeCube4Evaluator,
    *,
    beam_width: int,
    max_depth: int,
) -> BeamSolveResult:
    """Minimal GPU beam contract used to verify native evaluator/CayleyPy wiring."""
    if initial.shape != (1, 96) or goal.shape != (1, 96):
        raise ValueError("initial and goal must have shape [1, 96]")
    frontier = initial
    paths: list[tuple[int, ...]] = [()]
    expanded = 0
    if torch.equal(initial, goal):
        return BeamSolveResult(True, (), 0)
    for _ in range(max_depth):
        costs = evaluator.score_children(frontier)
        children = moves.children(frontier).reshape(-1, 96)
        expanded += frontier.shape[0]
        flat_costs = costs.reshape(-1)
        keep = min(beam_width, children.shape[0])
        indices = torch.topk(flat_costs, keep, largest=False, sorted=True).indices
        frontier = children.index_select(0, indices)
        parent_ids = torch.div(indices, 24, rounding_mode="floor").tolist()
        actions = torch.remainder(indices, 24).tolist()
        paths = [paths[parent] + (action,) for parent, action in zip(parent_ids, actions)]
        matches = torch.all(frontier == goal, dim=1).nonzero(as_tuple=False)
        if matches.numel():
            return BeamSolveResult(True, paths[int(matches[0, 0])], expanded)
    return BeamSolveResult(False, (), expanded)


def replay_actions(initial: torch.Tensor, moves: Cube4Moves, actions: tuple[int, ...]) -> torch.Tensor:
    state = initial
    for action in actions:
        state = moves.apply(state, action)
    return state

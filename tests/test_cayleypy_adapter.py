import torch

from t4chain.cayleypy_adapter import (
    NativeCube4Evaluator,
    beam_search_solve,
    replay_actions,
)
from t4chain.cube4_moves import Cube4Moves


def test_beam_adapter_finds_and_replays_one_move_solution() -> None:
    permutations = torch.arange(96).repeat(24, 1)
    permutations[0, 0], permutations[0, 1] = permutations[0, 1].clone(), permutations[0, 0].clone()
    moves = Cube4Moves(permutations, tuple(f"m{index}" for index in range(24)))
    goal = torch.arange(96).remainder(6).unsqueeze(0)
    initial = moves.apply(goal, 0)
    evaluator = NativeCube4Evaluator(lambda states: torch.zeros(states.shape[0], 24))

    result = beam_search_solve(initial, goal, moves, evaluator, beam_width=24, max_depth=1)

    assert result.solved
    assert result.actions == (0,)
    assert torch.equal(replay_actions(initial, moves, result.actions), goal)


def test_evaluator_rejects_non_24_head() -> None:
    evaluator = NativeCube4Evaluator(lambda states: torch.zeros(states.shape[0], 3))
    try:
        evaluator.score_children(torch.zeros(2, 96, dtype=torch.long))
    except ValueError as error:
        assert "[parents, 24]" in str(error)
    else:
        raise AssertionError("invalid output head was accepted")

import torch

from scripts.benchmark_beam_2xt4 import advance_beam
from t4chain.cube4_moves import Cube4Moves


def test_advance_beam_selects_lowest_cost_children_and_tracks_actions() -> None:
    permutations = torch.arange(96).repeat(24, 1)
    permutations[0, 0], permutations[0, 1] = 1, 0
    permutations[1, 1], permutations[1, 2] = 2, 1
    moves = Cube4Moves(permutations, tuple(f"m{i}" for i in range(24)))
    frontier = torch.arange(96).remainder(6).unsqueeze(0)
    costs = torch.arange(24, dtype=torch.float32).flip(0).unsqueeze(0)

    next_frontier, parents, actions = advance_beam(frontier, costs, moves, beam_width=2)

    assert actions.tolist() == [23, 22]
    assert parents.tolist() == [0, 0]
    assert torch.equal(next_frontier[0], moves.apply(frontier, 23)[0])


def test_advance_beam_rejects_wrong_cost_shape() -> None:
    moves = Cube4Moves(torch.arange(96).repeat(24, 1), tuple(f"m{i}" for i in range(24)))
    frontier = torch.zeros(3, 96, dtype=torch.long)

    try:
        advance_beam(frontier, torch.zeros(3, 23), moves, beam_width=4)
    except ValueError as error:
        assert "[parents, 24]" in str(error)
    else:
        raise AssertionError("invalid evaluator output was accepted")

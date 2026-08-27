import torch

from scripts.evaluate_quality_2xt4 import build_scramble, summarize_records
from t4chain.cube4_moves import Cube4Moves


def _moves() -> Cube4Moves:
    permutations = torch.arange(96).repeat(24, 1)
    for action in range(24):
        first = action % 48
        second = first + 48
        permutations[action, first], permutations[action, second] = second, first
    return Cube4Moves(permutations, tuple(f"m{i}" for i in range(24)))


def test_build_scramble_is_seeded_replayable_and_avoids_immediate_inverse() -> None:
    moves = _moves()
    solved = torch.arange(96).remainder(6).unsqueeze(0)

    state_a, actions_a = build_scramble(solved, moves, depth=12, seed=91)
    state_b, actions_b = build_scramble(solved, moves, depth=12, seed=91)

    assert actions_a == actions_b
    assert torch.equal(state_a, state_b)
    assert all(current != (previous ^ 1) for previous, current in zip(actions_a, actions_a[1:]))


def test_summarize_records_reports_solve_rate_only_from_replay_valid_solutions() -> None:
    records = [
        {"model": "chain", "scramble_depth": 10, "solved": True, "replay_valid": True, "wall_s": 1.0, "expanded_parents": 100},
        {"model": "chain", "scramble_depth": 10, "solved": True, "replay_valid": False, "wall_s": 2.0, "expanded_parents": 200},
        {"model": "teacher", "scramble_depth": 10, "solved": True, "replay_valid": True, "wall_s": 4.0, "expanded_parents": 400},
    ]

    summary = summarize_records(records)

    assert summary["chain"]["attempts"] == 2
    assert summary["chain"]["replay_valid_solves"] == 1
    assert summary["chain"]["solve_rate"] == 0.5
    assert summary["teacher"]["mean_wall_s"] == 4.0

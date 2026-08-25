import torch

from t4chain.cube4_moves import Cube4Moves


def test_p002_has_exact_24_actions_and_inverse_pairs() -> None:
    moves = Cube4Moves.from_json("_teacher_dataset/generators/p002.json")
    assert moves.names == (
        "f0", "-f0", "f1", "-f1", "f2", "-f2", "f3", "-f3",
        "r0", "-r0", "r1", "-r1", "r2", "-r2", "r3", "-r3",
        "d0", "-d0", "d1", "-d1", "d2", "-d2", "d3", "-d3",
    )
    state = torch.arange(96).unsqueeze(0)
    for action in range(0, 24, 2):
        restored = moves.apply(moves.apply(state, action), action + 1)
        assert torch.equal(restored, state)


def test_batched_children_are_parent_major_24_actions() -> None:
    moves = Cube4Moves.from_json("_teacher_dataset/generators/p002.json")
    states = torch.stack((torch.arange(96), torch.arange(96) + 100))
    children = moves.children(states)
    assert children.shape == (2, 24, 96)
    assert torch.equal(children[:, 7], moves.apply(states, 7))

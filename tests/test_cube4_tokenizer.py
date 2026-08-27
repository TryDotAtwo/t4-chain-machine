import torch

from t4chain.cube4_tokenizer import Cube4PieceTokenizer


def test_piece_tokenizer_exact_layout_and_roundtrip() -> None:
    tokenizer = Cube4PieceTokenizer()
    states = torch.stack((torch.arange(96) % 6, torch.arange(95, -1, -1) % 6))
    encoded = tokenizer.encode(states)
    assert encoded.colours.shape == (2, 56, 3)
    assert encoded.mask.shape == (56, 3)
    assert encoded.types.bincount().tolist() == [8, 24, 24]
    assert torch.equal(tokenizer.decode(encoded), states)


def test_every_facelet_has_exactly_one_real_token_slot() -> None:
    tokenizer = Cube4PieceTokenizer()
    used = tokenizer.positions[tokenizer.mask]
    assert used.numel() == 96
    assert torch.equal(used.sort().values, torch.arange(96))


def test_piece_tokenizer_rejects_invalid_states() -> None:
    tokenizer = Cube4PieceTokenizer()
    for state in (
        torch.zeros(2, 95, dtype=torch.long),
        torch.zeros(2, 96),
        torch.full((2, 96), 6, dtype=torch.long),
    ):
        try:
            tokenizer.encode(state)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid state was accepted")


def test_unchecked_tokenizer_matches_validated_path() -> None:
    tokenizer = Cube4PieceTokenizer()
    states = (torch.arange(192) % 6).reshape(2, 96)
    assert torch.equal(tokenizer.encode(states).colours, tokenizer.encode_unchecked(states).colours)


def test_tokenizer_tables_are_nonpersistent_module_buffers() -> None:
    tokenizer = Cube4PieceTokenizer()

    assert set(dict(tokenizer.named_buffers())) == {"positions", "mask", "types"}
    assert tokenizer.state_dict() == {}

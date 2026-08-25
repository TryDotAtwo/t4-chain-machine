import torch

from t4chain.config import ChainConfig
from t4chain.model import T4ChainModel
from t4chain.program import ProgramBank, decode_opcode
from t4chain.training import (
    ablate_program,
    chain_loss,
    depth_bucket_for_step,
    mutate_program,
    score_program,
    select_best_program,
)


def small_bank() -> ProgramBank:
    return ProgramBank.identity(
        ChainConfig(program_buckets=3, program_length=6, attention_primitives=4, ffn_primitives=5)
    )


def test_chain_loss_is_zero_for_exact_costs() -> None:
    costs = torch.tensor([[3.0, 1.0, 2.0]])
    loss, metrics = chain_loss(costs, costs, ranking_weight=0.25)
    assert loss.item() == 0.0
    assert metrics == {"regression": 0.0, "ranking": 0.0}


def test_ranking_loss_penalizes_reversed_order() -> None:
    target = torch.tensor([[0.0, 1.0, 2.0]])
    correct, _ = chain_loss(target, target, ranking_weight=1.0)
    reversed_loss, metrics = chain_loss(target.flip(1), target, ranking_weight=1.0)
    assert reversed_loss > correct
    assert metrics["ranking"] > 0


def test_depth_schedule_is_seeded_balanced_and_rank_independent() -> None:
    sequence = [depth_bucket_for_step(step, 4, seed=19) for step in range(8)]
    assert sorted(sequence[:4]) == [0, 1, 2, 3]
    assert sequence[:4] == sequence[4:]
    assert sequence == [depth_bucket_for_step(step, 4, seed=19) for step in range(8)]


def test_ablations_are_deterministic_and_preserve_encodable_fields() -> None:
    bank = small_bank()
    for mode in ("shuffled", "reversed", "cyclic", "random_attention", "random_ffn"):
        first = ablate_program(bank, mode, seed=5)
        second = ablate_program(bank, mode, seed=5)
        assert first.to_bytes() == second.to_bytes()
        assert first.to_bytes() != bank.to_bytes()
        for byte in first.to_bytes():
            attention, ffn, scale = decode_opcode(byte)
            assert attention < bank.config.attention_primitives
            assert ffn < bank.config.ffn_primitives
            assert scale in (0.5, 1.0)


def test_mutation_changes_exact_number_of_instructions() -> None:
    bank = small_bank()
    mutated = mutate_program(bank, mutations=4, seed=11)
    changed = sum(a != b for a, b in zip(bank.to_bytes(), mutated.to_bytes()))
    assert changed == 4


def test_fixed_weight_selection_uses_score_without_mutating_candidates() -> None:
    bank = small_bank()
    candidates = [mutate_program(bank, mutations=i, seed=20 + i) for i in (1, 2, 3)]
    snapshots = [candidate.to_bytes() for candidate in candidates]
    target = snapshots[1]
    selected, scores = select_best_program(
        bank,
        candidates,
        lambda candidate: float(sum(a != b for a, b in zip(candidate.to_bytes(), target))),
    )
    assert selected.to_bytes() == target
    assert scores[1] == 0.0
    assert [candidate.to_bytes() for candidate in candidates] == snapshots


def test_program_scoring_freezes_weights_and_restores_route() -> None:
    config = ChainConfig(program_buckets=2, program_length=1, attention_primitives=2, ffn_primitives=2)
    original = ProgramBank.identity(config)
    candidate = mutate_program(original, mutations=1, seed=4)
    model = T4ChainModel(config, original).train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    batches = [(torch.randint(0, 6, (2, 96)), torch.zeros(2, 24), 0)]
    score = score_program(model, candidate, batches)
    assert score >= 0
    assert model.training is True
    assert model.programs.to_bytes() == original.to_bytes()
    assert all(torch.equal(old, new) for old, new in zip(before, model.parameters()))
    assert all(parameter.grad is None for parameter in model.parameters())

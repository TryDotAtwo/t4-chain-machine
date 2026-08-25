import hashlib

import torch

from t4chain.distillation import (
    ChainCurriculum,
    DistillationObjective,
    TeacherArtifact,
    mine_hard_states,
)


def test_teacher_artifact_hashes_are_immutable_and_verified(tmp_path) -> None:
    checkpoint = tmp_path / "teacher.pt"
    checkpoint.write_bytes(b"teacher-weights")
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"cube4-layout-v1")
    artifact = TeacherArtifact.from_files(checkpoint, tokenizer)
    assert artifact.checkpoint_sha256 == hashlib.sha256(b"teacher-weights").hexdigest()
    assert artifact.verify()
    checkpoint.write_bytes(b"changed")
    assert not artifact.verify()


def test_distillation_combines_score_listwise_and_zone_anchor_losses() -> None:
    objective = DistillationObjective(
        teacher_widths={"outer_entry": 12, "core_chain": 10},
        student_widths={"outer_entry": 8, "core_chain": 6},
    )
    student_costs = torch.randn(3, 24, requires_grad=True)
    teacher_costs = torch.randn(3, 24)
    student_anchors = {"outer_entry": torch.randn(3, 4, 8), "core_chain": torch.randn(3, 4, 6)}
    teacher_anchors = {"outer_entry": torch.randn(3, 4, 12), "core_chain": torch.randn(3, 4, 10)}
    loss, metrics = objective(student_costs, teacher_costs, student_anchors, teacher_anchors)
    loss.backward()
    assert set(metrics) == {"score", "listwise", "anchors", "total"}
    assert student_costs.grad is not None
    assert all(parameter.grad is not None for parameter in objective.projectors.parameters())


def test_curriculum_exposes_literal_training_and_pruning_phases() -> None:
    curriculum = ChainCurriculum((2, 2, 2, 2, 2, 2, 2, 2))
    assert [curriculum.phase_for_epoch(epoch).name for epoch in range(16)] == [
        "BASE", "BASE", "ROUTES_L2", "ROUTES_L2", "ROUTES_L3", "ROUTES_L3",
        "ROUTES_L4", "ROUTES_L4", "STABILIZE", "STABILIZE", "PRUNE", "PRUNE",
        "RECOVERY", "RECOVERY", "MXFP4_QAT", "MXFP4_QAT",
    ]
    assert curriculum.allowed_route_lengths(3) == (2,)
    assert curriculum.allowed_route_lengths(5) == (2, 3)
    assert curriculum.allowed_route_lengths(7) == (2, 3, 4)


def test_hard_state_mining_selects_largest_teacher_disagreement() -> None:
    states = torch.arange(5 * 96).reshape(5, 96)
    student = torch.zeros(5, 24)
    teacher = torch.zeros(5, 24)
    teacher[1] = 2
    teacher[4] = 5
    selected = mine_hard_states(states, student, teacher, count=2)
    assert torch.equal(selected, states[torch.tensor([4, 1])])

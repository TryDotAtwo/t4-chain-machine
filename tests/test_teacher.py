import torch

from t4chain.teacher import Cube4TransformerTeacher, TeacherConfig


def test_teacher_matches_published_topology_and_freezes() -> None:
    teacher = Cube4TransformerTeacher(TeacherConfig())
    assert len(teacher.blocks) == 4
    assert teacher.config.width == 256
    teacher.freeze()
    assert not teacher.training
    assert all(not parameter.requires_grad for parameter in teacher.parameters())


def test_teacher_outputs_costs_and_six_post_residual_anchor_zones() -> None:
    teacher = Cube4TransformerTeacher(TeacherConfig()).eval()
    costs, anchors = teacher(torch.randint(0, 6, (2, 96)), return_anchors=True)
    assert costs.shape == (2, 24)
    assert set(anchors) == {"outer_entry", "middle_entry", "core_base", "core_chain", "middle_exit", "outer_exit"}
    assert all(value.shape == (2, 4, 256) for value in anchors.values())


def test_published_checkpoint_loads_strictly() -> None:
    path = "_teacher_dataset/model/model.pth"
    teacher = Cube4TransformerTeacher.from_checkpoint(path)
    assert teacher.checkpoint_sha256 == "58af301a4f2b77d503b6e12d450589c64c076624d3e1ff291128c23663ad3164"


def test_teacher_unchecked_forward_uses_graph_safe_tokenizer_path() -> None:
    teacher = Cube4TransformerTeacher(TeacherConfig()).eval()
    states = torch.arange(96).remainder(6).unsqueeze(0)
    teacher.tokenizer.encode = lambda _states: (_ for _ in ()).throw(AssertionError("validated path used"))

    costs = teacher(states, validate_states=False)

    assert costs.shape == (1, 24)

import torch

from t4chain.full_model import T4CacheLoopModel, T4ModelConfig


def test_full_model_has_literal_multizone_topology() -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    assert len(model.entry_outer) == 4
    assert len(model.exit_outer) == 4
    assert len(model.entry_middle) == 2
    assert len(model.exit_middle) == 2
    assert len(model.core.cells) == 6
    assert len(model.core.routes) == 330


def test_full_model_cube4_cost_output_and_anchor_states() -> None:
    model = T4CacheLoopModel(T4ModelConfig(default_route_ids=(0, 1)))
    costs, anchors = model(torch.randint(0, 6, (3, 96)), return_anchors=True)
    assert costs.shape == (3, 24)
    assert set(anchors) == {"outer_entry", "middle_entry", "core_base", "core_chain", "middle_exit", "outer_exit"}
    assert anchors["outer_entry"].shape == (3, 4, 96)
    assert anchors["middle_entry"].shape == (3, 4, 80)
    assert anchors["core_chain"].shape == (3, 4, 64)


def test_t4_primary_model_fp16_checkpoint_fits_l2() -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert parameters < 2_000_000
    assert parameters * 2 < 4 * 1024 * 1024


def test_bottleneck_skip_gates_are_bounded_and_trainable() -> None:
    model = T4CacheLoopModel(T4ModelConfig(default_route_ids=()))
    state = torch.randint(0, 6, (2, 96))
    model(state).sum().backward()
    assert 0 < torch.sigmoid(model.middle_skip_logit).item() < 1
    assert 0 < torch.sigmoid(model.outer_skip_logit).item() < 1
    assert model.middle_skip_logit.grad is not None
    assert model.outer_skip_logit.grad is not None

import torch

from t4chain.full_model import T4CacheLoopModel, T4ModelConfig


def test_full_model_has_literal_multizone_topology() -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    assert len(model.entry_outer) == 2
    assert len(model.exit_outer) == 2
    assert len(model.entry_middle) == 1
    assert len(model.exit_middle) == 1
    assert len(model.core.cells) == 3
    assert len(model.core.routes) == 66


def test_zone_depth_and_recurrent_depth_are_hardware_tunable() -> None:
    config = T4ModelConfig(
        outer_blocks_per_side=1,
        middle_blocks_per_side=1,
        physical_cells=3,
        base_steps=2,
    )
    model = T4CacheLoopModel(config)
    assert len(model.entry_outer) == len(model.exit_outer) == 1
    assert len(model.entry_middle) == len(model.exit_middle) == 1
    assert len(model.core.cells) == 3
    assert model.core.base_attention_gates.shape == (3, 2)
    assert len(model.core.routes) == 66


def test_full_model_cube4_cost_output_and_anchor_states() -> None:
    model = T4CacheLoopModel(T4ModelConfig(default_route_ids=(0, 1)))
    costs, anchors = model(torch.randint(0, 6, (3, 96)), return_anchors=True)
    assert costs.shape == (3, 24)
    assert set(anchors) == {"outer_entry", "middle_entry", "core_base", "core_chain", "middle_exit", "outer_exit"}
    assert anchors["outer_entry"].shape == (3, 57, 384)
    assert anchors["middle_entry"].shape == (3, 57, 256)
    assert anchors["core_chain"].shape == (3, 57, 256)


def test_stem_preserves_all_piece_tokens_and_appends_terminal_cls() -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    states = torch.randint(0, 6, (2, 96))
    hidden = model._stem(states)
    assert hidden.shape == (2, 57, 384)
    assert torch.equal(hidden[0, -1], hidden[1, -1])


def test_t4_primary_model_is_10m_class_and_packed_core_fits_l2() -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert 10_000_000 <= parameters <= 12_000_000
    assert model.packed_core_weight_bytes() < 4 * 1024 * 1024


def test_bottleneck_skip_gates_are_bounded_and_trainable() -> None:
    model = T4CacheLoopModel(T4ModelConfig(default_route_ids=()))
    state = torch.randint(0, 6, (2, 96))
    model(state).sum().backward()
    assert 0 < torch.sigmoid(model.middle_skip_logit).item() < 1
    assert 0 < torch.sigmoid(model.outer_skip_logit).item() < 1
    assert model.middle_skip_logit.grad is not None
    assert model.outer_skip_logit.grad is not None

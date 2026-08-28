import torch

from t4chain.supernet import RecurrentChainSupernet, SupernetConfig


def test_supernet_has_literal_six_by_four_base_and_330_routes() -> None:
    model = RecurrentChainSupernet(SupernetConfig())
    assert len(model.cells) == 6
    assert model.base_attention_gates.shape == (6, 4)
    assert model.base_mlp_gates.shape == (6, 4)
    assert len(model.base_attention_norms) == 24
    assert len(model.base_mlp_norms) == 24
    assert len(model.routes) == 330
    assert sum(len(route.spec.cells) for route in model.routes) == 1170


def test_route_parameters_are_complete_and_near_zero_highway() -> None:
    model = RecurrentChainSupernet(SupernetConfig())
    route = model.routes[0]
    assert route.route_embedding.shape == (128,)
    assert route.position_embeddings.shape == (4, 128)
    assert route.local_transition_gates.shape == (4,)
    assert route.activity_logit.shape == ()
    assert torch.sigmoid(route.route_gate_logit).item() < 0.05


def test_base_core_and_sequential_routes_preserve_shape_and_gradients() -> None:
    torch.manual_seed(3)
    model = RecurrentChainSupernet(SupernetConfig())
    hidden = torch.randn(2, 57, 128, requires_grad=True)
    base = model.forward_base(hidden)
    routed = model.forward_routes(base, route_ids=(0, 1, 2))
    assert base.shape == routed.shape == hidden.shape
    assert not torch.allclose(base, routed)
    routed.sum().backward()
    assert hidden.grad is not None
    assert model.cells[0].q.weight.grad is not None
    assert model.routes[0].route_gate_logit.grad is not None
    assert model.routes[0].activity_logit.grad is not None


def test_route_order_is_non_commutative_on_same_evolving_state() -> None:
    torch.manual_seed(5)
    model = RecurrentChainSupernet(SupernetConfig())
    hidden = model.forward_base(torch.randn(1, 57, 128))
    forward = model.forward_routes(hidden, route_ids=(0, 23))
    reverse = model.forward_routes(hidden, route_ids=(23, 0))
    assert not torch.allclose(forward, reverse)


def test_static_pruned_schedule_uses_gate_activity_and_latency_budget() -> None:
    model = RecurrentChainSupernet(SupernetConfig())
    with torch.no_grad():
        for route in model.routes:
            route.route_gate_logit.fill_(-10)
            route.activity_logit.fill_(-10)
        for route_id in (4, 7, 9):
            model.routes[route_id].route_gate_logit.fill_(3 - route_id / 10)
            model.routes[route_id].activity_logit.fill_(3)
    schedule = model.compile_schedule(max_cell_calls=7, minimum_routes=1)
    assert schedule == (4, 7)
    assert sum(len(model.routes[index].spec.cells) for index in schedule) <= 7


def test_compiled_schedule_only_prunes_previous_survivors() -> None:
    model = RecurrentChainSupernet(SupernetConfig())
    first = model.compile_schedule(max_cell_calls=12)
    second = model.compile_schedule(max_cell_calls=6, candidate_route_ids=first)
    assert set(second).issubset(first)


def test_supernet_parameter_budget_is_below_two_million() -> None:
    model = RecurrentChainSupernet(SupernetConfig())
    assert sum(parameter.numel() for parameter in model.parameters()) < 2_000_000

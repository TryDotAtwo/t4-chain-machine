import torch

from t4chain.square_chain import SquareChainConfig
from t4chain.square_evaluator import SquareEvaluatorConfig, T4SquareChainEvaluator


def test_default_square_evaluator_is_compute_matched_to_teacher() -> None:
    config = SquareEvaluatorConfig()

    teacher_flops = 393_953_280
    assert 0.95 * teacher_flops <= config.flops_per_state <= teacher_flops
    assert config.core.flops_per_state / config.flops_per_state > 0.97


def test_default_square_evaluator_stays_in_requested_parameter_range() -> None:
    model = T4SquareChainEvaluator(SquareEvaluatorConfig())
    parameters = sum(parameter.numel() for parameter in model.parameters())

    assert 1_000_000 <= parameters <= 10_000_000
    assert model.core.config.fp16_parameter_bytes < 4 * 1024 * 1024


def test_square_evaluator_maps_cube_state_to_action_costs() -> None:
    config = SquareEvaluatorConfig(
        outer_width=32,
        outer_ffn=32,
        head_dim=16,
        core=SquareChainConfig(width=32, calls=2, registers=4),
    )
    model = T4SquareChainEvaluator(config)
    solved = torch.arange(6).repeat_interleave(16).unsqueeze(0)

    costs = model(solved)
    hot_costs = model(solved, validate_states=False)

    assert costs.shape == (1, 24)
    assert torch.equal(costs, hot_costs)
    assert torch.isfinite(costs).all()

import pytest
import torch

from t4chain.config import ChainConfig
from t4chain.model import T4ChainModel
from t4chain.program import ProgramBank, encode_opcode


def tiny_config(**overrides: int) -> ChainConfig:
    values = {
        "program_buckets": 2,
        "program_length": 3,
        "attention_primitives": 2,
        "ffn_primitives": 3,
    }
    values.update(overrides)
    return ChainConfig(**values)


def constant_bank(config: ChainConfig, attention: int, ffn: int) -> ProgramBank:
    opcode = encode_opcode(attention, ffn, 0.5)
    return ProgramBank(
        torch.full(
            (config.program_buckets, config.program_length), opcode, dtype=torch.uint8
        ),
        config,
    )


def test_reference_model_shape_and_finite_values() -> None:
    config = tiny_config()
    model = T4ChainModel(config, constant_bank(config, 0, 0))
    output = model(torch.randint(0, 6, (5, 96)), depth_bucket=1)
    assert output.shape == (5, 24)
    assert torch.isfinite(output).all()


def test_default_model_matches_exact_parameter_contract() -> None:
    config = ChainConfig()
    model = T4ChainModel(config, ProgramBank.identity(config))
    assert sum(parameter.numel() for parameter in model.parameters()) == 351_360
    assert model.parameter_bytes(torch.float16) == 702_720


def test_only_selected_primitives_receive_gradients() -> None:
    config = tiny_config()
    model = T4ChainModel(config, constant_bank(config, 1, 2))
    model(torch.randint(0, 6, (2, 96)), depth_bucket=0).sum().backward()
    assert model.attention[1].q.weight.grad is not None
    assert model.ffn[2].up.weight.grad is not None
    assert model.attention[0].q.weight.grad is None
    assert model.ffn[0].up.weight.grad is None


def test_tape_routing_changes_execution_deterministically() -> None:
    torch.manual_seed(7)
    config = tiny_config(program_length=1)
    state = torch.randint(0, 6, (2, 96))
    model_a = T4ChainModel(config, constant_bank(config, 0, 0))
    model_b = T4ChainModel(config, constant_bank(config, 1, 2))
    model_b.load_state_dict(model_a.state_dict())
    output_a = model_a(state, 0)
    output_b = model_b(state, 0)
    assert torch.equal(output_a, model_a(state, 0))
    assert not torch.allclose(output_a, output_b)


@pytest.mark.parametrize(
    "state,match",
    [
        (torch.zeros(2, 95, dtype=torch.long), "shape"),
        (torch.zeros(2, 96), "integer"),
        (torch.full((2, 96), 6, dtype=torch.long), "colours"),
    ],
)
def test_input_contract_validation(state: torch.Tensor, match: str) -> None:
    config = tiny_config(program_length=1)
    model = T4ChainModel(config, constant_bank(config, 0, 0))
    with pytest.raises(ValueError, match=match):
        model(state, 0)


def test_depth_bucket_validation() -> None:
    config = tiny_config(program_length=1)
    model = T4ChainModel(config, constant_bank(config, 0, 0))
    with pytest.raises(ValueError, match="depth bucket"):
        model(torch.zeros(1, 96, dtype=torch.long), 2)

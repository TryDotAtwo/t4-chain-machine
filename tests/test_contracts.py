import pytest
import torch

from t4chain.config import ChainConfig, T4Hardware
from t4chain.program import ProgramBank, decode_opcode, encode_opcode


@pytest.mark.parametrize("attention,ffn,scale", [(0, 0, 0.5), (7, 15, 1.0), (3, 9, 0.5)])
def test_opcode_round_trip(attention: int, ffn: int, scale: float) -> None:
    opcode = encode_opcode(attention, ffn, scale)
    assert 0 <= opcode <= 255
    assert decode_opcode(opcode) == (attention, ffn, scale)


@pytest.mark.parametrize(
    "args",
    [
        {"attention": 8, "ffn": 0, "scale": 0.5},
        {"attention": 0, "ffn": 16, "scale": 0.5},
        {"attention": 0, "ffn": 0, "scale": 0.75},
    ],
)
def test_opcode_rejects_unencodable_values(args: dict[str, float | int]) -> None:
    with pytest.raises(ValueError):
        encode_opcode(**args)


def test_primary_contract_exact_estimates() -> None:
    config = ChainConfig()
    assert config.program_bytes == 512
    assert config.analytical_parameter_count == 351_360
    assert config.flops_per_instruction_per_parent == 200_704
    assert config.flops_per_parent == 12_845_056


def test_primary_contract_is_t4_cache_shaped() -> None:
    report = ChainConfig().cache_report(T4Hardware())
    assert report["model_fp16_bytes"] < report["l2_bytes"]
    assert report["primitive_library_fp16_bytes"] == 576 * 1024
    assert report["selected_pair_fp16_bytes"] == 48 * 1024
    assert report["selected_half_cell_fp16_bytes"] == 24 * 1024
    assert report["selected_pair_fp16_bytes"] <= report["preferred_shared_bytes"]


def test_configuration_guards_opcode_and_tensor_core_geometry() -> None:
    with pytest.raises(ValueError, match="attention primitives"):
        ChainConfig(attention_primitives=9)
    with pytest.raises(ValueError, match="FFN primitives"):
        ChainConfig(ffn_primitives=17)
    with pytest.raises(ValueError, match="head dimensions"):
        ChainConfig(width=63)


def test_program_bank_has_exact_static_shape_and_payload() -> None:
    bank = ProgramBank.identity(ChainConfig())
    assert bank.tapes.shape == (8, 64)
    assert bank.tapes.dtype == torch.uint8
    assert len(bank.to_bytes()) == 512
    assert bank.opcode(0, 0) == (0, 0, 0.5)


def test_program_bank_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        ProgramBank(torch.zeros((7, 64), dtype=torch.uint8), ChainConfig())

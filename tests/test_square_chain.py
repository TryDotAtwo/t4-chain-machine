import torch

from t4chain.config import T4Hardware
from t4chain.square_chain import SquareChainConfig, SquareRecurrentChain


def test_square_chain_default_fp16_working_set_fits_t4_l2() -> None:
    config = SquareChainConfig()

    assert config.width == 1280
    assert config.calls == 29
    assert config.fp16_parameter_bytes <= T4Hardware().l2_bytes
    assert config.flops_per_state == 29 * 4 * 2 * 1280 * 1280


def test_square_chain_uses_one_dense_cell_and_call_specific_program_state() -> None:
    core = SquareRecurrentChain(SquareChainConfig(width=32, calls=3, registers=4))

    dense_matrices = [parameter for name, parameter in core.named_parameters() if parameter.ndim == 2 and name == "weight"]
    assert len(dense_matrices) == 1
    assert core.call_scales.shape == (3, 32)
    assert core.call_biases.shape == (3, 32)
    assert core.call_gates.shape == (3,)


def test_square_chain_preserves_shape_and_executes_requested_prefix() -> None:
    torch.manual_seed(7)
    core = SquareRecurrentChain(SquareChainConfig(width=32, calls=3, registers=4))
    hidden = torch.randn(2, 4, 32)

    one = core(hidden, calls=1)
    full = core(hidden)

    assert one.shape == hidden.shape
    assert full.shape == hidden.shape
    assert not torch.equal(one, full)


def test_square_chain_rejects_non_tensor_core_width_and_invalid_call_count() -> None:
    try:
        SquareChainConfig(width=30)
    except ValueError as error:
        assert "Tensor Core" in str(error)
    else:
        raise AssertionError("non-Tensor-Core width accepted")

    core = SquareRecurrentChain(SquareChainConfig(width=32, calls=3))
    with torch.no_grad():
        try:
            core(torch.zeros(1, 4, 32), calls=4)
        except ValueError as error:
            assert "call count" in str(error)
        else:
            raise AssertionError("excessive call count accepted")

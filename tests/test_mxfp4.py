import torch

from t4chain.mxfp4 import (
    E2M1_LEVELS,
    fake_quantize_mxfp4,
    pack_mxfp4,
    unpack_mxfp4,
)
from t4chain.supernet import PhysicalCell, SupernetConfig


def test_e2m1_codebook_is_exact() -> None:
    assert E2M1_LEVELS.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -6.0])
    packed = pack_mxfp4(values, block_size=32)
    restored = unpack_mxfp4(packed)
    torch.testing.assert_close(restored[: values.numel()], values, rtol=0, atol=0)


def test_mxfp4_uses_one_e8m0_scale_per_32_values_and_two_nibbles_per_byte() -> None:
    values = torch.linspace(-12, 12, 64)
    packed = pack_mxfp4(values)
    assert packed.values.dtype == torch.uint8
    assert packed.values.numel() == 32
    assert packed.scales_e8m0.dtype == torch.uint8
    assert packed.scales_e8m0.numel() == 2
    assert packed.original_shape == (64,)


def test_mxfp4_pack_is_deterministic_and_error_is_scale_bounded() -> None:
    torch.manual_seed(9)
    values = torch.randn(7, 96) * 2
    first = pack_mxfp4(values)
    second = pack_mxfp4(values)
    assert torch.equal(first.values, second.values)
    assert torch.equal(first.scales_e8m0, second.scales_e8m0)
    restored = unpack_mxfp4(first)
    block_scales = torch.pow(2.0, first.scales_e8m0.float() - 127).repeat_interleave(32)
    error = (restored.flatten() - values.flatten()).abs()
    assert torch.all(error <= block_scales[: error.numel()] + 1e-6)


def test_fake_quant_has_straight_through_gradient() -> None:
    weight = torch.randn(64, 96, requires_grad=True)
    quantized = fake_quantize_mxfp4(weight)
    assert not torch.equal(quantized, weight)
    quantized.sum().backward()
    assert torch.equal(weight.grad, torch.ones_like(weight))


def test_qat_is_applied_to_all_three_core_ffn_matrices() -> None:
    config = SupernetConfig(mxfp4_qat=True)
    cell = PhysicalCell(config)
    hidden = torch.randn(2, 57, 128)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(
            torch.nn.functional.linear(hidden, fake_quantize_mxfp4(cell.gate.weight))
        )
        * torch.nn.functional.linear(hidden, fake_quantize_mxfp4(cell.up.weight)),
        fake_quantize_mxfp4(cell.down.weight),
    )
    torch.testing.assert_close(cell.mlp(hidden), expected)

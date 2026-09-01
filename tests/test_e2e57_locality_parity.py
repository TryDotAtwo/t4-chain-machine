import ctypes
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "native" / "tests" / "parity_e2e57.py"
TILED = "t4chain_launch_e2e57_core_tiled_abi"
COMPACT = "t4chain_launch_e2e57_core_compact_abi"
COMPACT64 = "t4chain_launch_e2e57_core_compact64_abi"
BASELINE = "t4chain_launch_e2e57_half2_norm_abi"
PACKED = "t4chain_e2e57_launch_packed_gateup"
OUTPUT_NORM = "t4chain_e2e57_launch_output_norm"
DOWN_NEXT_NORM = "t4chain_e2e57_launch_down_next_norm"
DOWN_ROUTE_MIX = "t4chain_e2e57_launch_down_route_mix"
DOWN_ROUTE_MIX_NEXT_START = "t4chain_e2e57_launch_down_route_mix_next_start"
DOWN_ROUTE_MIX_NEXT_START_K16 = (
    "t4chain_e2e57_launch_down_route_mix_next_start_k16")
DOWN_FUSED_K16_256 = "t4chain_e2e57_launch_down_fused_k16_256"
QKV_N128 = "t4chain_e2e57_launch_qkv_n128"


@pytest.fixture(scope="module")
def parity():
    spec = importlib.util.spec_from_file_location("e2e57_locality_parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("symbol", [TILED, COMPACT, COMPACT64])
def test_locality_cli_accepts_nondivisible_parent_tail(parity, symbol):
    args = parity.parse_args([
        "source", "model.so", symbol, "result.json", "--parents", "5",
        "--tile-parents", "2", "--compare-native-symbol", BASELINE,
    ])
    assert args.parents == 5
    assert args.tile_parents == 2
    assert args.compare_native_symbol == BASELINE
    assert parity.locality_layout(args.parents, args.tile_parents) == {
        "tile_parents": 2, "tile_count": 3, "tail_parents": 1,
        "has_partial_tile": True,
    }


@pytest.mark.parametrize("symbol", [TILED, COMPACT, COMPACT64])
@pytest.mark.parametrize("tile_args", [[], ["--tile-parents", "0"], ["--tile-parents", "-2"]])
def test_locality_cli_requires_positive_tile(parity, symbol, tile_args):
    with pytest.raises(SystemExit) as error:
        parity.parse_args(["source", "model.so", symbol, *tile_args])
    assert error.value.code == 2


@pytest.mark.parametrize("parents", ["0", "-1"])
def test_cli_rejects_nonpositive_parents(parity, parents):
    with pytest.raises(SystemExit) as error:
        parity.parse_args(["source", "model.so", "--parents", parents])
    assert error.value.code == 2


def test_old_cli_keeps_four_parents_without_native_comparison(parity):
    args = parity.parse_args(["source", "model.so"])
    assert args.parents == 4
    assert args.tile_parents is None
    assert args.compare_native_symbol is None


@pytest.mark.parametrize("parents,tile,count,tail,partial", [(4, 2, 2, 2, False), (3, 8, 1, 3, True)])
def test_locality_summary_exact_tiles_and_single_short_tile(parity, parents, tile, count, tail, partial):
    assert parity.locality_layout(parents, tile) == {
        "tile_parents": tile, "tile_count": count, "tail_parents": tail,
        "has_partial_tile": partial,
    }


@pytest.mark.parametrize("symbol", [TILED, COMPACT, COMPACT64])
def test_four_argument_ctypes_dispatch_preserves_tile_and_stream_order(parity, symbol):
    calls = []
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(parity.ModelArgs), ctypes.POINTER(parity.Workspace),
        ctypes.c_int, ctypes.c_void_p,
    )

    @callback_type
    def native_entry(model, workspace, tile, stream):
        calls.append((model.contents.parents, tile, stream))
        return 0

    library = SimpleNamespace(**{symbol: native_entry})
    model, workspace = parity.ModelArgs(), parity.Workspace()
    model.parents = 5
    assert parity.launch_native(library, symbol, model, workspace, stream=0x1234, tile_parents=2) == 0
    assert calls == [(5, 2, 0x1234)]


def test_three_argument_baseline_dispatch_still_propagates_cuda_error(parity):
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(parity.ModelArgs), ctypes.POINTER(parity.Workspace), ctypes.c_void_p,
    )

    @callback_type
    def native_entry(model, workspace, stream):
        return 7 if model.contents.parents == 5 and stream == 0x1234 else 99

    library = SimpleNamespace(**{BASELINE: native_entry})
    model, workspace = parity.ModelArgs(), parity.Workspace()
    model.parents = 5
    assert parity.launch_native(library, BASELINE, model, workspace, stream=0x1234) == 7


def test_same_native_scores_pass_byte_exact_gate(parity):
    scores = torch.tensor([[0.0, 0.5, -1.0]], dtype=torch.float16)
    result = parity.compare_native_exact(scores, scores.clone())
    assert result["passed"]
    assert result["byte_exact"]
    assert result["mismatched_bytes"] == 0
    assert result["mismatched_values"] == 0


def test_one_half_ulp_rejected_even_when_epsilon_oracle_would_pass(parity):
    baseline = torch.tensor([[0.0, 0.5, -1.0]], dtype=torch.float16)
    candidate = baseline.clone()
    candidate[0, 1] = torch.nextafter(candidate[0, 1], torch.tensor(1.0, dtype=torch.float16))
    assert parity.compare_scores(candidate, baseline)["passed"]
    result = parity.compare_native_exact(candidate, baseline)
    assert not result["passed"]
    assert not result["byte_exact"]
    assert result["mismatched_values"] == 1
    assert "native_byte_mismatch" in result["failures"]


def test_signed_zero_is_not_byte_exact(parity):
    baseline = torch.tensor([[0.0, 0.5, -1.0]], dtype=torch.float16)
    candidate = baseline.clone()
    candidate[0, 0] = -0.0
    assert torch.equal(candidate, baseline)
    result = parity.compare_native_exact(candidate, baseline)
    assert not result["passed"]
    assert result["mismatched_bytes"] == 1


@pytest.mark.parametrize("fill", [0.0, float("nan"), float("inf")])
def test_identical_zero_or_nonfinite_outputs_do_not_prove_locality_parity(parity, fill):
    scores = torch.full((2, 24), fill, dtype=torch.float16)
    result = parity.compare_native_exact(scores, scores.clone())
    assert result["byte_exact"]
    assert not result["passed"]
    json.dumps(result, allow_nan=False)


def test_native_comparison_failure_overrides_oracle_pass_without_mutating_oracle(parity):
    baseline = torch.tensor([[0.0, 0.5, -1.0]], dtype=torch.float16)
    candidate = baseline.clone()
    candidate[0, 1] = torch.nextafter(candidate[0, 1], torch.tensor(1.0, dtype=torch.float16))
    report = parity.parity_report(candidate, baseline, baseline)
    parity.add_native_comparison(report, candidate, baseline, symbol=BASELINE)
    assert report["native_epsilon_parity_pass"]
    assert not report["native_comparison_pass"]
    assert not report["passed"]
    assert report["status"] == "parity_failed_native_comparison"
    assert report["references"]["native_epsilon"]["failures"] == []
    assert "native_byte_mismatch" in report["failures"]


def test_packed_gateup_permutation_preserves_half_bits_and_planar_input(parity):
    assert callable(getattr(parity, "pack_core_gateup", None)), "offline core GateUp packer is missing"
    planar = torch.arange(1536, dtype=torch.int16).view(torch.float16).view(-1, 1).expand(-1, 256).contiguous()
    original = planar.clone()
    packed = parity.pack_core_gateup(planar)
    assert packed.shape == (1536, 256)
    assert packed.is_contiguous()
    assert packed.data_ptr() != planar.data_ptr()
    assert packed.view(torch.int16)[:6, 0].tolist() == [0, 768, 1, 769, 2, 770]
    assert packed.view(torch.int16)[-2:, 0].tolist() == [767, 1535]
    assert torch.equal(planar.view(torch.int16), original.view(torch.int16))


@pytest.mark.parametrize("shape,dtype", [((1536, 128), torch.float16), ((512, 256), torch.float16), ((1536, 256), torch.float32)])
def test_packed_gateup_rejects_unsupported_shape_or_dtype(parity, shape, dtype):
    assert callable(getattr(parity, "pack_core_gateup", None)), "offline core GateUp packer is missing"
    with pytest.raises(ValueError):
        parity.pack_core_gateup(torch.zeros(shape, dtype=dtype))


@pytest.mark.parametrize("symbol", [PACKED, OUTPUT_NORM, DOWN_NEXT_NORM, DOWN_ROUTE_MIX,
                                     DOWN_ROUTE_MIX_NEXT_START,
                                     DOWN_ROUTE_MIX_NEXT_START_K16,
                                     DOWN_FUSED_K16_256])
def test_packed_candidate_clones_core_descriptors_without_repacking_middle_or_baseline(parity, symbol):
    assert callable(getattr(parity, "prepare_native_model", None)), "symbol-specific descriptor preparation is missing"
    weights = [torch.full((1536, 256), float(index + 1), dtype=torch.float16) for index in range(3)]
    core = (parity.MatrixPair * 3)(*(
        parity.MatrixPair(10 + index, 20 + index, parity.ptr(weight), 30 + index, 40 + index, 50 + index)
        for index, weight in enumerate(weights)
    ))
    middle = (parity.MatrixPair * 2)()
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    planar.middle_blocks = ctypes.cast(middle, ctypes.c_void_p)
    planar.parents, planar.scores = 5, 0x1234
    candidate, owners, metadata = parity.prepare_native_model(symbol, planar, weights)
    candidate_core = ctypes.cast(candidate.core_cells, ctypes.POINTER(parity.MatrixPair))
    assert candidate is not planar
    assert candidate.core_cells != planar.core_cells
    assert candidate.middle_blocks == planar.middle_blocks
    assert candidate.parents == 5 and candidate.scores == 0x1234
    assert len(owners) == 4  # Three packed tensors plus the cloned descriptor array.
    for index in range(3):
        assert core[index].gate_up == weights[index].data_ptr()
        assert candidate_core[index].gate_up != core[index].gate_up
        for field in ("qkv", "output", "down", "attention_norm", "mlp_norm"):
            assert getattr(candidate_core[index], field) == getattr(core[index], field)
    assert metadata["core_gate_up_layout"] == "interleaved_g0_u0_g1_u1"
    assert metadata["packed_core_cells"] == 3
    assert metadata["middle_gate_up_layout"] == "planar_gate_then_up"
    assert metadata["packing"] == "offline_bit_preserving_permutation"
    assert metadata["fallback"] is False
    baseline, baseline_owners, baseline_metadata = parity.prepare_native_model(BASELINE, planar, weights)
    assert baseline.core_cells == planar.core_cells
    assert baseline_owners == ()
    assert baseline_metadata["core_gate_up_layout"] == "planar_gate_then_up"


@pytest.mark.parametrize("symbol,control", [
    (PACKED, BASELINE), (OUTPUT_NORM, PACKED), (DOWN_NEXT_NORM, OUTPUT_NORM),
    (DOWN_ROUTE_MIX, DOWN_NEXT_NORM),
    (DOWN_ROUTE_MIX_NEXT_START, DOWN_ROUTE_MIX),
    (DOWN_ROUTE_MIX_NEXT_START_K16, DOWN_ROUTE_MIX_NEXT_START),
    (DOWN_FUSED_K16_256, DOWN_ROUTE_MIX_NEXT_START),
])
def test_packed_symbol_uses_standard_abi_without_tile_and_preserves_error(parity, symbol, control):
    args = parity.parse_args(["source", "model.so", symbol, "--parents", "5", "--compare-native-symbol", control])
    assert args.tile_parents is None
    assert args.compare_native_symbol == control
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(parity.ModelArgs), ctypes.POINTER(parity.Workspace), ctypes.c_void_p,
    )

    @callback_type
    def native_entry(model, workspace, stream):
        return 7 if model.contents.parents == 5 and stream == 0x1234 else 99

    model = parity.ModelArgs()
    model.parents = 5
    assert parity.launch_native(SimpleNamespace(**{symbol: native_entry}), symbol,
                                model, parity.Workspace(), stream=0x1234) == 7


def test_output_norm_control_gets_same_packed_weights_but_independent_descriptors(parity):
    weights = [torch.arange(1536, dtype=torch.int16).view(torch.float16).view(-1, 1).expand(-1, 256).contiguous()
               for _ in range(3)]
    core = (parity.MatrixPair * 3)(*(parity.MatrixPair(None, None, parity.ptr(w), None, None, None) for w in weights))
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    candidate, candidate_owners, candidate_metadata = parity.prepare_native_model(OUTPUT_NORM, planar, weights)
    control, control_owners, control_metadata = parity.prepare_native_model(PACKED, planar, weights)
    assert len(candidate_owners) == len(control_owners) == 4
    assert candidate.core_cells != control.core_cells
    for candidate_weight, control_weight in zip(candidate_owners[:3], control_owners[:3]):
        assert candidate_weight.data_ptr() != control_weight.data_ptr()
        assert torch.equal(candidate_weight.view(torch.int16), control_weight.view(torch.int16))
    assert candidate_metadata["core_output_norm_fused"] is True
    assert control_metadata["core_output_norm_fused"] is False


def test_down_next_norm_control_preserves_packed_weights_and_reports_exact_transition_scope(parity):
    weights = [torch.arange(1536, dtype=torch.int16).view(torch.float16).view(-1, 1).expand(-1, 256).contiguous()
               for _ in range(3)]
    core = (parity.MatrixPair * 3)(*(parity.MatrixPair(None, None, parity.ptr(w), None, None, None) for w in weights))
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    candidate, candidate_owners, candidate_metadata = parity.prepare_native_model(DOWN_NEXT_NORM, planar, weights)
    control, control_owners, control_metadata = parity.prepare_native_model(OUTPUT_NORM, planar, weights)
    assert len(candidate_owners) == len(control_owners) == 4
    assert candidate.core_cells != control.core_cells
    for candidate_weight, control_weight in zip(candidate_owners[:3], control_owners[:3]):
        assert candidate_weight.data_ptr() != control_weight.data_ptr()
        assert torch.equal(candidate_weight.view(torch.int16), control_weight.view(torch.int16))
    assert candidate_metadata["core_output_norm_fused"] is True
    assert control_metadata["core_output_norm_fused"] is True
    assert candidate_metadata["core_down_next_norm_fused_transitions"] == 191
    assert control_metadata["core_down_next_norm_fused_transitions"] == 0


def test_down_route_mix_control_preserves_packed_weights_and_reports_exact_endpoint_scope(parity):
    weights = [torch.arange(1536, dtype=torch.int16).view(torch.float16).view(-1, 1).expand(-1, 256).contiguous()
               for _ in range(3)]
    core = (parity.MatrixPair * 3)(*(parity.MatrixPair(None, None, parity.ptr(w), None, None, None) for w in weights))
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    candidate, candidate_owners, candidate_metadata = parity.prepare_native_model(DOWN_ROUTE_MIX, planar, weights)
    control, control_owners, control_metadata = parity.prepare_native_model(DOWN_NEXT_NORM, planar, weights)
    assert len(candidate_owners) == len(control_owners) == 4
    assert candidate.core_cells != control.core_cells
    for candidate_weight, control_weight in zip(candidate_owners[:3], control_owners[:3]):
        assert candidate_weight.data_ptr() != control_weight.data_ptr()
        assert torch.equal(candidate_weight.view(torch.int16), control_weight.view(torch.int16))
    assert candidate_metadata["core_output_norm_fused"] is True
    assert control_metadata["core_output_norm_fused"] is True
    assert candidate_metadata["core_down_next_norm_fused_transitions"] == 191
    assert control_metadata["core_down_next_norm_fused_transitions"] == 191
    assert candidate_metadata["core_down_route_mix_fused_endpoints"] == 66
    assert control_metadata["core_down_route_mix_fused_endpoints"] == 0


def test_down_route_mix_next_start_control_reports_exact_transition_scope(parity):
    weights = [torch.arange(1536, dtype=torch.int16).view(torch.float16).view(-1, 1).expand(-1, 256).contiguous()
               for _ in range(3)]
    core = (parity.MatrixPair * 3)(*(parity.MatrixPair(None, None, parity.ptr(w), None, None, None) for w in weights))
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    candidate, candidate_owners, candidate_metadata = parity.prepare_native_model(
        DOWN_ROUTE_MIX_NEXT_START, planar, weights)
    control, control_owners, control_metadata = parity.prepare_native_model(
        DOWN_ROUTE_MIX, planar, weights)
    assert len(candidate_owners) == len(control_owners) == 4
    assert candidate.core_cells != control.core_cells
    for candidate_weight, control_weight in zip(candidate_owners[:3], control_owners[:3]):
        assert candidate_weight.data_ptr() != control_weight.data_ptr()
        assert torch.equal(candidate_weight.view(torch.int16), control_weight.view(torch.int16))
    for metadata in (candidate_metadata, control_metadata):
        assert metadata["core_output_norm_fused"] is True
        assert metadata["core_down_next_norm_fused_transitions"] == 191
        assert metadata["core_down_route_mix_fused_endpoints"] == 66
    assert candidate_metadata["core_down_route_mix_next_start_fused_transitions"] == 65
    assert control_metadata["core_down_route_mix_next_start_fused_transitions"] == 0


def test_k16_control_preserves_v24_scope_and_changes_only_down_geometry(parity):
    weights = [torch.arange(1536, dtype=torch.int16).view(torch.float16)
               .view(-1, 1).expand(-1, 256).contiguous() for _ in range(3)]
    core = (parity.MatrixPair * 3)(*(
        parity.MatrixPair(None, None, parity.ptr(weight), None, None, None)
        for weight in weights))
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    candidate, candidate_owners, candidate_metadata = parity.prepare_native_model(
        DOWN_ROUTE_MIX_NEXT_START_K16, planar, weights)
    control, control_owners, control_metadata = parity.prepare_native_model(
        DOWN_ROUTE_MIX_NEXT_START, planar, weights)
    assert len(candidate_owners) == len(control_owners) == 4
    assert candidate.core_cells != control.core_cells
    for candidate_weight, control_weight in zip(
            candidate_owners[:3], control_owners[:3]):
        assert candidate_weight.data_ptr() != control_weight.data_ptr()
        assert torch.equal(candidate_weight.view(torch.int16),
                           control_weight.view(torch.int16))
    for metadata in (candidate_metadata, control_metadata):
        assert metadata["core_output_norm_fused"] is True
        assert metadata["core_down_next_norm_fused_transitions"] == 191
        assert metadata["core_down_route_mix_fused_endpoints"] == 66
        assert metadata["core_down_route_mix_next_start_fused_transitions"] == 65
    assert candidate_metadata[
        "core_down_route_mix_next_start_k16_transitions"] == 65
    assert control_metadata[
        "core_down_route_mix_next_start_k16_transitions"] == 0


def test_fused_k16_256_marks_both_exact_k16_transition_classes(parity):
    weights = [torch.arange(1536, dtype=torch.int16).view(torch.float16)
               .view(-1, 1).expand(-1, 256).contiguous() for _ in range(3)]
    core = (parity.MatrixPair * 3)(*(
        parity.MatrixPair(None, None, parity.ptr(weight), None, None, None)
        for weight in weights))
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    candidate, candidate_owners, candidate_metadata = parity.prepare_native_model(
        DOWN_FUSED_K16_256, planar, weights)
    control, control_owners, control_metadata = parity.prepare_native_model(
        DOWN_ROUTE_MIX_NEXT_START, planar, weights)
    assert len(candidate_owners) == len(control_owners) == 4
    for candidate_weight, control_weight in zip(
            candidate_owners[:3], control_owners[:3]):
        assert torch.equal(candidate_weight.view(torch.int16),
                           control_weight.view(torch.int16))
    for metadata in (candidate_metadata, control_metadata):
        assert metadata["core_down_next_norm_fused_transitions"] == 191
        assert metadata["core_down_route_mix_next_start_fused_transitions"] == 65
    assert candidate_metadata["core_down_next_norm_k16_transitions"] == 191
    assert candidate_metadata[
        "core_down_route_mix_next_start_k16_transitions"] == 65
    assert control_metadata["core_down_next_norm_k16_transitions"] == 0
    assert control_metadata[
        "core_down_route_mix_next_start_k16_transitions"] == 0


def test_qkv_n128_preserves_v24_scope_and_marks_all_core_qkv_calls(parity):
    weights = [torch.arange(1536, dtype=torch.int16).view(torch.float16)
               .view(-1, 1).expand(-1, 256).contiguous() for _ in range(3)]
    core = (parity.MatrixPair * 3)(*(
        parity.MatrixPair(None, None, parity.ptr(weight), None, None, None)
        for weight in weights))
    planar = parity.ModelArgs()
    planar.core_cells = ctypes.cast(core, ctypes.c_void_p)
    candidate, candidate_owners, candidate_metadata = parity.prepare_native_model(
        QKV_N128, planar, weights)
    control, control_owners, control_metadata = parity.prepare_native_model(
        DOWN_ROUTE_MIX_NEXT_START, planar, weights)
    assert len(candidate_owners) == len(control_owners) == 4
    for candidate_weight, control_weight in zip(
            candidate_owners[:3], control_owners[:3]):
        assert torch.equal(candidate_weight.view(torch.int16),
                           control_weight.view(torch.int16))
    for metadata in (candidate_metadata, control_metadata):
        assert metadata["core_output_norm_fused"] is True
        assert metadata["core_down_next_norm_fused_transitions"] == 191
        assert metadata["core_down_route_mix_fused_endpoints"] == 66
        assert metadata["core_down_route_mix_next_start_fused_transitions"] == 65
    assert candidate_metadata["core_qkv_n128_calls"] == 258
    assert control_metadata["core_qkv_n128_calls"] == 0

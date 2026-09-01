"""Static contracts for the fixed-shape core QKV geometry experiment."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_qkv_n128_operator_changes_only_cta_n_geometry():
    source = (ROOT / "native/include/t4chain_qkv_sm75.cuh").read_text(
        encoding="utf-8")
    assert "GemmShape<128, TileN, 32>" in source
    assert "QkvGemm<256>" in source
    assert "QkvGemm<128>" in source
    assert "GemmShape<64, 64, 32>" in source
    assert "GemmShape<16, 8, 8>" in source
    assert "launch_qkv_n128_sm75" in source
    assert "rows, 320, 256" in source


def test_qkv_unit_requires_exact_tails_graph_and_isolated_benchmark():
    source = (ROOT / "native/tests/test_qkv_sm75.cu").read_text(
        encoding="utf-8")
    for rows in (1, 17, 57, 127, 128, 129, 456, 1767):
        assert str(rows) in source
    assert "std::memcmp" in source
    assert "cudaStreamBeginCapture" in source
    assert "--benchmark" in source
    assert "qkv_n256_control" in source
    assert "qkv_n128" in source


def test_qkv_n128_is_an_explicit_v24_stacked_full_core_path():
    source = (ROOT / "native/src/e2e57_sm75.cu").read_text(
        encoding="utf-8")
    header = (ROOT / "native/include/t4chain_e2e57.h").read_text(
        encoding="utf-8")
    benchmark = (ROOT / "native/tests/benchmark_e2e57_sm75.cu").read_text(
        encoding="utf-8")
    parity = (ROOT / "native/tests/parity_e2e57.py").read_text(
        encoding="utf-8")

    assert '#include "t4chain_qkv_sm75.cuh"' in source
    assert "bool core_qkv_n128" in source
    assert "launch_qkv_n128_sm75" in source
    assert "launch_qkv_n128(ModelArgs const&" in source
    assert "t4chain_e2e57_launch_qkv_n128" in source
    assert "launch_qkv_n128(ModelArgs const&" in header
    assert "--qkv-n128" in benchmark
    assert '\\"core_qkv_n128_calls\\":%d' in benchmark
    assert "t4chain_e2e57_launch_qkv_n128" in parity


def test_qkv_n128_kaggle_path_requires_unit_parity_sanitizers_and_matched_v24():
    runner = (ROOT / "scripts/run_kaggle_e2e57.py").read_text(
        encoding="utf-8")
    packed = (ROOT / "scripts/e2e57_packed.py").read_text(
        encoding="utf-8")
    packaging = (ROOT / "scripts/package_e2e57.py").read_text(
        encoding="utf-8")

    for source in (runner, packed, packaging):
        assert '"qkv_n128"' in source
    assert 'unit_tests.append("test_qkv_sm75")' in runner
    assert 'candidate_symbol = "t4chain_e2e57_launch_qkv_n128"' in runner
    assert 'control_symbol = "t4chain_e2e57_launch_down_route_mix_next_start"' in runner
    assert '"core_qkv_n128_calls"] = 258' in packed

import ctypes
from pathlib import Path

from t4chain.native_runtime import _ChainCoreArgs


def test_ctypes_chain_core_abi_matches_cuda_contract() -> None:
    assert ctypes.sizeof(_ChainCoreArgs) == 192
    assert [name for name, _ in _ChainCoreArgs._fields_][-5:-1] == [
        "parent_count", "sm_count", "step_count", "cell_count"
    ]


def test_native_runtime_uses_single_chain_launch() -> None:
    source = (Path(__file__).parents[1] / "src" / "t4chain" / "native_runtime.py").read_text(
        encoding="utf-8"
    )
    assert "t4chain_launch_chain_core_abi" in source
    assert "for step" not in source

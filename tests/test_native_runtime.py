import ctypes
from pathlib import Path

import pytest
import torch

from t4chain.native_runtime import CapturedNativeFullModel, _ChainCoreArgs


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


def test_hybrid_full_model_uses_terminal_cls_for_cost_head() -> None:
    source = (Path(__file__).parents[1] / "src" / "t4chain" / "native_runtime.py").read_text(
        encoding="utf-8"
    )
    assert "model.final_norm(hidden[:, -1])" in source
    assert "model.final_norm(hidden).mean(dim=1)" not in source


def test_captured_full_model_rejects_changed_batch() -> None:
    captured = object.__new__(CapturedNativeFullModel)
    captured.static_states = torch.zeros(2, 96, dtype=torch.long)
    captured.static_scores = torch.zeros(2, 24)
    with pytest.raises(ValueError, match="shape and dtype"):
        captured(torch.zeros(3, 96, dtype=torch.long))

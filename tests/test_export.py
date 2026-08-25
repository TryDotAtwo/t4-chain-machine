import json

import pytest
import torch

from t4chain.config import ChainConfig
from t4chain.export import export_model, load_export
from t4chain.model import T4ChainModel
from t4chain.program import ProgramBank


def test_export_is_deterministic_contiguous_and_loadable(tmp_path) -> None:
    torch.manual_seed(23)
    config = ChainConfig()
    model = T4ChainModel(config, ProgramBank.identity(config)).eval()
    first = export_model(model, tmp_path / "first")
    second = export_model(model, tmp_path / "second")

    assert (tmp_path / "first" / "tapes.bin").stat().st_size == 512
    assert first["hashes"] == second["hashes"]
    assert (tmp_path / "first" / "weights.fp16.bin").read_bytes() == (
        tmp_path / "second" / "weights.fp16.bin"
    ).read_bytes()
    offset = 0
    for tensor in first["tensors"]:
        assert tensor["offset"] == offset
        offset += tensor["nbytes"]
    assert offset == first["weights_bytes"]
    assert first["parameter_count"] == 351_360

    loaded = load_export(tmp_path / "first").eval()
    state = torch.randint(0, 6, (1, 96))
    with torch.no_grad():
        expected = model(state, 0)
        actual = loaded(state, 0)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)


def test_loader_rejects_tampered_weights(tmp_path) -> None:
    config = ChainConfig(program_length=1)
    model = T4ChainModel(config, ProgramBank.identity(config))
    export_model(model, tmp_path)
    weights = bytearray((tmp_path / "weights.fp16.bin").read_bytes())
    weights[0] ^= 1
    (tmp_path / "weights.fp16.bin").write_bytes(weights)
    with pytest.raises(ValueError, match="hash"):
        load_export(tmp_path)


def test_loader_rejects_manifest_architecture_drift(tmp_path) -> None:
    config = ChainConfig(program_length=1)
    model = T4ChainModel(config, ProgramBank.identity(config))
    export_model(model, tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["architecture"] = "different-machine"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="architecture"):
        load_export(tmp_path)

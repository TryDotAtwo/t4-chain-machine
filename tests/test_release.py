import json

import torch

from t4chain.full_model import T4CacheLoopModel, T4ModelConfig
from t4chain.release import export_t4_release, load_t4_release


def test_release_quantizes_only_core_ffn_and_restores_static_schedule(tmp_path) -> None:
    torch.manual_seed(4)
    model = T4CacheLoopModel(T4ModelConfig())
    schedule = (0, 1, 22)
    manifest = export_t4_release(model, schedule, tmp_path)
    formats = {entry["name"]: entry["format"] for entry in manifest["tensors"]}
    assert formats["core.cells.0.gate.weight"] == "mxfp4_e2m1_e8m0_block32"
    assert formats["core.cells.0.up.weight"] == "mxfp4_e2m1_e8m0_block32"
    assert formats["core.cells.0.down.weight"] == "mxfp4_e2m1_e8m0_block32"
    assert formats["core.cells.0.q.weight"] == "float16"
    assert formats["piece_projection.weight"] == "float16"
    assert manifest["schedule"]["route_ids"] == [0, 1, 22]
    assert manifest["schedule"]["cell_calls"] == 6
    loaded, loaded_schedule = load_t4_release(tmp_path)
    assert loaded_schedule == schedule
    assert sum(parameter.numel() for parameter in loaded.parameters()) == sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_release_hash_gate_rejects_tampering(tmp_path) -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    export_t4_release(model, (), tmp_path)
    payload = bytearray((tmp_path / "weights.bin").read_bytes())
    payload[-1] ^= 1
    (tmp_path / "weights.bin").write_bytes(payload)
    try:
        load_t4_release(tmp_path)
    except ValueError as error:
        assert "hash" in str(error)
    else:
        raise AssertionError("tampered release was loaded")


def test_manifest_is_deterministic(tmp_path) -> None:
    torch.manual_seed(1)
    model = T4CacheLoopModel(T4ModelConfig())
    first = export_t4_release(model, (0,), tmp_path / "a")
    second = export_t4_release(model, (0,), tmp_path / "b")
    assert first["hashes"] == second["hashes"]
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

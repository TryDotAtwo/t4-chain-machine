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


def test_release_contains_exact_native_full_model_execution_plan(tmp_path) -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    manifest = export_t4_release(model, (), tmp_path)
    plan = manifest["native_full_model"]
    assert plan["tokens"] == 57
    assert plan["widths"] == [384, 256, 256, 256, 384]
    assert len(plan["entry_outer"]) == len(plan["exit_outer"]) == 2
    assert len(plan["entry_middle"]) == len(plan["exit_middle"]) == 1
    assert len(plan["core_cells"]) == 3
    assert plan["core_base_calls"] == 24
    assert plan["head"]["pool"] == "terminal_cls"
    tensor_count = len(manifest["tensors"])
    referenced = []
    for block_group in ("entry_outer", "entry_middle", "core_cells", "exit_middle", "exit_outer"):
        for block in plan[block_group]:
            referenced.extend(block.values())
    referenced.extend(plan["stem"].values())
    referenced.extend(plan["projections"].values())
    referenced.extend(plan["skips"].values())
    referenced.extend(value for key, value in plan["head"].items() if key != "pool")
    assert all(isinstance(index, int) and 0 <= index < tensor_count for index in referenced)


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


def test_release_compiles_exact_native_base_and_route_tape(tmp_path) -> None:
    model = T4CacheLoopModel(T4ModelConfig())
    schedule = (0, 22)
    manifest = export_t4_release(model, schedule, tmp_path)
    native = manifest["native_chain_core"]
    expected_route_steps = sum(len(model.core.routes[index].spec.cells) for index in schedule)
    assert native["base_step_count"] == 24
    assert native["route_step_count"] == expected_route_steps
    assert native["step_count"] == 24 + expected_route_steps
    e2e = manifest["native_e2e57"]
    assert e2e["base_step_count"] == 24
    assert e2e["route_step_offset"] == 24
    assert e2e["route_step_count"] == expected_route_steps
    assert e2e["full_model_includes_routes"] is True
    flags = (tmp_path / "step_flags.u8.bin").read_bytes()
    assert flags[:24] == bytes(24)
    cursor = 24
    for route_id in schedule:
        length = len(model.core.routes[route_id].spec.cells)
        assert flags[cursor] & 1
        assert flags[cursor + length - 1] & 2
        assert all(not (flag & 1) for flag in flags[cursor + 1 : cursor + length])
        cursor += length
    for name, entry in native["files"].items():
        payload = (tmp_path / name).read_bytes()
        assert len(payload) == entry["bytes"]
        assert _sha256(payload) == entry["sha256"]


def _sha256(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()

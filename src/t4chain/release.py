from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import torch

from .full_model import T4CacheLoopModel, T4ModelConfig
from .mxfp4 import MXFP4Tensor, pack_mxfp4, unpack_mxfp4
from .routes import build_pair_route_catalog


RELEASE_ARCHITECTURE = "t4-cacheloop-cube4-v1"
_CORE_FFN = re.compile(r"^core\.cells\.\d+\.(gate|up|down)\.weight$")


def _bytes(tensor: torch.Tensor, dtype: torch.dtype) -> bytes:
    return tensor.detach().cpu().to(dtype).contiguous().numpy().tobytes()


def _native_chain_payloads(
    model: T4CacheLoopModel, schedule: tuple[int, ...]
) -> tuple[dict[str, bytes], dict]:
    core = model.core
    catalog = build_pair_route_catalog(core.config.physical_cells)
    cells: list[int] = []
    embeddings: list[torch.Tensor] = []
    attention_norms: list[torch.Tensor] = []
    mlp_norms: list[torch.Tensor] = []
    attention_gates: list[torch.Tensor] = []
    mlp_gates: list[torch.Tensor] = []
    route_embeddings: list[torch.Tensor] = []
    flags: list[int] = []
    route_gates: list[torch.Tensor] = []
    zero = torch.zeros(core.config.width)

    for cell_id in range(core.config.physical_cells):
        for step in range(core.config.base_steps):
            call = cell_id * core.config.base_steps + step
            cells.append(cell_id)
            embeddings.append(core.step_embeddings[step])
            attention_norms.append(core.base_attention_norms[call].weight)
            mlp_norms.append(core.base_mlp_norms[call].weight)
            attention_gates.append(core.base_attention_gates[cell_id, step])
            mlp_gates.append(core.base_mlp_gates[cell_id, step])
            route_embeddings.append(zero)
            flags.append(0)
            route_gates.append(torch.tensor(0.0))

    for route_id in schedule:
        route = core.routes[route_id]
        for position, cell_id in enumerate(catalog[route_id].cells):
            cells.append(cell_id)
            embeddings.append(route.position_embeddings[position])
            attention_norms.append(route.norm.weight)
            mlp_norms.append(route.norm.weight)
            attention_gates.append(route.local_transition_gates[position])
            mlp_gates.append(route.local_transition_gates[position])
            route_embeddings.append(route.route_embedding if position == 0 else zero)
            flags.append((1 if position == 0 else 0) | (2 if position + 1 == len(route.spec.cells) else 0))
            route_gates.append(
                torch.sigmoid(route.route_gate_logit + route.activity_logit)
                if position + 1 == len(route.spec.cells)
                else torch.tensor(0.0)
            )

    cell_ids = bytes(cells)
    step_flags = bytes(flags)
    stack = lambda values: torch.stack([value.detach().cpu() for value in values])
    payloads = {
        "cell_ids.u8.bin": cell_ids,
        "step_flags.u8.bin": step_flags,
        "step_embeddings.fp16.bin": _bytes(stack(embeddings), torch.float16),
        "attention_norms.fp16.bin": _bytes(stack(attention_norms), torch.float16),
        "mlp_norms.fp16.bin": _bytes(stack(mlp_norms), torch.float16),
        "attention_gates.f32.bin": _bytes(stack(attention_gates), torch.float32),
        "mlp_gates.f32.bin": _bytes(stack(mlp_gates), torch.float32),
        "route_embeddings.fp16.bin": _bytes(stack(route_embeddings), torch.float16),
        "route_gates.f32.bin": _bytes(stack(route_gates), torch.float32),
    }
    metadata = {
        "step_count": len(cells),
        "base_step_count": core.config.physical_cells * core.config.base_steps,
        "route_step_count": len(cells) - core.config.physical_cells * core.config.base_steps,
        "files": {name: {"bytes": len(data), "sha256": _hash(data)} for name, data in payloads.items()},
    }
    return payloads, metadata


def _hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _native_full_model_plan(model: T4CacheLoopModel, tensors: list[dict]) -> dict:
    index = {entry["name"]: position for position, entry in enumerate(tensors)}

    def tensor(name: str) -> int:
        try:
            return index[name]
        except KeyError as error:
            raise ValueError(f"native full-model tensor is missing: {name}") from error

    def block(prefix: str) -> dict[str, int]:
        return {
            "norm_a": tensor(f"{prefix}.norm_a.weight"),
            "q": tensor(f"{prefix}.q.weight"),
            "k": tensor(f"{prefix}.k.weight"),
            "v": tensor(f"{prefix}.v.weight"),
            "o": tensor(f"{prefix}.o.weight"),
            "norm_m": tensor(f"{prefix}.norm_m.weight"),
            "gate": tensor(f"{prefix}.gate.weight"),
            "up": tensor(f"{prefix}.up.weight"),
            "down": tensor(f"{prefix}.down.weight"),
        }

    def core_cell(prefix: str) -> dict[str, int]:
        return {
            "q": tensor(f"{prefix}.q.weight"),
            "k": tensor(f"{prefix}.k.weight"),
            "v": tensor(f"{prefix}.v.weight"),
            "o": tensor(f"{prefix}.o.weight"),
            "gate": tensor(f"{prefix}.gate.weight"),
            "up": tensor(f"{prefix}.up.weight"),
            "down": tensor(f"{prefix}.down.weight"),
        }

    config = model.config
    return {
        "tokens": config.sequence_tokens,
        "widths": [
            config.outer_width,
            config.middle_width,
            config.core_width,
            config.middle_width,
            config.outer_width,
        ],
        "ffn_widths": [config.outer_ffn, config.middle_ffn, config.core_ffn],
        "head_dim": config.head_dim,
        "stem": {
            "local_value_embedding": tensor("local_value_embedding.weight"),
            "piece_projection": tensor("piece_projection.weight"),
            "piece_position_embedding": tensor("piece_position_embedding.weight"),
            "piece_type_embedding": tensor("piece_type_embedding.weight"),
            "cls_token": tensor("cls_token"),
            "input_norm": tensor("input_norm.weight"),
        },
        "entry_outer": [block(f"entry_outer.{i}") for i in range(config.outer_blocks_per_side)],
        "entry_middle": [block(f"entry_middle.{i}") for i in range(config.middle_blocks_per_side)],
        "core_cells": [core_cell(f"core.cells.{i}") for i in range(config.physical_cells)],
        "core_base_calls": config.physical_cells * config.base_steps,
        "exit_middle": [block(f"exit_middle.{i}") for i in range(config.middle_blocks_per_side)],
        "exit_outer": [block(f"exit_outer.{i}") for i in range(config.outer_blocks_per_side)],
        "projections": {
            "down_outer_middle": tensor("down_outer_middle.weight"),
            "down_middle_core": tensor("down_middle_core.weight"),
            "up_core_middle": tensor("up_core_middle.weight"),
            "up_middle_outer": tensor("up_middle_outer.weight"),
        },
        "skips": {
            "middle_skip_logit": tensor("middle_skip_logit"),
            "outer_skip_logit": tensor("outer_skip_logit"),
        },
        "head": {
            "final_norm": tensor("final_norm.weight"),
            "output": tensor("output.weight"),
            "pool": "terminal_cls",
        },
    }


def export_t4_release(
    model: T4CacheLoopModel,
    schedule: tuple[int, ...],
    directory: str | Path,
) -> dict:
    catalog = build_pair_route_catalog(model.config.physical_cells)
    if any(index < 0 or index >= len(catalog) for index in schedule):
        raise ValueError("release schedule contains an unknown route")
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    weight_chunks: list[bytes] = []
    scale_chunks: list[bytes] = []
    tensors: list[dict] = []
    weight_offset = 0
    scale_offset = 0
    for name, parameter in sorted(model.named_parameters()):
        if _CORE_FFN.match(name):
            packed = pack_mxfp4(parameter)
            values = packed.values.numpy().tobytes()
            scales = packed.scales_e8m0.numpy().tobytes()
            entry = {
                "name": name,
                "shape": list(parameter.shape),
                "format": "mxfp4_e2m1_e8m0_block32",
                "offset": weight_offset,
                "nbytes": len(values),
                "scale_offset": scale_offset,
                "scale_nbytes": len(scales),
                "padded_elements": packed.padded_elements,
            }
            scale_chunks.append(scales)
            scale_offset += len(scales)
        else:
            values = parameter.detach().cpu().to(torch.float16).contiguous().numpy().tobytes()
            entry = {
                "name": name,
                "shape": list(parameter.shape),
                "format": "float16",
                "offset": weight_offset,
                "nbytes": len(values),
            }
        weight_chunks.append(values)
        weight_offset += len(values)
        tensors.append(entry)
    weights, scales = b"".join(weight_chunks), b"".join(scale_chunks)
    native_payloads, native_metadata = _native_chain_payloads(model, schedule)
    manifest = {
        "architecture": RELEASE_ARCHITECTURE,
        "format_version": 1,
        "config": asdict(model.config),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "weights_bytes": len(weights),
        "scales_bytes": len(scales),
        "schedule": {
            "route_ids": list(schedule),
            "cell_calls": sum(len(catalog[index].cells) for index in schedule),
        },
        "tensors": tensors,
        "hashes": {"weights_sha256": _hash(weights), "scales_sha256": _hash(scales)},
        "native_chain_core": native_metadata,
        "native_e2e57": {
            "base_step_count": native_metadata["base_step_count"],
            "route_step_offset": native_metadata["base_step_count"],
            "route_step_count": native_metadata["route_step_count"],
            "full_model_includes_routes": True,
        },
        "native_full_model": _native_full_model_plan(model, tensors),
    }
    (output / "weights.bin").write_bytes(weights)
    (output / "scales.e8m0.bin").write_bytes(scales)
    for name, payload in native_payloads.items():
        (output / name).write_bytes(payload)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def load_t4_release(directory: str | Path) -> tuple[T4CacheLoopModel, tuple[int, ...]]:
    source = Path(directory)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("architecture") != RELEASE_ARCHITECTURE or manifest.get("format_version") != 1:
        raise ValueError("unsupported release architecture")
    weights = (source / "weights.bin").read_bytes()
    scales = (source / "scales.e8m0.bin").read_bytes()
    if _hash(weights) != manifest["hashes"]["weights_sha256"] or _hash(scales) != manifest["hashes"]["scales_sha256"]:
        raise ValueError("release hash mismatch")
    config_values = dict(manifest["config"])
    config_values["default_route_ids"] = tuple(config_values["default_route_ids"])
    model = T4CacheLoopModel(T4ModelConfig(**config_values))
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for entry in manifest["tensors"]:
            start, end = entry["offset"], entry["offset"] + entry["nbytes"]
            if entry["format"] == "float16":
                value = torch.frombuffer(bytearray(weights[start:end]), dtype=torch.float16).reshape(entry["shape"])
            else:
                scale_start = entry["scale_offset"]
                scale_end = scale_start + entry["scale_nbytes"]
                packed = MXFP4Tensor(
                    values=torch.frombuffer(bytearray(weights[start:end]), dtype=torch.uint8),
                    scales_e8m0=torch.frombuffer(bytearray(scales[scale_start:scale_end]), dtype=torch.uint8),
                    original_shape=tuple(entry["shape"]),
                    padded_elements=entry["padded_elements"],
                )
                value = unpack_mxfp4(packed)
            parameters[entry["name"]].copy_(value.to(parameters[entry["name"]].dtype))
    return model, tuple(manifest["schedule"]["route_ids"])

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


def _hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def export_t4_release(
    model: T4CacheLoopModel,
    schedule: tuple[int, ...],
    directory: str | Path,
) -> dict:
    catalog = build_pair_route_catalog()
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
    }
    (output / "weights.bin").write_bytes(weights)
    (output / "scales.e8m0.bin").write_bytes(scales)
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

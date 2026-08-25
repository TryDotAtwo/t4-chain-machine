from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .config import ChainConfig
from .model import T4ChainModel
from .program import ProgramBank


ARCHITECTURE = "t4-chain-machine-v1"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def export_model(model: T4ChainModel, directory: str | Path) -> dict:
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    chunks: list[bytes] = []
    tensors: list[dict] = []
    offset = 0
    for name, parameter in sorted(model.named_parameters()):
        packed = parameter.detach().to(device="cpu", dtype=torch.float16).contiguous()
        payload = packed.numpy().tobytes(order="C")
        tensors.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "dtype": "float16",
                "offset": offset,
                "nbytes": len(payload),
            }
        )
        chunks.append(payload)
        offset += len(payload)

    weights = b"".join(chunks)
    tapes = model.programs.to_bytes()
    if len(tapes) != model.config.program_bytes:
        raise ValueError("program bank violates configured payload size")
    manifest = {
        "format_version": 1,
        "architecture": ARCHITECTURE,
        "config": asdict(model.config),
        "opcode": {
            "attention_bits": [0, 2],
            "ffn_bits": [3, 6],
            "residual_scale_bit": 7,
            "residual_scales": [0.5, 1.0],
        },
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "weights_bytes": len(weights),
        "program_bytes": len(tapes),
        "tensors": tensors,
        "hashes": {
            "weights_sha256": _sha256(weights),
            "tapes_sha256": _sha256(tapes),
        },
    }
    (output / "weights.fp16.bin").write_bytes(weights)
    (output / "tapes.bin").write_bytes(tapes)
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def load_export(directory: str | Path, *, device: str | torch.device = "cpu") -> T4ChainModel:
    source = Path(directory)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("architecture") != ARCHITECTURE or manifest.get("format_version") != 1:
        raise ValueError("unsupported export architecture or format version")
    config = ChainConfig(**manifest["config"])
    weights = (source / "weights.fp16.bin").read_bytes()
    tapes = (source / "tapes.bin").read_bytes()
    if _sha256(weights) != manifest["hashes"]["weights_sha256"]:
        raise ValueError("weights hash mismatch")
    if _sha256(tapes) != manifest["hashes"]["tapes_sha256"]:
        raise ValueError("tapes hash mismatch")
    if len(weights) != manifest["weights_bytes"] or len(tapes) != manifest["program_bytes"]:
        raise ValueError("export payload length mismatch")

    model = T4ChainModel(config, ProgramBank.from_bytes(tapes, config))
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for entry in manifest["tensors"]:
            name = entry["name"]
            if name not in parameters:
                raise ValueError(f"unknown tensor in manifest: {name}")
            start = entry["offset"]
            end = start + entry["nbytes"]
            value = torch.frombuffer(bytearray(weights[start:end]), dtype=torch.float16)
            value = value.reshape(entry["shape"])
            if list(parameters[name].shape) != entry["shape"]:
                raise ValueError(f"shape mismatch for tensor: {name}")
            parameters[name].copy_(value.to(dtype=parameters[name].dtype))
    return model.to(device)

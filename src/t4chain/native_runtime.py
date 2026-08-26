from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch


class _ChainCoreArgs(ctypes.Structure):
    _fields_ = [
        *((name, ctypes.c_void_p) for name in (
            "hidden", "step_embeddings", "attention_norms", "q_weights",
            "k_weights", "v_weights", "o_weights", "mlp_norms",
            "gate_packed", "gate_scales", "up_packed", "up_scales",
            "down_packed", "down_scales", "cell_ids", "attention_gates",
            "mlp_gates", "route_embeddings", "step_flags", "route_gates",
            "output",
        )),
        ("parent_count", ctypes.c_int),
        ("sm_count", ctypes.c_int),
        ("step_count", ctypes.c_int),
        ("cell_count", ctypes.c_int),
        ("_alignas16_tail", ctypes.c_uint8 * 8),
    ]


def build_native_library(project: str | Path, output: str | Path, *, arch: str = "sm_75") -> Path:
    project, output = Path(project), Path(output)
    command = [
        "nvcc", "-std=c++17", "-O3", "-lineinfo", f"-arch={arch}", "-shared",
        "-I", str(project / "native" / "include"),
        str(project / "native" / "src" / "chain_core.cu"), "-o", str(output),
    ]
    if sys.platform != "win32":
        command[6:6] = ["-Xcompiler", "-fPIC"]
    subprocess.run(command, check=True)
    return output


def _tensor(payload: bytes, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.frombuffer(bytearray(payload), dtype=dtype).clone().to(device)


@dataclass
class NativeChainCore:
    library: ctypes.CDLL
    tensors: dict[str, torch.Tensor]
    step_count: int
    cell_count: int

    @classmethod
    def load(cls, release: str | Path, library: str | Path, *, device: str = "cuda") -> "NativeChainCore":
        root = Path(release)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        weights, scales = (root / "weights.bin").read_bytes(), (root / "scales.e8m0.bin").read_bytes()
        if hashlib.sha256(weights).hexdigest() != manifest["hashes"]["weights_sha256"]:
            raise ValueError("weights hash mismatch")
        if hashlib.sha256(scales).hexdigest() != manifest["hashes"]["scales_sha256"]:
            raise ValueError("scales hash mismatch")
        entries = {entry["name"]: entry for entry in manifest["tensors"]}
        dev = torch.device(device)

        def weight(name: str) -> bytes:
            entry = entries[name]
            return weights[entry["offset"] : entry["offset"] + entry["nbytes"]]

        def scale(name: str) -> bytes:
            entry = entries[name]
            return scales[entry["scale_offset"] : entry["scale_offset"] + entry["scale_nbytes"]]

        def cells(suffix: str, dtype: torch.dtype) -> torch.Tensor:
            return _tensor(b"".join(weight(f"core.cells.{index}.{suffix}") for index in range(6)), dtype, dev)

        def cell_scales(suffix: str) -> torch.Tensor:
            return _tensor(b"".join(scale(f"core.cells.{index}.{suffix}") for index in range(6)), torch.uint8, dev)

        files = manifest["native_chain_core"]["files"]
        schedule_types = {
            "cell_ids": ("cell_ids.u8.bin", torch.uint8),
            "step_flags": ("step_flags.u8.bin", torch.uint8),
            "step_embeddings": ("step_embeddings.fp16.bin", torch.float16),
            "attention_norms": ("attention_norms.fp16.bin", torch.float16),
            "mlp_norms": ("mlp_norms.fp16.bin", torch.float16),
            "attention_gates": ("attention_gates.f32.bin", torch.float32),
            "mlp_gates": ("mlp_gates.f32.bin", torch.float32),
            "route_embeddings": ("route_embeddings.fp16.bin", torch.float16),
            "route_gates": ("route_gates.f32.bin", torch.float32),
        }
        tensors: dict[str, torch.Tensor] = {}
        for key, (name, dtype) in schedule_types.items():
            payload = (root / name).read_bytes()
            if hashlib.sha256(payload).hexdigest() != files[name]["sha256"]:
                raise ValueError(f"native schedule hash mismatch: {name}")
            tensors[key] = _tensor(payload, dtype, dev)
        for name, suffix in (("q_weights", "q.weight"), ("k_weights", "k.weight"),
                             ("v_weights", "v.weight"), ("o_weights", "o.weight")):
            tensors[name] = cells(suffix, torch.float16)
        for prefix in ("gate", "up", "down"):
            tensors[f"{prefix}_packed"] = cells(f"{prefix}.weight", torch.uint8)
            tensors[f"{prefix}_scales"] = cell_scales(f"{prefix}.weight")

        lib = ctypes.CDLL(str(Path(library).resolve()))
        lib.t4chain_launch_chain_core_abi.argtypes = [ctypes.POINTER(_ChainCoreArgs), ctypes.c_void_p]
        lib.t4chain_launch_chain_core_abi.restype = ctypes.c_int
        return cls(lib, tensors, manifest["native_chain_core"]["step_count"], 6)

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.forward_into(hidden, torch.empty_like(hidden))

    def forward_into(self, hidden: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        if hidden.device.type != "cuda" or hidden.dtype != torch.float16 or hidden.shape[1:] != (4, 64):
            raise ValueError("native chain input must be contiguous CUDA FP16 [B,4,64]")
        if not hidden.is_contiguous():
            raise ValueError("native chain input must be contiguous")
        if output.shape != hidden.shape or output.dtype != hidden.dtype or output.device != hidden.device or not output.is_contiguous():
            raise ValueError("native chain output must match the contiguous input")
        pointer = lambda name: ctypes.c_void_p(self.tensors[name].data_ptr())
        args = _ChainCoreArgs(
            ctypes.c_void_p(hidden.data_ptr()), pointer("step_embeddings"), pointer("attention_norms"),
            pointer("q_weights"), pointer("k_weights"), pointer("v_weights"), pointer("o_weights"),
            pointer("mlp_norms"), pointer("gate_packed"), pointer("gate_scales"),
            pointer("up_packed"), pointer("up_scales"), pointer("down_packed"), pointer("down_scales"),
            pointer("cell_ids"), pointer("attention_gates"), pointer("mlp_gates"),
            pointer("route_embeddings"), pointer("step_flags"), pointer("route_gates"),
            ctypes.c_void_p(output.data_ptr()), hidden.shape[0],
            torch.cuda.get_device_properties(hidden.device).multi_processor_count,
            self.step_count, self.cell_count,
        )
        error = self.library.t4chain_launch_chain_core_abi(
            ctypes.byref(args), ctypes.c_void_p(torch.cuda.current_stream(hidden.device).cuda_stream)
        )
        if error:
            raise RuntimeError(f"native chain launch failed with CUDA error {error}")
        return output


@dataclass
class CapturedNativeFullModel:
    """Allocation-free fixed-batch CUDA Graph wrapper for the hybrid release path."""

    graph: torch.cuda.CUDAGraph
    static_states: torch.Tensor
    static_scores: torch.Tensor

    def __call__(self, states: torch.Tensor) -> torch.Tensor:
        if states.shape != self.static_states.shape or states.dtype != self.static_states.dtype:
            raise ValueError("captured input shape and dtype are fixed")
        if states.device != self.static_states.device or not states.is_contiguous():
            raise ValueError("captured input must be contiguous on the capture device")
        self.static_states.copy_(states)
        self.graph.replay()
        return self.static_scores


@torch.no_grad()
def full_model_with_native_core(
    model, states: torch.Tensor, core: NativeChainCore, *, validate_states: bool = True
) -> torch.Tensor:
    hidden = model._stem(states, validate_states=validate_states)
    for block in model.entry_outer:
        hidden = model._block(block, hidden)
    outer_skip = hidden
    hidden = model.down_outer_middle(hidden)
    for block in model.entry_middle:
        hidden = model._block(block, hidden)
    middle_skip = hidden
    hidden = model.down_middle_core(hidden)
    hidden = core(hidden.to(torch.float16))
    hidden = model.up_core_middle(hidden)
    hidden = model._rescale(hidden + torch.sigmoid(model.middle_skip_logit) * middle_skip, middle_skip)
    for block in model.exit_middle:
        hidden = model._block(block, hidden)
    hidden = model.up_middle_outer(hidden)
    hidden = model._rescale(hidden + torch.sigmoid(model.outer_skip_logit) * outer_skip, outer_skip)
    for block in model.exit_outer:
        hidden = model._block(block, hidden)
    return model.output(model.final_norm(hidden).mean(dim=1))


@torch.no_grad()
def capture_native_full_model(
    model, example_states: torch.Tensor, core: NativeChainCore, *, warmup: int = 3
) -> CapturedNativeFullModel:
    """Capture tokenizer, outer/middle blocks, persistent core and head together."""
    if example_states.device.type != "cuda" or example_states.dtype != torch.long:
        raise ValueError("capture example must be a CUDA int64 tensor")
    model.tokenizer._validate(example_states)
    static_states = example_states.contiguous().clone()
    warmup_stream = torch.cuda.Stream(device=static_states.device)
    warmup_stream.wait_stream(torch.cuda.current_stream(static_states.device))
    with torch.cuda.stream(warmup_stream), torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(warmup):
            full_model_with_native_core(model, static_states, core, validate_states=False)
    torch.cuda.current_stream(static_states.device).wait_stream(warmup_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        static_scores = full_model_with_native_core(model, static_states, core, validate_states=False)
    return CapturedNativeFullModel(graph, static_states, static_scores)

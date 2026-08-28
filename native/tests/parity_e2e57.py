from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

import torch


class MatrixPair(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "qkv", "output", "gate_up", "down", "attention_norm", "mlp_norm"
    )]


class ModelArgs(ctypes.Structure):
    _fields_ = [
        ("states", ctypes.c_void_p), ("scores", ctypes.c_void_p),
        ("parents", ctypes.c_int),
        *((name, ctypes.c_void_p) for name in (
            "local_value_embedding", "piece_projection",
            "piece_position_embedding", "piece_type_embedding", "cls_token",
            "input_norm", "piece_positions", "piece_mask", "piece_types",
            "outer_blocks", "middle_blocks", "core_cells",
            "core_step_embeddings", "core_attention_norms", "core_mlp_norms",
            "core_attention_gates", "core_mlp_gates", "route_cell_ids",
            "route_step_flags", "route_position_embeddings", "route_embeddings",
            "route_attention_norms", "route_mlp_norms", "route_local_gates",
            "route_gates",
        )),
        ("route_step_count", ctypes.c_int),
        *((name, ctypes.c_void_p) for name in (
            "down_outer_middle",
            "down_middle_core", "up_core_middle", "up_middle_outer",
            "final_norm", "output_head",
        )),
        ("middle_skip_gate", ctypes.c_float),
        ("outer_skip_gate", ctypes.c_float),
    ]


class Workspace(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "piece_local", "outer_ping", "outer_pong", "outer_skip",
        "middle_ping", "middle_pong", "middle_skip", "core_ping",
        "core_pong", "route_origin", "normalized", "qkv", "context", "gate_up", "activation",
    )]


def ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if tensor is None else tensor.data_ptr())


def main() -> None:
    source_root = Path(sys.argv[1])
    library_path = Path(sys.argv[2])
    sys.path.insert(0, str(source_root / "src"))
    from t4chain.full_model import T4CacheLoopModel, T4ModelConfig

    torch.manual_seed(1729)
    device = torch.device("cuda")
    parents, tokens, outer, middle, outer_ffn, middle_ffn = 4, 57, 384, 256, 1024, 768
    # Full cache-aware catalog for three physical cells: 66 routes / 234 calls.
    route_ids = tuple(range(66))
    model = T4CacheLoopModel(T4ModelConfig(default_route_ids=route_ids)).to(device=device, dtype=torch.float16).eval()
    states_long = torch.randint(0, 6, (parents, 96), device=device, dtype=torch.int64)
    states = states_long.to(torch.uint8).contiguous()
    scores = torch.empty((parents, 24), device=device, dtype=torch.float16)
    keep: list[torch.Tensor] = []

    def packed(block) -> MatrixPair:
        qkv = torch.cat((block.q.weight, block.k.weight, block.v.weight), dim=0).contiguous()
        gate_up = torch.cat((block.gate.weight, block.up.weight), dim=0).contiguous()
        keep.extend((qkv, gate_up))
        return MatrixPair(ptr(qkv), ptr(block.o.weight), ptr(gate_up),
                          ptr(block.down.weight), ptr(block.norm_a.weight),
                          ptr(block.norm_m.weight))

    outer_blocks = (MatrixPair * 4)(*(packed(block) for block in (*model.entry_outer, *model.exit_outer)))
    middle_blocks = (MatrixPair * 2)(*(packed(block) for block in (*model.entry_middle, *model.exit_middle)))
    core_pairs = []
    for cell in model.core.cells:
        qkv = torch.cat((cell.q.weight, cell.k.weight, cell.v.weight), dim=0).contiguous()
        gate_up = torch.cat((cell.gate.weight, cell.up.weight), dim=0).contiguous()
        keep.extend((qkv, gate_up))
        core_pairs.append(MatrixPair(ptr(qkv), ptr(cell.o.weight), ptr(gate_up),
                                     ptr(cell.down.weight), None, None))
    core_cells = (MatrixPair * 3)(*core_pairs)
    attention_norms = torch.cat(tuple(norm.weight for norm in model.core.base_attention_norms)).contiguous()
    mlp_norms = torch.cat(tuple(norm.weight for norm in model.core.base_mlp_norms)).contiguous()
    step_embeddings = model.core.step_embeddings.contiguous()
    keep.extend((attention_norms, mlp_norms, step_embeddings))
    attention_gates = (ctypes.c_float * 24)(*model.core.base_attention_gates.detach().float().cpu().flatten().tolist())
    mlp_gates = (ctypes.c_float * 24)(*model.core.base_mlp_gates.detach().float().cpu().flatten().tolist())
    route_cells: list[int] = []
    route_flags: list[int] = []
    route_positions: list[torch.Tensor] = []
    route_embeddings: list[torch.Tensor] = []
    route_norms: list[torch.Tensor] = []
    route_local_gates_values: list[float] = []
    route_gate_values: list[float] = []
    zero = torch.zeros(256, device=device, dtype=torch.float16)
    for route_id in route_ids:
        route = model.core.routes[route_id]
        for position, cell_id in enumerate(route.spec.cells):
            final = position + 1 == len(route.spec.cells)
            route_cells.append(cell_id)
            route_flags.append((1 if position == 0 else 0) | (2 if final else 0))
            route_positions.append(route.position_embeddings[position])
            route_embeddings.append(route.route_embedding if position == 0 else zero)
            route_norms.append(route.norm.weight)
            route_local_gates_values.append(float(route.local_transition_gates[position].detach()))
            route_gate_values.append(float(torch.sigmoid(route.route_gate_logit + route.activity_logit).detach()) if final else 0.0)
    route_position_tensor = torch.stack(route_positions).contiguous()
    route_embedding_tensor = torch.stack(route_embeddings).contiguous()
    route_norm_tensor = torch.stack(route_norms).contiguous()
    keep.extend((route_position_tensor, route_embedding_tensor, route_norm_tensor))
    route_cell_array = (ctypes.c_uint8 * len(route_cells))(*route_cells)
    route_flag_array = (ctypes.c_uint8 * len(route_flags))(*route_flags)
    route_local_gate_array = (ctypes.c_float * len(route_cells))(*route_local_gates_values)
    route_gate_array = (ctypes.c_float * len(route_cells))(*route_gate_values)
    positions = model.piece_positions.to(torch.uint8).contiguous()
    mask = model.piece_mask.flatten().to(torch.uint8).contiguous()
    types = model.piece_types.to(torch.uint8).contiguous()
    keep.extend((positions, mask, types))
    args = ModelArgs(
        ptr(states), ptr(scores), parents,
        ptr(model.local_value_embedding.weight), ptr(model.piece_projection.weight),
        ptr(model.piece_position_embedding.weight), ptr(model.piece_type_embedding.weight),
        ptr(model.cls_token), ptr(model.input_norm.weight), ptr(positions), ptr(mask), ptr(types),
        ctypes.cast(outer_blocks, ctypes.c_void_p), ctypes.cast(middle_blocks, ctypes.c_void_p),
        ctypes.cast(core_cells, ctypes.c_void_p), ptr(step_embeddings), ptr(attention_norms),
        ptr(mlp_norms), ctypes.cast(attention_gates, ctypes.c_void_p),
        ctypes.cast(mlp_gates, ctypes.c_void_p),
        ctypes.cast(route_cell_array, ctypes.c_void_p), ctypes.cast(route_flag_array, ctypes.c_void_p),
        ptr(route_position_tensor), ptr(route_embedding_tensor), ptr(route_norm_tensor), ptr(route_norm_tensor),
        ctypes.cast(route_local_gate_array, ctypes.c_void_p), ctypes.cast(route_gate_array, ctypes.c_void_p),
        len(route_cells), ptr(model.down_outer_middle.weight),
        ptr(model.down_middle_core.weight), ptr(model.up_core_middle.weight),
        ptr(model.up_middle_outer.weight), ptr(model.final_norm.weight), ptr(model.output.weight),
        float(torch.sigmoid(model.middle_skip_logit).detach()),
        float(torch.sigmoid(model.outer_skip_logit).detach()),
    )
    def empty(*shape: int) -> torch.Tensor:
        tensor = torch.empty(shape, device=device, dtype=torch.float16)
        keep.append(tensor)
        return tensor
    rows = parents * tokens
    workspace_tensors = (
        empty(parents * 56, 3 * outer), empty(rows, outer), empty(rows, outer),
        empty(rows, outer), empty(rows, middle), empty(rows, middle), empty(rows, middle),
        empty(rows, middle), empty(rows, middle), empty(rows, middle), empty(rows, outer),
        empty(rows, outer + 64), empty(rows, outer), empty(rows, outer_ffn),
        empty(rows, outer_ffn),
    )
    workspace = Workspace(*(ptr(tensor) for tensor in workspace_tensors))
    library = ctypes.CDLL(str(library_path))
    launch = library.t4chain_launch_e2e57_abi
    launch.argtypes = [ctypes.POINTER(ModelArgs), ctypes.POINTER(Workspace), ctypes.c_void_p]
    launch.restype = ctypes.c_int
    error = launch(ctypes.byref(args), ctypes.byref(workspace),
                   ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if error:
        raise RuntimeError(f"native launch returned CUDA error {error}")
    torch.cuda.synchronize()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        reference = model(states_long)
    difference = (scores.float() - reference.float()).abs()
    result = {
        "max_abs_error": float(difference.max()),
        "mean_abs_error": float(difference.mean()),
        "native_checksum": float(scores.float().sum()),
        "reference_checksum": float(reference.float().sum()),
        "finite": bool(torch.isfinite(scores).all()),
        "route_ids": list(route_ids),
        "route_cell_calls": len(route_cells),
    }
    print(json.dumps(result, indent=2))
    Path("/kaggle/working/e2e57_parity.json").write_text(json.dumps(result, indent=2))
    if not result["finite"] or result["max_abs_error"] > 0.2:
        raise SystemExit(3)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
from pathlib import Path

import torch


LOCALITY_SYMBOLS = frozenset({
    "t4chain_launch_e2e57_core_tiled_abi",
    "t4chain_launch_e2e57_core_compact_abi",
    "t4chain_launch_e2e57_core_compact64_abi",
})
PACKED_GATEUP_SYMBOL = "t4chain_e2e57_launch_packed_gateup"
OUTPUT_NORM_SYMBOL = "t4chain_e2e57_launch_output_norm"
DOWN_NEXT_NORM_SYMBOL = "t4chain_e2e57_launch_down_next_norm"
DOWN_ROUTE_MIX_SYMBOL = "t4chain_e2e57_launch_down_route_mix"
DOWN_ROUTE_MIX_NEXT_START_SYMBOL = "t4chain_e2e57_launch_down_route_mix_next_start"
DOWN_ROUTE_MIX_NEXT_START_K16_SYMBOL = (
    "t4chain_e2e57_launch_down_route_mix_next_start_k16"
)
DOWN_FUSED_K16_256_SYMBOL = "t4chain_e2e57_launch_down_fused_k16_256"
QKV_N128_SYMBOL = "t4chain_e2e57_launch_qkv_n128"
PACKED_GATEUP_SYMBOLS = frozenset({
    PACKED_GATEUP_SYMBOL, OUTPUT_NORM_SYMBOL, DOWN_NEXT_NORM_SYMBOL,
    DOWN_ROUTE_MIX_SYMBOL, DOWN_ROUTE_MIX_NEXT_START_SYMBOL,
    DOWN_ROUTE_MIX_NEXT_START_K16_SYMBOL, DOWN_FUSED_K16_256_SYMBOL,
    QKV_N128_SYMBOL,
})


def compare_scores(
    native: torch.Tensor,
    reference: torch.Tensor,
    *,
    max_abs_error: float = 0.025,
    max_relative_l2_error: float = 0.025,
    min_cosine_similarity: float = 0.999,
) -> dict:
    """Numerical smoke gates fixed before the run, not trained/search quality.

    Maximum pointwise relative error is diagnostic because costs can be near
    zero. Relative L2 and cosine are gated instead. Cost top-1 means argmin.
    """
    if native.shape != reference.shape or native.ndim != 2 or native.shape[0] == 0 or native.shape[1] < 2:
        raise ValueError("scores must have matching nonempty [parents, actions>=2] shapes")
    if not math.isfinite(max_abs_error) or max_abs_error <= 0:
        raise ValueError("max_abs_error must be finite and positive")
    if not math.isfinite(max_relative_l2_error) or max_relative_l2_error <= 0:
        raise ValueError("max_relative_l2_error must be finite and positive")
    if not math.isfinite(min_cosine_similarity) or not -1 <= min_cosine_similarity <= 1:
        raise ValueError("min_cosine_similarity must be in [-1, 1]")
    # Only 4x24 costs in the standard smoke; CPU FP64 keeps reporting stable.
    native = native.detach().to(device="cpu", dtype=torch.float64)
    reference = reference.detach().to(device="cpu", dtype=torch.float64)
    native_finite = bool(torch.isfinite(native).all())
    reference_finite = bool(torch.isfinite(reference).all())
    failures: list[str] = []
    result = {
        "finite": native_finite and reference_finite,
        "native_finite": native_finite,
        "reference_finite": reference_finite,
        "native_nonzero_rows": int((native != 0).any(dim=1).sum()) if native_finite else None,
        "reference_nonzero_rows": int((reference != 0).any(dim=1).sum()) if reference_finite else None,
        "native_checksum": float(native.sum()) if native_finite else None,
        "reference_checksum": float(reference.sum()) if reference_finite else None,
        "max_abs_error": None,
        "mean_abs_error": None,
        "rms_error": None,
        "relative_l2_error": None,
        "max_relative_error": None,
        "relative_error_denominator_floor": 1e-6,
        "cosine_similarity": None,
        "top1_agreement": None,
        "reference_top1_margins": None,
        "stable_top1_rows": None,
        "stable_top1_mismatches": None,
        "thresholds": {
            "max_abs_error": max_abs_error,
            "max_relative_l2_error": max_relative_l2_error,
            "min_cosine_similarity": min_cosine_similarity,
        },
        "passed": False,
        "failures": failures,
    }
    for name, finite in (("native", native_finite), ("reference", reference_finite)):
        if not finite:
            failures.append(f"{name}_nonfinite")
        elif result[f"{name}_nonzero_rows"] == 0:
            failures.append(f"{name}_zero_output")
        elif result[f"{name}_nonzero_rows"] != native.shape[0]:
            failures.append(f"{name}_zero_rows")
    if not result["finite"]:
        # None, rather than NaN/Infinity, keeps failure reports valid JSON.
        return result
    difference = (native - reference).abs()
    reference_norm = float(torch.linalg.vector_norm(reference))
    native_norm = float(torch.linalg.vector_norm(native))
    best_two = reference.topk(2, dim=1, largest=False).values
    margins = best_two[:, 1] - best_two[:, 0]
    top1_equal = native.argmin(dim=1) == reference.argmin(dim=1)
    stable = margins > 2 * difference.amax(dim=1)
    result.update({
        "max_abs_error": float(difference.max()),
        "mean_abs_error": float(difference.mean()),
        "rms_error": float(difference.square().mean().sqrt()),
        "relative_l2_error": float(torch.linalg.vector_norm(difference)) / reference_norm if reference_norm else None,
        "max_relative_error": float((difference / reference.abs().clamp_min(1e-6)).max()),
        "cosine_similarity": float((native * reference).sum()) / (native_norm * reference_norm) if native_norm and reference_norm else None,
        "top1_agreement": float(top1_equal.double().mean()),
        "reference_top1_margins": margins.tolist(),
        "stable_top1_rows": int(stable.sum()),
        "stable_top1_mismatches": int((stable & ~top1_equal).sum()),
    })
    if result["max_abs_error"] > max_abs_error:
        failures.append("absolute_error")
    if result["relative_l2_error"] is None or result["relative_l2_error"] > max_relative_l2_error:
        failures.append("relative_l2_error")
    if result["cosine_similarity"] is None or result["cosine_similarity"] < min_cosine_similarity:
        failures.append("cosine_similarity")
    result["passed"] = not failures
    return result


def reference_pair(model: torch.nn.Module, states: torch.Tensor, *, rms_eps: float) -> tuple:
    """Evaluate the unmodified reference, then a named native-epsilon oracle.

    Change ONLY nn.RMSNorm.eps on this temporary test model and always restore
    it. Route/skip manual RMS restoration remains at the source's 1e-6.
    """
    if not math.isfinite(rms_eps) or rms_eps <= 0:
        raise ValueError("rms_eps must be finite and positive")
    norms = [module for module in model.modules() if isinstance(module, torch.nn.RMSNorm)]
    original_eps = [module.eps for module in norms]
    counts: dict[str, int] = {}
    for eps in original_eps:
        counts[str(eps)] = counts.get(str(eps), 0) + 1
    with torch.inference_mode():
        raw = model(states)
        try:
            for module in norms:
                module.eps = rms_eps
            native_epsilon = model(states)
        finally:
            for module, eps in zip(norms, original_eps):
                module.eps = eps
    return raw, native_epsilon, {
        "oracle_name": "native_epsilon",
        "native_rms_eps": rms_eps,
        "raw_rms_eps_counts": counts,
        "rmsnorm_module_count": len(norms),
        "manual_rescale_eps": 1e-6,
        "changed_only": "nn.RMSNorm.eps on the temporary reference; restored after evaluation",
        "native_source_rms_eps": 1e-5,
        "matches_native_source_eps": rms_eps == 1e-5,
    }


def parity_report(native: torch.Tensor, raw_default: torch.Tensor,
                  native_epsilon: torch.Tensor, **thresholds) -> dict:
    raw = compare_scores(native, raw_default, **thresholds)
    selected = compare_scores(native, native_epsilon, **thresholds)
    if not selected["passed"]:
        status = "parity_failed"
    elif raw["passed"]:
        status = "parity_native_epsilon_and_raw_default"
    else:
        status = "parity_native_epsilon_only"
    return {
        **selected,  # Legacy flat metrics explicitly refer to selected oracle.
        "status": status,
        "selected_reference": "native_epsilon",
        "native_epsilon_parity_pass": selected["passed"],
        "raw_default_parity_pass": raw["passed"],
        "references": {"raw_default": raw, "native_epsilon": selected},
        "gate_scope": "pre-run numerical smoke thresholds; not trained or search-quality evidence",
    }


def compare_native_exact(candidate: torch.Tensor, baseline: torch.Tensor) -> dict:
    """Locality changes keep FP16 arithmetic: require bytes, not tolerances.

    Preserve the original dtype while inspecting bytes, including signed zero.
    Numerical metrics remain diagnostic; matching NaNs or zero rows cannot pass.
    """
    if candidate.dtype != baseline.dtype:
        raise ValueError("byte-exact comparison requires identical score dtypes")
    result = compare_scores(candidate, baseline)
    candidate_bytes = candidate.detach().cpu().contiguous().view(torch.uint8).reshape(-1, candidate.element_size())
    baseline_bytes = baseline.detach().cpu().contiguous().view(torch.uint8).reshape(-1, baseline.element_size())
    mismatches = candidate_bytes != baseline_bytes
    result.update({
        "required": "finite_nonzero_byte_exact",
        "score_dtype": str(candidate.dtype),
        "byte_exact": not bool(mismatches.any()),
        "mismatched_bytes": int(mismatches.sum()),
        "mismatched_values": int(mismatches.any(dim=1).sum()),
    })
    if not result["byte_exact"]:
        result["failures"].append("native_byte_mismatch")
    result["passed"] = not result["failures"]
    return result


def add_native_comparison(report: dict, candidate: torch.Tensor,
                          baseline: torch.Tensor, *, symbol: str) -> None:
    comparison = compare_native_exact(candidate, baseline)
    comparison["baseline_symbol"] = symbol
    report["native_comparison"] = comparison
    report["native_comparison_pass"] = comparison["passed"]
    if not comparison["passed"]:
        report["passed"] = False
        report["status"] = "parity_failed_native_comparison"
        # Flat fields and the epsilon-oracle report originally share the list.
        report["failures"] = [*report["failures"], *comparison["failures"]]


def locality_layout(parents: int, tile_parents: int) -> dict:
    if parents <= 0 or tile_parents <= 0:
        raise ValueError("parents and tile_parents must be positive")
    return {
        "tile_parents": tile_parents,
        "tile_count": (parents + tile_parents - 1) // tile_parents,
        "tail_parents": parents % tile_parents or min(parents, tile_parents),
        "has_partial_tile": parents % tile_parents != 0,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nonzero full-route numerical parity; raw and native-epsilon oracles reported separately.")
    parser.add_argument("source_root", type=Path)
    parser.add_argument("library_path", type=Path)
    parser.add_argument("launch_symbol", nargs="?", default="t4chain_launch_e2e57_abi")
    parser.add_argument("output_name", nargs="?", default="e2e57_parity.json")
    parser.add_argument("--parents", type=int, default=4)
    parser.add_argument("--tile-parents", type=int, help="Positive parent tile, required for core_tiled/core_compact ABI symbols")
    parser.add_argument("--compare-native-symbol", default=None, help="Run this native symbol with identical weights/states into separate scores; require finite nonzero byte equality")
    parser.add_argument("--rms-eps", type=float, default=1e-5, help="Explicit nn.RMSNorm epsilon for the named native_epsilon oracle; manual rescale unchanged")
    parser.add_argument("--max-abs-error", type=float, default=0.025)
    parser.add_argument("--max-relative-l2-error", type=float, default=0.025)
    parser.add_argument("--min-cosine-similarity", type=float, default=0.999)
    args = parser.parse_args(argv)
    if args.parents <= 0:
        parser.error("--parents must be positive")
    if args.tile_parents is not None and args.tile_parents <= 0:
        parser.error("--tile-parents must be positive")
    if (args.launch_symbol in LOCALITY_SYMBOLS or args.compare_native_symbol in LOCALITY_SYMBOLS) and args.tile_parents is None:
        parser.error("--tile-parents is required for locality ABI symbols")
    if not math.isfinite(args.rms_eps) or args.rms_eps <= 0:
        parser.error("--rms-eps must be finite and positive")
    if not math.isfinite(args.max_abs_error) or args.max_abs_error <= 0:
        parser.error("--max-abs-error must be finite and positive")
    if not math.isfinite(args.max_relative_l2_error) or args.max_relative_l2_error <= 0:
        parser.error("--max-relative-l2-error must be finite and positive")
    if not math.isfinite(args.min_cosine_similarity) or not -1 <= args.min_cosine_similarity <= 1:
        parser.error("--min-cosine-similarity must be in [-1, 1]")
    return args


def resolve_report_path(output_name: str, *, kaggle_working: Path = Path("/kaggle/working")) -> Path:
    output_path = Path(output_name)
    if not output_path.is_absolute() and output_path.parent == Path(".") and kaggle_working.is_dir():
        return kaggle_working / output_path
    return output_path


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


def pack_core_gateup(planar: torch.Tensor) -> torch.Tensor:
    """Offline permutation: column-major Kx2F columns become g0,u0,g1,u1.

    PyTorch stores the transposed [2F,K] weights contiguously. No arithmetic or
    dtype conversion is permitted, so every original FP16 bit is retained.
    """
    if planar.shape != (1536, 256) or planar.dtype != torch.float16:
        raise ValueError("packed core GateUp requires FP16 [1536, 256] weights")
    return planar.reshape(2, 768, 256).transpose(0, 1).contiguous().reshape(1536, 256)


def prepare_native_model(symbol: str, planar: ModelArgs,
                         core_gateup: list[torch.Tensor]) -> tuple[ModelArgs, tuple, dict]:
    """Clone only descriptors; keep original mathematical weights for control.

    The returned owners must outlive native work. Middle has the same D/F as
    core but deliberately retains planar weights and its original descriptor.
    """
    candidate = ModelArgs.from_buffer_copy(planar)
    metadata = {
        "core_gate_up_layout": "planar_gate_then_up",
        "middle_gate_up_layout": "planar_gate_then_up",
        "outer_gate_up_layout": "planar_gate_then_up",
        "packed_core_cells": 0,
        "packing": None,
        "fallback": False,
        "core_output_norm_fused": symbol in {
            OUTPUT_NORM_SYMBOL, DOWN_NEXT_NORM_SYMBOL, DOWN_ROUTE_MIX_SYMBOL,
            DOWN_ROUTE_MIX_NEXT_START_SYMBOL,
            DOWN_ROUTE_MIX_NEXT_START_K16_SYMBOL,
            DOWN_FUSED_K16_256_SYMBOL, QKV_N128_SYMBOL},
        "core_down_next_norm_fused_transitions": (
            191 if symbol in {DOWN_NEXT_NORM_SYMBOL, DOWN_ROUTE_MIX_SYMBOL,
                               DOWN_ROUTE_MIX_NEXT_START_SYMBOL,
                               DOWN_ROUTE_MIX_NEXT_START_K16_SYMBOL,
                               DOWN_FUSED_K16_256_SYMBOL, QKV_N128_SYMBOL} else 0),
        "core_down_route_mix_fused_endpoints": (
            66 if symbol in {DOWN_ROUTE_MIX_SYMBOL,
                              DOWN_ROUTE_MIX_NEXT_START_SYMBOL,
                              DOWN_ROUTE_MIX_NEXT_START_K16_SYMBOL,
                              DOWN_FUSED_K16_256_SYMBOL, QKV_N128_SYMBOL} else 0),
        "core_down_route_mix_next_start_fused_transitions": (
            65 if symbol in {DOWN_ROUTE_MIX_NEXT_START_SYMBOL,
                             DOWN_ROUTE_MIX_NEXT_START_K16_SYMBOL,
                             DOWN_FUSED_K16_256_SYMBOL, QKV_N128_SYMBOL} else 0),
        "core_down_next_norm_k16_transitions": (
            191 if symbol == DOWN_FUSED_K16_256_SYMBOL else 0),
        "core_down_route_mix_next_start_k16_transitions": (
            65 if symbol in {DOWN_ROUTE_MIX_NEXT_START_K16_SYMBOL,
                             DOWN_FUSED_K16_256_SYMBOL} else 0),
        "core_qkv_n128_calls": 258 if symbol == QKV_N128_SYMBOL else 0,
    }
    if symbol not in PACKED_GATEUP_SYMBOLS:
        return candidate, (), metadata
    if len(core_gateup) != 3 or not planar.core_cells:
        raise ValueError("packed core requires three planar core weights and descriptors")
    packed_weights = tuple(pack_core_gateup(weight) for weight in core_gateup)
    array_type = MatrixPair * 3
    core_cells = array_type.from_buffer_copy(ctypes.string_at(planar.core_cells, ctypes.sizeof(array_type)))
    for descriptor, weight in zip(core_cells, packed_weights):
        descriptor.gate_up = ptr(weight)
    candidate.core_cells = ctypes.cast(core_cells, ctypes.c_void_p)
    metadata.update({
        "core_gate_up_layout": "interleaved_g0_u0_g1_u1",
        "packed_core_cells": 3,
        "packing": "offline_bit_preserving_permutation",
        "width": 256,
        "ffn": 768,
    })
    return candidate, (*packed_weights, core_cells), metadata


def launch_native(library, symbol: str, model: ModelArgs, workspace: Workspace,
                  *, stream: int, tile_parents: int | None = None) -> int:
    launch = getattr(library, symbol)
    pointer_types = [ctypes.POINTER(ModelArgs), ctypes.POINTER(Workspace)]
    launch.restype = ctypes.c_int
    if symbol in LOCALITY_SYMBOLS:
        if tile_parents is None or tile_parents <= 0:
            raise ValueError("locality ABI requires positive tile_parents")
        launch.argtypes = [*pointer_types, ctypes.c_int, ctypes.c_void_p]
        return launch(ctypes.byref(model), ctypes.byref(workspace),
                      tile_parents, ctypes.c_void_p(stream))
    launch.argtypes = [*pointer_types, ctypes.c_void_p]
    return launch(ctypes.byref(model), ctypes.byref(workspace), ctypes.c_void_p(stream))


def main() -> None:
    options = parse_args()
    source_root = options.source_root
    library_path = options.library_path
    launch_symbol = options.launch_symbol
    sys.path.insert(0, str(source_root / "src"))
    from t4chain.full_model import T4CacheLoopModel, T4ModelConfig

    torch.manual_seed(1729)
    device = torch.device("cuda")
    parents, tokens, outer, middle, outer_ffn, middle_ffn = options.parents, 57, 384, 256, 1024, 768
    # Full cache-aware catalog for three physical cells: 66 routes / 234 calls.
    route_ids = tuple(range(66))
    model = T4CacheLoopModel(T4ModelConfig(default_route_ids=route_ids)).to(device=device, dtype=torch.float16).eval()
    states_long = torch.randint(0, 6, (parents, 96), device=device, dtype=torch.int64)
    states = states_long.to(torch.uint8).contiguous()
    # A skipped tail/write must fail finite checks instead of inheriting data.
    scores = torch.full((parents, 24), float("nan"), device=device, dtype=torch.float16)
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
    core_gateup = []
    for cell in model.core.cells:
        qkv = torch.cat((cell.q.weight, cell.k.weight, cell.v.weight), dim=0).contiguous()
        gate_up = torch.cat((cell.gate.weight, cell.up.weight), dim=0).contiguous()
        keep.extend((qkv, gate_up))
        core_gateup.append(gate_up)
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
    stream = torch.cuda.current_stream().cuda_stream
    candidate_args, candidate_owners, weight_layout = prepare_native_model(launch_symbol, args, core_gateup)
    error = launch_native(library, launch_symbol, candidate_args, workspace,
                          stream=stream, tile_parents=options.tile_parents)
    if error:
        raise RuntimeError(f"native launch returned CUDA error {error}")
    torch.cuda.synchronize()
    native_baseline = None
    comparison_weight_layout = None
    if options.compare_native_symbol:
        native_baseline = torch.full_like(scores, float("nan"))
        comparison_args, comparison_owners, comparison_weight_layout = prepare_native_model(
            options.compare_native_symbol, args, core_gateup
        )
        comparison_args.scores = ptr(native_baseline)
        error = launch_native(library, options.compare_native_symbol,
                              comparison_args, workspace, stream=stream,
                              tile_parents=options.tile_parents)
        if error:
            raise RuntimeError(f"native comparison launch returned CUDA error {error}")
        torch.cuda.synchronize()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        raw_reference, native_epsilon_reference, rms_contract = reference_pair(
            model, states_long, rms_eps=options.rms_eps
        )
    result = parity_report(
        scores, raw_reference, native_epsilon_reference,
        max_abs_error=options.max_abs_error,
        max_relative_l2_error=options.max_relative_l2_error,
        min_cosine_similarity=options.min_cosine_similarity,
    )
    result["native_comparison"] = None
    result["native_comparison_pass"] = None
    if native_baseline is not None:
        add_native_comparison(result, scores, native_baseline,
                              symbol=options.compare_native_symbol)
    result.update({
        "rms_contract": rms_contract,
        "route_ids": list(route_ids),
        "route_cell_calls": len(route_cells),
        "base_cell_calls": 24,
        "total_core_calls": 24 + len(route_cells),
        "parents": parents,
        "locality": locality_layout(parents, options.tile_parents) if launch_symbol in LOCALITY_SYMBOLS else None,
        "tokens": tokens,
        "seed": 1729,
        "launch_symbol": launch_symbol,
        "weight_layout": weight_layout,
        "comparison_weight_layout": comparison_weight_layout,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(),
        "fixture": "random nonzero initialization and random colours; not a trained checkpoint or legal-scramble quality test",
    })
    report_text = json.dumps(result, indent=2, allow_nan=False)
    print(report_text)
    output_path = resolve_report_path(options.output_name)
    output_path.write_text(report_text + "\n", encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()

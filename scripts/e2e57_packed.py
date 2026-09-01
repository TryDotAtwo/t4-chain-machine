"""Paired full66 packed-GateUp and core epilogue CUDA Graph experiments.

Offline packing and output copies are outside CUDA-event timings. Synthetic
nonzero fixtures are numerical diagnostics, not trained model quality evidence.
Per-pass pairs are retained; neither pooled batch optima nor measured DRAM
traffic are inferred. External telemetry can perturb execution.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time

_spec = importlib.util.spec_from_file_location(
    "e2e57_packed_monitor", Path(__file__).with_name("e2e57_locality.py"))
monitor = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(monitor)
common = monitor.common
VARIANTS = ("half2", "packed_gateup")
EXPERIMENT_VARIANTS = {"packed_gateup": VARIANTS,
                       "output_norm": ("packed_gateup", "output_norm"),
                       "down_next_norm": ("output_norm", "down_next_norm"),
                       "down_route_mix": ("down_next_norm", "down_route_mix"),
                       "down_route_mix_next_start": (
                           "down_route_mix", "down_route_mix_next_start"),
                       "down_route_mix_next_start_k16": (
                           "down_route_mix_next_start",
                           "down_route_mix_next_start_k16"),
                       "down_fused_k16_256": (
                           "down_route_mix_next_start",
                           "down_fused_k16_256"),
                       "qkv_n128": (
                           "down_route_mix_next_start", "qkv_n128")}
PHASES = ("eager", "captured", "final")


def experiment_variants(experiment):
    if not isinstance(experiment, str) or experiment not in EXPERIMENT_VARIANTS:
        raise ValueError(f"unknown paired experiment: {experiment!r}")
    return EXPERIMENT_VARIANTS[experiment]


def parse_run(text, *, expected_parents, expected_samples, expected_warmup, returncode=0,
              expected_experiment="packed_gateup"):
    variants = experiment_variants(expected_experiment)
    if returncode != 0:
        raise ValueError(f"benchmark exit code {returncode}")
    metadata, samples = None, []
    checks = {phase: {} for phase in PHASES}
    for line in text.splitlines():
        line = line.strip()
        if not line or not line.startswith(("{", "[")):
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("JSON records must be objects")
        kind = row.get("type")
        if kind == "metadata":
            if metadata is not None:
                raise ValueError("duplicate metadata")
            expected = {"parents": expected_parents, "samples": expected_samples,
                        "warmup": expected_warmup, "seed": 1729, "base_calls": 24,
                        "routes": 66, "route_calls": 234, "total_core_calls": 258,
                        "packed_core_cells": 3, "tile_parents": 0}
            if expected_experiment in {"output_norm", "down_next_norm", "down_route_mix",
                                        "down_route_mix_next_start",
                                        "down_route_mix_next_start_k16",
                                        "down_fused_k16_256", "qkv_n128"}:
                expected["fused_core_output_norm_calls"] = 258
            if expected_experiment in {"down_next_norm", "down_route_mix",
                                        "down_route_mix_next_start",
                                        "down_route_mix_next_start_k16",
                                        "down_fused_k16_256", "qkv_n128"}:
                expected["fused_core_down_next_norm_transitions"] = 191
            if expected_experiment in {"down_route_mix", "down_route_mix_next_start",
                                        "down_route_mix_next_start_k16",
                                        "down_fused_k16_256", "qkv_n128"}:
                expected["fused_core_down_route_mix_endpoints"] = 66
            if expected_experiment in {"down_route_mix_next_start",
                                        "down_route_mix_next_start_k16",
                                        "down_fused_k16_256", "qkv_n128"}:
                expected["fused_core_down_route_mix_next_start_transitions"] = 65
            if expected_experiment == "down_route_mix_next_start_k16":
                expected["fused_core_down_route_mix_next_start_k16_transitions"] = 65
            if expected_experiment == "down_fused_k16_256":
                expected["fused_core_down_next_norm_k16_transitions"] = 191
                expected["fused_core_down_route_mix_next_start_k16_transitions"] = 65
            if expected_experiment == "qkv_n128":
                expected["core_qkv_n128_calls"] = 258
            for name, wanted in expected.items():
                if common._integer(row.get(name), name) != wanted:
                    raise ValueError(f"unexpected {name}")
            for name, wanted in (("experiment", expected_experiment),
                                 ("weight_mode", "deterministic_nonzero"),
                                 ("state_mode", "synthetic_nonzero"),
                                 ("weight_layout", "core_gate_up_interleaved_g_u")):
                if row.get(name) != wanted:
                    raise ValueError(f"unexpected {name}")
            if row.get("traffic_counters_measured") is not False:
                raise ValueError("this experiment does not measure traffic counters")
            if row.get("packing_in_timed_region") is not False:
                raise ValueError("offline packing must be excluded from timings")
            if (str(row.get("cc")) not in ("7.5", "75")
                    or not isinstance(row.get("gpu"), str) or not row["gpu"].strip()):
                raise ValueError("T4/SM75 GPU metadata required")
            for name in ("workspace_bytes", "allocated_bytes", "l2_bytes", "driver_version", "runtime_version"):
                common._integer(row.get(name), name, 1)
            metadata = row
            continue
        if metadata is None:
            raise ValueError("record before metadata")
        variant = row.get("variant")
        if variant not in variants:
            raise ValueError("unknown variant")
        if kind == "check":
            phase = row.get("phase")
            if phase not in PHASES or variant in checks[phase]:
                raise ValueError("unknown or duplicate check phase/variant")
            if phase != "final" and samples:
                raise ValueError("pre-timing check appears after timing began")
            if phase == "final" and len(samples) != 2 * expected_samples:
                raise ValueError("final check before all timing samples")
            if any(row.get(key) is not True for key in ("finite", "nonzero_rows", "bitwise_equal_control")):
                raise ValueError("finite/nonzero/byte-exact output check failed")
            common._number(row.get("max_abs_score"), "max_abs_score", positive=True)
            common._number(row.get("checksum"), "checksum")
            if expected_experiment in {"output_norm", "down_next_norm", "down_route_mix",
                                        "down_route_mix_next_start",
                                        "down_route_mix_next_start_k16",
                                        "down_fused_k16_256", "qkv_n128"} and phase == "captured":
                for name in ("graph_nodes", "graph_kernel_nodes"):
                    common._integer(row.get(name), name, 1)
                if row["graph_kernel_nodes"] > row["graph_nodes"]:
                    raise ValueError("kernel nodes exceed total graph nodes")
            checks[phase][variant] = row
        elif kind == "sample":
            if any(set(checks[p]) != set(variants) for p in PHASES[:2]) or checks["final"]:
                raise ValueError("samples require completed eager and captured checks")
            index = common._integer(row.get("sample"), "sample")
            if index >= expected_samples or common._integer(row.get("parents"), "parents", 1) != expected_parents:
                raise ValueError("sample identity mismatch")
            common._number(row.get("ms"), "ms", positive=True)
            begin = common._number(row.get("start_unix_seconds"), "start_unix_seconds", positive=True)
            end = common._number(row.get("end_unix_seconds"), "end_unix_seconds", positive=True)
            if end < begin:
                raise ValueError("reversed sample timestamps")
            samples.append(row)
        else:
            raise ValueError(f"unexpected record type: {kind!r}")
    expected = [(i, v) for i in range(expected_samples)
                for v in (variants if i % 2 == 0 else variants[::-1])]
    if [(r["sample"], r["variant"]) for r in samples] != expected:
        raise ValueError("missing, duplicate, or nonalternating timing samples")
    if metadata is None or any(set(checks[p]) != set(variants) for p in PHASES):
        raise ValueError("missing metadata or phase checks")
    if expected_experiment in {"output_norm", "down_next_norm", "down_route_mix",
                                "down_route_mix_next_start",
                                "down_route_mix_next_start_k16",
                                "down_fused_k16_256", "qkv_n128"}:
        control, candidate = (checks["captured"][v] for v in variants)
        expected_reduction = {"output_norm": 258, "down_next_norm": 191,
                              "down_route_mix": 66,
                               "down_route_mix_next_start": 65,
                               "down_route_mix_next_start_k16": 0,
                               "down_fused_k16_256": 0,
                               "qkv_n128": 0}[expected_experiment]
        if any(control[name] - candidate[name] != expected_reduction
               for name in ("graph_nodes", "graph_kernel_nodes")):
            raise ValueError(f"{expected_experiment} must remove exactly {expected_reduction} core kernel/graph nodes")
    return {"metadata": metadata, "samples": samples, "checks": checks}


def summarize_run(parsed):
    variants = experiment_variants(parsed["metadata"]["experiment"])
    result = {"metadata": parsed["metadata"], "checks": parsed["checks"],
              "raw_samples": parsed["samples"], "variants": {}, "hbm_traffic": "not_measured",
              "not_trained_quality_evidence": True, "percentile_method": "linear (n-1)*q",
              "useful_flops_per_parent": common.useful_flops_per_parent(),
              "flops_convention": common.__doc__}
    times = {}
    parents = parsed["metadata"]["parents"]
    for variant in variants:
        values = [r["ms"] for r in parsed["samples"] if r["variant"] == variant]
        times[variant] = values
        median = common._percentile(values, 0.5)
        result["variants"][variant] = {"sample_ms": values, "count": len(values), "p50_ms": median,
            "p95_ms": common._percentile(values, 0.95), "min_ms": min(values), "max_ms": max(values),
            "parents_per_second": parents * 1000 / median,
            "useful_tflops_per_second": common.useful_flops_per_parent() * parents / (median * 1e9)}
    control, candidate = variants
    ratios = [a / b for a, b in zip(times[control], times[candidate])]
    result[f"paired_{control}_over_{candidate}"] = {"ratios": ratios,
        "p50": common._percentile(ratios, 0.5), "p95": common._percentile(ratios, 0.95),
        "interpretation": f">1 means {candidate} is faster than ordinary full-batch {control}"}
    if parsed["metadata"]["experiment"] in {"output_norm", "down_next_norm", "down_route_mix",
                                                "down_route_mix_next_start",
                                                 "down_route_mix_next_start_k16",
                                                 "down_fused_k16_256", "qkv_n128"}:
        captured = parsed["checks"]["captured"]
        result["graph_node_reduction"] = captured[control]["graph_nodes"] - captured[candidate]["graph_nodes"]
        result["graph_kernel_node_reduction"] = captured[control]["graph_kernel_nodes"] - captured[candidate]["graph_kernel_nodes"]
    return result


def run_packed(*, binary, output, batches, samples=6, warmup=3, passes=2,
               source_root=None, telemetry_interval=1.0, experiment="packed_gateup"):
    experiment_variants(experiment)
    common._integer(samples, "samples", 2)
    common._integer(warmup, "warmup", 1)
    common._number(telemetry_interval, "telemetry_interval", positive=True)
    plan = common.run_plan(batches, passes)
    if samples > 100 or warmup > 100 or any(b > 4096 for b in batches):
        raise ValueError("native bounds: parents<=4096, samples/warmup<=100")
    binary = Path(binary).resolve(strict=True)
    root = Path(source_root).resolve() if source_root else Path(__file__).resolve().parents[1]
    fingerprints = common._fingerprints(binary, root)
    for name in ("scripts/e2e57_packed.py", "scripts/e2e57_locality.py", "scripts/e2e57_sweep.py"):
        fingerprints["sources"][name] = common._fingerprint(root / name)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": 1, "status": "running", "experiment": experiment,
        "started_utc": datetime.now(timezone.utc).isoformat(), "fingerprints": fingerprints,
        "requested": {"batches": batches, "samples": samples, "warmup": warmup, "passes": passes},
        "limitations": __doc__, "runs": []}
    common._write_json(output / "summary.json", result)
    current = {}
    try:
        for pass_index, parents in plan:
            current = {"pass": pass_index, "parents": parents}
            name = f"run_p{pass_index:02d}_b{parents}"
            log, telemetry = output / f"{name}.log", output / f"{name}_telemetry.json"
            command = [str(binary), "--" + experiment.replace("_", "-"), "--parents", str(parents),
                       "--samples", str(samples), "--warmup", str(warmup)]
            started = time.perf_counter()
            code = monitor._monitored_command(command, log, telemetry, telemetry_interval)
            parsed = parse_run(log.read_text(encoding="utf-8"), expected_parents=parents,
                expected_samples=samples, expected_warmup=warmup, returncode=code,
                expected_experiment=experiment)
            run = {**current, "command": command, "returncode": code, "raw_log": log.name,
                "telemetry_file": telemetry.name, "wall_seconds": time.perf_counter() - started,
                "summary": summarize_run(parsed)}
            result["runs"].append(run)
            common._write_json(output / f"{name}.json", run)
            common._write_json(output / "summary.json", result)
        result["status"] = "complete"
    except BaseException as exc:
        result["status"] = "failed"
        result["failure"] = {**current, "error": str(exc)}
        raise
    finally:
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        common._write_json(output / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experiment", choices=tuple(EXPERIMENT_VARIANTS), default="packed_gateup")
    parser.add_argument("--batches", default="64,256")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        result = run_packed(binary=args.binary, output=args.output,
            batches=[int(v) for v in args.batches.split(",")], samples=args.samples,
            warmup=args.warmup, passes=args.passes, source_root=args.source_root,
            telemetry_interval=args.telemetry_interval, experiment=args.experiment)
    except (OSError, ValueError) as exc:
        print(f"packed GateUp run failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"status": result["status"], "accepted_runs": len(result["runs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

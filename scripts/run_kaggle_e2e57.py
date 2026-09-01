"""Reproducible SM75 correctness gates followed by full-chain native batch sweep.

Invoked from the hash-pinned Kaggle notebook, never from a stale loose source tree.
No training, no solving-quality claim, and no alternate-runtime fallback.
"""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("sweep", "locality", "geometry", "packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"), default="sweep")
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path.cwd()
    manifest = json.loads((root / "source_manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Source fingerprint mismatch: {relative}")
    shutil.copy2(root / "source_manifest.json", output / "source_manifest.json")
    status = {"status": "running", "experiment": options.experiment,
              "stages": [], "source_manifest": manifest,
              "not_quality_evidence": True}

    def save():
        (output / "e2e57.json").write_text(json.dumps(status, indent=2))

    def run(name, command):
        print(f"START {name}", flush=True)
        start = time.monotonic()
        log = output / f"{name}.log"
        with log.open("w") as stream:
            result = subprocess.run([str(x) for x in command], stdout=stream,
                                    stderr=subprocess.STDOUT, check=False)
        status["stages"].append({"name": name, "exit_code": result.returncode,
                                 "wall_seconds": time.monotonic() - start,
                                 "command": [str(x) for x in command]})
        save()
        if result.returncode:
            print(log.read_text(errors="replace")[-12000:], flush=True)
            raise RuntimeError(f"Stage failed: {name} (see {log.name})")
        print(f"PASS {name} ({time.monotonic() - start:.1f}s)", flush=True)

    save()
    try:
        capability = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
        ).splitlines()
        if not capability or any(x.strip() != "7.5" for x in capability):
            raise RuntimeError(f"T4-only benchmark: unexpected compute capabilities {capability}")
        run("gpu_inventory", ["nvidia-smi", "-q"])
        includes = ["-I", root / "cutlass/include", "-I", root / "native/include"]
        flags = ["nvcc", "-O3", "--use_fast_math", "-lineinfo", "-std=c++17", "-arch=sm_75"]
        unit_tests = ["test_attention57_bounds", "test_e2e57_half2_norm"]
        if options.experiment in ("packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            unit_tests.append("test_paired_swiglu_sm75")
        if options.experiment in ("output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            unit_tests.append("test_output_residual_norm_sm75")
        if options.experiment in ("down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            unit_tests.append("test_down_residual_next_norm_sm75")
        if options.experiment in ("down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            unit_tests.append("test_down_residual_route_mix_sm75")
        if options.experiment in ("down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            unit_tests.append("test_down_residual_route_mix_next_start_sm75")
        if options.experiment == "qkv_n128":
            unit_tests.append("test_qkv_sm75")
        for test in unit_tests:
            target = output / test
            run(f"build_{test}", flags + includes + [root / f"native/tests/{test}.cu", "-o", target])
            run(test, [target])
        if options.experiment in ("down_route_mix_next_start_k16", "down_fused_k16_256"):
            target = output / "test_down_residual_route_mix_next_start_k16_sm75"
            run("build_test_down_residual_route_mix_next_start_k16_sm75",
                flags + ["-DT4CHAIN_TEST_DOWN_ROUTE_MIX_NEXT_START_K16=1"] +
                includes + [root / "native/tests/test_down_residual_route_mix_next_start_sm75.cu",
                            "-o", target])
            run("test_down_residual_route_mix_next_start_k16_sm75", [target])
        if options.experiment == "down_fused_k16_256":
            target = output / "test_down_residual_next_norm_k16_sm75"
            run("build_test_down_residual_next_norm_k16_sm75",
                flags + ["-DT4CHAIN_TEST_DOWN_NEXT_NORM_K16=1"] +
                includes + [root / "native/tests/test_down_residual_next_norm_sm75.cu",
                            "-o", target])
            run("test_down_residual_next_norm_k16_sm75", [target])
        sanitizer = shutil.which("compute-sanitizer")
        if sanitizer is None:
            raise RuntimeError("compute-sanitizer missing; correctness gate cannot be skipped")
        for mode in ("memcheck", "synccheck"):
            run(f"attention_{mode}", [sanitizer, "--tool", mode, "--error-exitcode", "97",
                                       output / "test_attention57_bounds"])
        if options.experiment in ("packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            for mode in ("memcheck", "synccheck"):
                run(f"paired_swiglu_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", output / "test_paired_swiglu_sm75", "--quick"])
        if options.experiment in ("output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            for mode in ("memcheck", "synccheck"):
                run(f"output_norm_unit_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", output / "test_output_residual_norm_sm75", "--quick"])
        if options.experiment in ("down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            for mode in ("memcheck", "synccheck"):
                run(f"down_next_norm_unit_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", output / "test_down_residual_next_norm_sm75", "--quick"])
        if options.experiment in ("down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            for mode in ("memcheck", "synccheck"):
                run(f"down_route_mix_unit_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", output / "test_down_residual_route_mix_sm75", "--quick"])
        if options.experiment in ("down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            for mode in ("memcheck", "synccheck"):
                run(f"down_route_mix_next_start_unit_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", output / "test_down_residual_route_mix_next_start_sm75", "--quick"])
        if options.experiment == "qkv_n128":
            for mode in ("memcheck", "synccheck"):
                run(f"qkv_unit_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", output / "test_qkv_sm75", "--quick"])
        if options.experiment in ("down_route_mix_next_start_k16", "down_fused_k16_256"):
            for mode in ("memcheck", "synccheck"):
                run(f"down_route_mix_next_start_k16_unit_{mode}",
                    [sanitizer, "--tool", mode, "--error-exitcode", "97",
                     output / "test_down_residual_route_mix_next_start_k16_sm75",
                     "--quick"])
        if options.experiment == "down_fused_k16_256":
            for mode in ("memcheck", "synccheck"):
                run(f"down_next_norm_k16_unit_{mode}",
                    [sanitizer, "--tool", mode, "--error-exitcode", "97",
                     output / "test_down_residual_next_norm_k16_sm75", "--quick"])
        runtime = root / "native/src/e2e57_sm75.cu"
        binary = output / "benchmark_e2e57"
        library = output / "libt4chain_e2e57.so"
        run("build_benchmark", flags + includes + [runtime, root / "native/src/beam_step57.cu",
              root / "native/tests/benchmark_e2e57_sm75.cu", "-o", binary])
        run("build_library", flags + ["-shared", "-Xcompiler", "-fPIC"] + includes + [runtime, "-o", library])
        if options.experiment in ("geometry", "packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "profile_v24", "qkv_n128"):
            # Compiled SM75 register usage, not an occupancy/utilization claim.
            run("kernel_resources", ["cuobjdump", "--dump-resource-usage", binary])
        status["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        status["library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
        parity = root / "native/tests/parity_e2e57.py"
        for variant, symbol in (("baseline", "t4chain_launch_e2e57_abi"),
                                ("half2", "t4chain_launch_e2e57_half2_norm_abi")):
            result = output / f"parity_{variant}.json"
            run(f"parity_{variant}", [sys.executable, parity, root, library, symbol, result])
            status[f"parity_{variant}"] = json.loads(result.read_text())
        save()
        if options.experiment == "profile_v24":
            experiment = options.experiment
            candidate_symbol = "t4chain_e2e57_launch_down_route_mix_next_start"
            control_symbol = "t4chain_e2e57_launch_down_route_mix"
            for parents in (5, 17, 31):
                name = f"parity_{experiment}_b{parents}"
                result = output / f"{name}.json"
                run(name, [sys.executable, parity, root, library,
                    candidate_symbol, result, "--parents", parents,
                    "--compare-native-symbol", control_symbol])
                status[name] = json.loads(result.read_text())
            for mode in ("memcheck", "synccheck"):
                run(f"{experiment}_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", binary,
                    "--down-route-mix-next-start", "--parents", "5",
                    "--samples", "2", "--warmup", "1"])
            profile_output = output / experiment
            run(experiment, [sys.executable, root / "scripts/e2e57_profile.py",
                "--binary", binary, "--output", profile_output,
                "--parents", "64"])
            profile_summary = json.loads(
                (profile_output / "summary.json").read_text())
            status[f"{experiment}_summary"] = profile_summary
            if profile_summary["status"] == "complete":
                status["status"] = f"complete_native_full66_nonzero_{experiment}"
            else:
                status["status"] = (
                    f"incomplete_native_full66_nonzero_{experiment}_"
                    f"{profile_summary['status']}")
        elif options.experiment in ("packed_gateup", "output_norm", "down_next_norm", "down_route_mix", "down_route_mix_next_start", "down_route_mix_next_start_k16", "down_fused_k16_256", "qkv_n128"):
            experiment = options.experiment
            if experiment == "qkv_n128":
                candidate_symbol = "t4chain_e2e57_launch_qkv_n128"
                control_symbol = "t4chain_e2e57_launch_down_route_mix_next_start"
            else:
                candidate_symbol = f"t4chain_e2e57_launch_{experiment}"
                control_symbol = ("t4chain_e2e57_launch_down_route_mix_next_start" if experiment in ("down_route_mix_next_start_k16", "down_fused_k16_256")
                              else ("t4chain_e2e57_launch_down_route_mix" if experiment == "down_route_mix_next_start"
                              else ("t4chain_e2e57_launch_down_next_norm" if experiment == "down_route_mix"
                              else ("t4chain_e2e57_launch_output_norm" if experiment == "down_next_norm"
                              else ("t4chain_e2e57_launch_packed_gateup" if experiment == "output_norm"
                                    else "t4chain_launch_e2e57_half2_norm_abi")))))
            # Independent nonzero reference plus the explicitly matched control.
            # Packing only the three core matrices occurs in parity setup.
            for parents in (5, 17, 31):
                name = f"parity_{experiment}_b{parents}"
                result = output / f"{name}.json"
                run(name, [sys.executable, parity, root, library,
                    candidate_symbol, result, "--parents", parents,
                    "--compare-native-symbol", control_symbol])
                status[name] = json.loads(result.read_text())
            for mode in ("memcheck", "synccheck"):
                run(f"{experiment}_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", binary, "--" + experiment.replace("_", "-"),
                    "--parents", "5", "--samples", "2", "--warmup", "1"])
            # Isolated GEMM/epilogue diagnostics are a separate level,
            # never substituted for the complete full66 graph measurement.
            if experiment == "down_fused_k16_256":
                run("down_next_norm_k16_benchmark",
                    [output / "test_down_residual_next_norm_k16_sm75", "--benchmark"])
                unit, stage = ("test_down_residual_route_mix_next_start_k16_sm75",
                               "down_route_mix_next_start_k16_benchmark")
            elif experiment == "qkv_n128":
                unit, stage = "test_qkv_sm75", "qkv_n128_benchmark"
            elif experiment == "down_route_mix_next_start_k16":
                unit, stage = ("test_down_residual_route_mix_next_start_k16_sm75",
                               "down_route_mix_next_start_k16_benchmark")
            elif experiment == "down_route_mix_next_start":
                unit, stage = ("test_down_residual_route_mix_next_start_sm75",
                               "down_route_mix_next_start_benchmark")
            elif experiment == "down_route_mix":
                unit, stage = "test_down_residual_route_mix_sm75", "down_route_mix_benchmark"
            elif experiment == "down_next_norm":
                unit, stage = "test_down_residual_next_norm_sm75", "down_next_norm_benchmark"
            elif experiment == "output_norm":
                unit, stage = "test_output_residual_norm_sm75", "output_norm_benchmark"
            else:
                unit, stage = "test_paired_swiglu_sm75", "paired_swiglu_benchmark"
            run(stage, [output / unit, "--benchmark"])
            batches = "64,128,192,256" if experiment in ("down_fused_k16_256", "qkv_n128") else "64,256"
            run(experiment, [sys.executable, root / "scripts/e2e57_packed.py",
                "--experiment", experiment,
                "--binary", binary, "--source-root", root, "--output", output / experiment,
                "--batches", batches, "--samples", "6", "--warmup", "3", "--passes", "2"])
            status["status"] = f"complete_native_full66_nonzero_{experiment}"
            status[f"{experiment}_summary"] = json.loads((output / experiment / "summary.json").read_text())
        elif options.experiment in ("locality", "geometry"):
            # Tail tiles and all three alias combinations must match the
            # ordinary half2 evaluator byte-for-byte, on nonzero weights.
            parity_cases = (("compact64", 5, 2), ("compact64", 17, 8),
                            ("compact64", 31, 12)) if options.experiment == "geometry" else (
                            ("tiled", 5, 2), ("compact", 5, 2),
                            ("compact", 17, 8), ("compact", 31, 12))
            for variant, parents, tile in parity_cases:
                name = f"parity_{variant}_b{parents}_t{tile}"
                result = output / f"{name}.json"
                run(name, [sys.executable, parity, root, library,
                    f"t4chain_launch_e2e57_core_{variant}_abi", result,
                    "--parents", parents, "--tile-parents", tile,
                    "--compare-native-symbol", "t4chain_launch_e2e57_half2_norm_abi"])
                status[name] = json.loads(result.read_text())
            for mode in ("memcheck", "synccheck"):
                run(f"{options.experiment}_{mode}", [sanitizer, "--tool", mode,
                    "--error-exitcode", "97", binary, f"--{options.experiment}",
                    "--parents", "5", "--tile-parents", "2",
                    "--samples", "2", "--warmup", "1"])
            # One active GPU, same total batch, rotated in-process controls.
            # B64 includes tile64: aliasing alone, without tiling, as a control.
            run(options.experiment, [sys.executable, root / "scripts/e2e57_locality.py",
                "--binary", binary, "--source-root", root,
                "--experiment", options.experiment,
                "--output", output / options.experiment, "--batches", "64,256",
                "--tiles", "8,16,32,64", "--samples", "6",
                "--warmup", "3", "--passes", "2"])
            status["status"] = f"complete_native_full66_nonzero_{options.experiment}"
            status[f"{options.experiment}_summary"] = json.loads(
                (output / options.experiment / "summary.json").read_text())
        else:
            # One GPU per process. Second T4 remains unused.
            run("sweep", [sys.executable, root / "scripts/e2e57_sweep.py", "--binary", binary,
                      "--source-root", root, "--output", output / "sweep",
                      "--batches", "16,32,64,128,256,512,1024,4096",
                      "--samples", "6", "--warmup", "2", "--passes", "2"])
            status["status"] = "complete_native_full66_nonzero_sweep"
            status["sweep_summary"] = json.loads((output / "sweep/summary.json").read_text())
        save()
    except Exception as error:
        status["status"] = "failed"
        status["error"] = str(error)
        save()
        raise


if __name__ == "__main__":
    main()

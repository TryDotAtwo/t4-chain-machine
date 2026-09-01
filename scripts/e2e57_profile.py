"""Capture one correctness-gated V24 CUDA Graph replay with Nsight Systems.

The profiler perturbs execution, so this script records topology and kernel/API
breakdown only. It never emits latency as an uninstrumented performance result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def find_tool(name: str, patterns: tuple[str, ...]) -> Path | None:
    direct = shutil.which(name)
    if direct:
        return Path(direct).resolve()
    for pattern in patterns:
        matches = sorted(Path("/").glob(pattern))
        if matches:
            return matches[-1].resolve()
    return None


def version(tool: Path | None) -> dict:
    if tool is None:
        return {"available": False}
    result = subprocess.run([str(tool), "--version"], capture_output=True,
                            text=True, check=False)
    return {"available": True, "path": str(tool),
            "returncode": result.returncode,
            "stdout": result.stdout[-4000:], "stderr": result.stderr[-4000:]}


def run_logged(command: list[str], log: Path) -> dict:
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                check=False)
    return {"command": command, "returncode": result.returncode,
            "wall_seconds": time.monotonic() - started, "log": log.name}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parents", type=int, default=64)
    args = parser.parse_args()
    if not args.binary.is_file() or not 1 <= args.parents <= 4096:
        raise ValueError("invalid binary or parent count")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "status": "running", "profiled_variant": "down_route_mix_next_start",
        "parents": args.parents, "replays": 1,
        "instrumented_timing_is_performance_evidence": False,
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "tools": {}, "stages": [],
    }

    nsys = find_tool("nsys", (
        "opt/nvidia/nsight-systems*/**/nsys",
        "usr/local/cuda*/bin/nsys",
        "usr/local/bin/nsys",
    ))
    ncu = find_tool("ncu", (
        "opt/nvidia/nsight-compute*/**/ncu",
        "usr/local/cuda*/bin/ncu",
        "usr/local/bin/ncu",
    ))
    summary["tools"] = {"nsys": version(nsys), "ncu": version(ncu)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if nsys is None:
        summary["status"] = "blocked_nsys_unavailable"
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return

    report_base = output / "v24_b64_one_replay"
    profile = [
        str(nsys), "profile", "--trace=cuda,osrt", "--sample=none",
        "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop", "--force-overwrite=true",
        f"--output={report_base}", str(args.binary.resolve()),
        "--down-route-mix-next-start", "--profile-once",
        "--parents", str(args.parents), "--samples", "2", "--warmup", "2",
    ]
    profile_stage = run_logged(profile, output / "nsys_profile.log")
    summary["stages"].append(profile_stage)
    report = report_base.with_suffix(".nsys-rep")
    if profile_stage["returncode"] or not report.is_file():
        summary["status"] = "failed_nsys_profile"
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return
    summary["report"] = {"path": report.name, "bytes": report.stat().st_size,
                         "sha256": hashlib.sha256(report.read_bytes()).hexdigest()}

    stats_ok = True
    for report_name in ("cuda_gpu_kern_sum", "cuda_api_sum"):
        stage = run_logged(
            [str(nsys), "stats", "--report", report_name, "--format", "csv",
             str(report)], output / f"nsys_{report_name}.csv")
        stage["name"] = report_name
        summary["stages"].append(stage)
        stats_ok = stats_ok and stage["returncode"] == 0
    summary["status"] = "complete" if stats_ok else "partial_nsys_stats_failed"
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

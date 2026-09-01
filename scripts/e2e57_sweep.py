"""Paired CUDA-graph sweep for the fixed native 57-token SM75 evaluator.

Useful FLOPs count dense GEMMs and useful causal QK/AV products only. They
exclude padding, RMSNorm, SwiGLU elementwise operations, softmax, residuals,
pooling, scalar route bookkeeping, graph overhead, and memory traffic. This
is a workload-normalized throughput, not measured hardware FLOP utilization.
"""

from __future__ import annotations

import math
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


VARIANTS = ("baseline", "half2")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}: {value!r}")
    return value


def _number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{name} must be finite{' and positive' if positive else ''}")
    return float(value)


def parse_run(text, *, expected_parents, expected_samples, expected_warmup, returncode=0):
    """Validate a complete native JSONL run; human diagnostic lines are retained outside parsing."""
    if returncode != 0:
        raise ValueError(f"benchmark exit code {returncode}")
    _integer(expected_parents, "expected_parents", 1)
    _integer(expected_samples, "expected_samples", 1)
    _integer(expected_warmup, "expected_warmup", 0)
    metadata = None
    samples = []
    checks = {}
    identities = set()
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or not stripped.startswith(("{", "[")):
            continue
        try:
            row = json.loads(stripped)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"malformed JSON on line {line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"JSON record must be an object on line {line_number}")
        kind = row.get("type")
        if kind == "metadata":
            if metadata is not None or samples or checks:
                raise ValueError("metadata must occur exactly once before samples")
            expected = {"parents": expected_parents, "samples": expected_samples,
                        "warmup": expected_warmup, "seed": 1729, "base_calls": 24,
                        "routes": 66, "route_calls": 234, "total_core_calls": 258}
            for name, wanted in expected.items():
                if _integer(row.get(name), name) != wanted:
                    raise ValueError(f"unexpected {name}: {row.get(name)!r}; expected {wanted}")
            if row.get("weight_mode") != "deterministic_nonzero":
                raise ValueError("nonzero deterministic weights are required")
            if str(row.get("cc")) not in ("7.5", "75"):
                raise ValueError("only compute capability 7.5 is supported")
            if not isinstance(row.get("gpu"), str) or not row["gpu"].strip():
                raise ValueError("GPU name is required")
            _integer(row.get("workspace_bytes"), "workspace_bytes", 1)
            _integer(row.get("l2_bytes"), "l2_bytes", 1)
            metadata = row
        elif kind == "sample":
            if metadata is None:
                raise ValueError("sample before metadata")
            variant = row.get("variant")
            if variant not in VARIANTS:
                raise ValueError(f"unknown variant: {variant!r}")
            sample = _integer(row.get("sample"), "sample")
            if sample >= expected_samples:
                raise ValueError("sample ID out of range")
            if _integer(row.get("parents"), "parents", 1) != expected_parents:
                raise ValueError("sample parents do not match requested batch")
            _number(row.get("ms"), "ms", positive=True)
            identity = (sample, variant)
            if identity in identities:
                raise ValueError(f"duplicate sample: {identity}")
            identities.add(identity)
            samples.append(row)
        elif kind == "check":
            if metadata is None:
                raise ValueError("check before metadata")
            variant = row.get("variant")
            if variant not in VARIANTS or variant in checks:
                raise ValueError("unknown or duplicate check variant")
            if row.get("finite") is not True:
                raise ValueError(f"finite check failed for {variant}")
            _number(row.get("max_abs_score"), "max_abs_score", positive=True)
            _number(row.get("checksum"), "checksum")
            checks[variant] = row
        else:
            raise ValueError(f"unexpected JSON record type: {kind!r}")
    if metadata is None:
        raise ValueError("missing metadata")
    if set(checks) != set(VARIANTS):
        raise ValueError("missing variant checks")
    expected_order = [(i, variant) for i in range(expected_samples)
                      for variant in (VARIANTS if i % 2 == 0 else VARIANTS[::-1])]
    actual_order = [(row["sample"], row["variant"]) for row in samples]
    if actual_order != expected_order:
        raise ValueError("missing samples or wrong alternating AB/BA paired order")
    return {"metadata": metadata, "samples": samples, "checks": checks}


def useful_flops_per_parent():
    """Exact 258 core + 2 middle + 4 outer blocks; see module exclusions."""
    tokens = 57

    def block(width, ffn):
        gemm = 2 * tokens * (width * (width + 64) + width * width + 3 * width * ffn)
        attention = 4 * (tokens * (tokens + 1) // 2) * width
        return gemm + attention

    blocks = 260 * block(256, 768) + 4 * block(384, 1024)
    stem = 2 * 56 * (3 * 384) * 384
    down_up = 2 * tokens * (384 * 256 + 256 * 256 + 256 * 256 + 256 * 384)
    final_head = 2 * 384 * 24
    return blocks + stem + down_up + final_head


def _percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_run(parsed):
    """Use linear-interpolated percentiles and pair by native sample ID."""
    parents = parsed["metadata"]["parents"]
    summary = {"metadata": parsed["metadata"], "checks": parsed["checks"],
               "useful_flops_per_parent": useful_flops_per_parent(),
               "flops_convention": __doc__, "percentile_method": "linear (n-1)*q",
               "variants": {}}
    by_variant = {}
    for variant in VARIANTS:
        rows = sorted((r for r in parsed["samples"] if r["variant"] == variant),
                      key=lambda r: r["sample"])
        times = [row["ms"] for row in rows]
        by_variant[variant] = times
        p50 = _percentile(times, 0.5)
        summary["variants"][variant] = {
            "sample_ms": times, "count": len(times), "p50_ms": p50,
            "p95_ms": _percentile(times, 0.95), "min_ms": min(times), "max_ms": max(times),
            "parents_per_second": parents * 1000.0 / p50,
            "useful_tflops_per_second": useful_flops_per_parent() * parents / (p50 * 1e9),
        }
    ratios = [a / b for a, b in zip(by_variant["baseline"], by_variant["half2"])]
    summary["paired_baseline_over_half2"] = {
        "ratios": ratios, "p50": _percentile(ratios, 0.5),
        "p95": _percentile(ratios, 0.95), "interpretation": ">1 means half2 is faster",
    }
    return summary


def run_plan(batches, passes):
    _integer(passes, "passes", 1)
    if not batches or len(set(batches)) != len(batches):
        raise ValueError("batches must be nonempty and unique")
    for batch in batches:
        _integer(batch, "batch", 1)
    return [(pass_index, batch) for pass_index in range(passes)
            for batch in (batches if pass_index % 2 == 0 else batches[::-1])]


def gpu_metadata():
    """Optional inventory; unavailable nvidia-smi is explicit, never substitutes benchmark metadata."""
    command = ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,pstate,"
               "temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw,power.limit",
               "--format=csv"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15,
                                encoding="utf-8", errors="replace")
        return {"status": "ok" if result.returncode == 0 else "unavailable",
                "command": command, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "command": command, "error": str(exc)}


def _fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def _fingerprints(binary, source_root):
    result = {"binary": _fingerprint(binary), "sources": {},
              "source_status": "not_requested" if source_root is None else "recorded"}
    if source_root is not None:
        root = Path(source_root).resolve()
        sources = [root / "native/src/e2e57_sm75.cu", root / "native/tests/benchmark_e2e57_sm75.cu"]
        headers = sorted(path for path in (root / "native/include").glob("*")
                         if path.suffix in (".h", ".cuh"))
        if not headers:
            raise FileNotFoundError(f"missing native headers in {root / 'native/include'}")
        sources.extend(headers)
        for path in sources:
            result["sources"][path.relative_to(root).as_posix()] = _fingerprint(path)
    return result


def _stream_command(command, log_path):
    """Merge child stderr into its raw log and echo output without buffering a completed run."""
    with log_path.open("x", encoding="utf-8", buffering=1) as raw:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in process.stdout:
                raw.write(line)
                print(line, end="", flush=True)
            return process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        finally:
            process.stdout.close()


def _write_json(path, value):
    # Output directory is exclusively created by this run; no existing experiment is overwritten.
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _aggregate(runs):
    """Pool valid repetitions without breaking within-pass sample pairing."""
    by_parents = {}
    for parents in sorted({run["parents"] for run in runs}):
        group = [run for run in runs if run["parents"] == parents]
        merged = {"metadata": dict(group[0]["summary"]["metadata"]),
                  "checks": {"per_pass": [run["summary"]["checks"] for run in group]},
                  "samples": []}
        offset = 0
        for run in group:
            for variant in VARIANTS:
                times = run["summary"]["variants"][variant]["sample_ms"]
                merged["samples"].extend({"variant": variant, "sample": offset + i, "ms": ms}
                                         for i, ms in enumerate(times))
            offset += len(times)
        merged["metadata"]["samples"] = offset
        merged["metadata"]["pooled_passes"] = len(group)
        by_parents[str(parents)] = summarize_run(merged)
    return by_parents


def run_sweep(*, binary, output, batches, samples=6, warmup=2, passes=2, source_root=None):
    """Run a bounded, fail-fast sweep; preserve raw logs and partial summary on failure."""
    _integer(samples, "samples", 1)
    _integer(warmup, "warmup", 0)
    plan = run_plan(batches, passes)
    binary = Path(binary).resolve(strict=True)
    fingerprints = _fingerprints(binary, source_root)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": 1, "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "fingerprints": fingerprints, "gpu_before": gpu_metadata(),
              "requested": {"batches": batches, "samples": samples, "warmup": warmup,
                            "passes": passes, "architecture": "57 tokens;3x8 base;66 routes;258 core calls"},
              "runs": [], "by_parents": {}}
    _write_json(output / "summary.json", result)
    try:
        for pass_index, parents in plan:
            name = f"run_p{pass_index:02d}_b{parents}"
            log_path = output / f"{name}.log"
            command = [str(binary), "--sweep", "--parents", str(parents),
                       "--samples", str(samples), "--warmup", str(warmup)]
            started = time.perf_counter()
            returncode = _stream_command(command, log_path)
            parsed = parse_run(log_path.read_text(encoding="utf-8"),
                               expected_parents=parents, expected_samples=samples,
                               expected_warmup=warmup, returncode=returncode)
            run = {"pass": pass_index, "parents": parents, "command": command,
                   "returncode": returncode, "wall_seconds": time.perf_counter() - started,
                   "raw_log": log_path.name, "summary_file": f"{name}.json",
                   "summary": summarize_run(parsed)}
            _write_json(output / f"{name}.json", run)
            result["runs"].append(run)
            result["by_parents"] = _aggregate(result["runs"])
            _write_json(output / "summary.json", result)
    except BaseException as exc:
        result["status"] = "failed"
        result["failure"] = {"pass": pass_index, "parents": parents,
                             "raw_log": log_path.name, "error": str(exc),
                             "exception_type": type(exc).__name__}
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(output / "summary.json", result)
        raise
    result["status"] = "complete"
    result["gpu_after"] = gpu_metadata()
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(output / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new output directory (must not exist)")
    parser.add_argument("--batches", default="16,32,64,128,256,512,1024,4096")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    try:
        batches = [int(value) for value in args.batches.split(",")]
        result = run_sweep(binary=args.binary, output=args.output, batches=batches,
                           samples=args.samples, warmup=args.warmup, passes=args.passes,
                           source_root=args.source_root)
    except (ValueError, OSError) as exc:
        print(f"sweep failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve()),
                      "accepted_runs": len(result["runs"])}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

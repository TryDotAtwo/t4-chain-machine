"""Matched full-model core-tiling experiment; never an HBM traffic measurement.

The half2 control and tiled/compact candidates must produce byte-identical
nonzero outputs. CUDA-event timings exclude host telemetry queries, but the
concurrent external monitor can still perturb execution. Keep per-pass results:
thermal and clock drift prevent interpreting pooled winners as causal optima.
Geometry mode compares half2, compact and core-only compact64 (CTA64x64x32,
warp32x32x32); paired compact/compact64 ratios isolate that geometry change.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

_common_spec = importlib.util.spec_from_file_location(
    "e2e57_sweep_helpers", Path(__file__).with_name("e2e57_sweep.py"))
common = importlib.util.module_from_spec(_common_spec)
_common_spec.loader.exec_module(common)


VARIANTS = ("half2", "tiled", "compact")
EXPERIMENT_VARIANTS = {"locality": VARIANTS, "geometry": ("half2", "compact", "compact64")}


def experiment_variants(experiment):
    if not isinstance(experiment, str) or experiment not in EXPERIMENT_VARIANTS:
        raise ValueError(f"unknown experiment: {experiment!r}")
    return EXPERIMENT_VARIANTS[experiment]


def parse_run(text, *, expected_parents, expected_tile, expected_samples,
              expected_warmup, returncode=0, expected_experiment="locality"):
    variants = experiment_variants(expected_experiment)
    if returncode != 0:
        raise ValueError(f"benchmark exit code {returncode}")
    for name, value, minimum in (("parents", expected_parents, 1), ("tile", expected_tile, 1),
                                  ("samples", expected_samples, 1), ("warmup", expected_warmup, 0)):
        common._integer(value, name, minimum)
    if expected_tile > expected_parents:
        raise ValueError("tile must not exceed parents")
    metadata, samples, checks = None, [], {}
    for line in text.splitlines():
        line = line.strip()
        if not line or not line.startswith(("{", "[")):
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("JSON records must be objects")
        kind = row.get("type")
        if kind == "metadata":
            if metadata is not None or samples or checks:
                raise ValueError("metadata must occur once, first")
            # Older locality artifacts omit experiment. Geometry must never be
            # inferred from variant labels or accepted without its exact shape.
            if row.get("experiment", "locality") != expected_experiment:
                raise ValueError("metadata experiment does not match requested mode")
            if expected_experiment == "geometry":
                for name, wanted in (("candidate_cta", [64, 64, 32]),
                                     ("candidate_warp", [32, 32, 32])):
                    actual = row.get(name)
                    if (not isinstance(actual, list) or len(actual) != 3
                            or any(type(v) is not int for v in actual) or actual != wanted):
                        raise ValueError(f"unexpected {name}; expected {wanted}")
            expected = {"parents": expected_parents, "tile_parents": expected_tile,
                        "samples": expected_samples, "warmup": expected_warmup, "seed": 1729,
                        "base_calls": 24, "routes": 66, "route_calls": 234, "total_core_calls": 258}
            for name, wanted in expected.items():
                if common._integer(row.get(name), name) != wanted:
                    raise ValueError(f"unexpected {name}")
            if row.get("weight_mode") != "deterministic_nonzero" or row.get("state_mode") != "synthetic_nonzero":
                raise ValueError("deterministic nonzero model/input fixture required")
            if str(row.get("cc")) not in ("7.5", "75") or not row.get("gpu"):
                raise ValueError("T4/SM75 GPU metadata required")
            common._integer(row.get("workspace_bytes"), "workspace_bytes", 1)
            common._integer(row.get("l2_bytes"), "l2_bytes", 1)
            metadata = row
        elif kind in ("sample", "check"):
            if metadata is None:
                raise ValueError("record before metadata")
            variant = row.get("variant")
            if variant not in variants:
                raise ValueError("unknown variant")
            if kind == "sample":
                sample = common._integer(row.get("sample"), "sample")
                if sample >= expected_samples or common._integer(row.get("parents"), "parents", 1) != expected_parents:
                    raise ValueError("sample identity mismatch")
                common._number(row.get("ms"), "ms", positive=True)
                if "start_unix_seconds" in row or "end_unix_seconds" in row:
                    begin = common._number(row.get("start_unix_seconds"), "start_unix_seconds", positive=True)
                    end = common._number(row.get("end_unix_seconds"), "end_unix_seconds", positive=True)
                    if end < begin:
                        raise ValueError("sample timestamps reversed")
                samples.append(row)
            else:
                if variant in checks:
                    raise ValueError("duplicate variant check")
                if (row.get("finite") is not True or row.get("bitwise_equal_control") is not True
                        or row.get("nonzero_rows") is not True):
                    raise ValueError(f"finite/byte-exact control parity failed for {variant}")
                common._number(row.get("max_abs_score"), "max_abs_score", positive=True)
                common._number(row.get("checksum"), "checksum")
                checks[variant] = row
        else:
            raise ValueError(f"unexpected record type: {kind!r}")
    expected_order = [(i, variant) for i in range(expected_samples)
                      for variant in variants[i % 3:] + variants[:i % 3]]
    if [(r["sample"], r["variant"]) for r in samples] != expected_order:
        raise ValueError("incomplete, duplicate, or incorrectly rotated samples")
    if metadata is None or set(checks) != set(variants):
        raise ValueError("missing metadata or checks")
    return {"metadata": metadata, "samples": samples, "checks": checks,
            "experiment": expected_experiment, "variants": list(variants)}


def summarize_run(parsed):
    parents = parsed["metadata"]["parents"]
    variants = experiment_variants(parsed.get("experiment", "locality"))
    result = {"metadata": parsed["metadata"], "checks": parsed["checks"],
              "raw_samples": parsed["samples"], "variants": {},
              "paired_control_over_candidate": {}, "hbm_traffic": "not_measured",
              "percentile_method": "linear (n-1)*q", "not_trained_quality_evidence": True}
    by_variant = {}
    for variant in variants:
        times = [row["ms"] for row in parsed["samples"] if row["variant"] == variant]
        by_variant[variant] = times
        median = common._percentile(times, 0.5)
        result["variants"][variant] = {"sample_ms": times, "count": len(times),
            "p50_ms": median, "p95_ms": common._percentile(times, 0.95),
            "min_ms": min(times), "max_ms": max(times), "parents_per_second": parents * 1000 / median}
    for variant in variants[1:]:
        ratios = [control / candidate for control, candidate in zip(by_variant["half2"], by_variant[variant])]
        result["paired_control_over_candidate"][variant] = {
            "ratios": ratios, "p50": common._percentile(ratios, 0.5),
            "p95": common._percentile(ratios, 0.95), "interpretation": ">1 means candidate faster"}
    if parsed.get("experiment") == "geometry":
        ratios = [a / b for a, b in zip(by_variant["compact"], by_variant["compact64"])]
        result["paired_compact_over_compact64"] = {
            "ratios": ratios, "p50": common._percentile(ratios, 0.5),
            "p95": common._percentile(ratios, 0.95),
            "interpretation": ">1 means compact64 geometry is faster than compact at the same tile size"}
    return result


def run_plan(batches, tiles, passes):
    common._integer(passes, "passes", 1)
    for name, values in (("batches", batches), ("tiles", tiles)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and unique")
        for value in values:
            common._integer(value, name, 1)
    cases = [(batch, tile) for batch in batches for tile in tiles if tile <= batch]
    if not cases:
        raise ValueError("no tile fits any batch")
    if any((batch + tile - 1) // tile > 32 for batch, tile in cases):
        raise ValueError("native locality capture allows at most 32 core tiles; increase tile size")
    return [(p, batch, tile) for p in range(passes)
            for batch, tile in (cases if p % 2 == 0 else cases[::-1])]


def gpu_metadata():
    command = ["nvidia-smi", "--query-gpu=index,name,uuid,pstate,temperature.gpu,"
               "clocks.current.sm,clocks.current.memory,power.draw,power.limit", "--format=csv"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=3,
                              encoding="utf-8", errors="replace")
        return {"status": "ok" if done.returncode == 0 else "unavailable",
                "command": command, "returncode": done.returncode,
                "stdout": done.stdout, "stderr": done.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "command": command, "error": str(exc)}


def _monitored_command(command, log_path, telemetry_path, interval):
    stop = threading.Event()
    telemetry = {"poll_interval_seconds": interval, "query_timeout_seconds": 3,
                 "method": "external nvidia-smi polling thread; not inside CUDA event interval",
                 "limitation": "monitor may perturb execution; endpoint/polled clocks are not kernel counters",
                 "samples": []}

    def poll():
        while not stop.is_set():
            start = time.time()
            telemetry["samples"].append({"start_unix_seconds": start,
                "query": gpu_metadata(), "end_unix_seconds": time.time()})
            stop.wait(max(0.0, interval - (time.time() - start)))

    thread = threading.Thread(target=poll, name="locality-gpu-monitor", daemon=True)
    thread.start()
    try:
        return common._stream_command(command, log_path)
    finally:
        stop.set()
        thread.join(timeout=4)
        telemetry["monitor_stopped"] = not thread.is_alive()
        common._write_json(telemetry_path, telemetry)


def run_locality(*, binary, output, batches, tiles, samples=6, warmup=2,
                 passes=2, source_root=None, telemetry_interval=1.0, experiment="locality"):
    experiment_variants(experiment)
    common._integer(samples, "samples", 1)
    common._integer(warmup, "warmup", 0)
    common._number(telemetry_interval, "telemetry_interval", positive=True)
    plan = run_plan(batches, tiles, passes)
    binary = Path(binary).resolve(strict=True)
    root = Path(source_root).resolve() if source_root is not None else Path(__file__).resolve().parents[1]
    fingerprints = common._fingerprints(binary, root)
    for name in ("scripts/e2e57_locality.py", "scripts/e2e57_sweep.py"):
        fingerprints["sources"][name] = common._fingerprint(root / name)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {"schema_version": 1, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprints": fingerprints, "requested": {"batches": batches, "tiles": tiles,
            "samples": samples, "warmup": warmup, "passes": passes, "experiment": experiment},
        "limitations": __doc__, "runs": []}
    common._write_json(output / "summary.json", result)
    current = {}
    try:
        for pass_index, parents, tile in plan:
            current = {"pass": pass_index, "parents": parents, "tile_parents": tile}
            name = f"run_p{pass_index:02d}_b{parents}_t{tile}"
            log_path, telemetry_path = output / f"{name}.log", output / f"{name}_telemetry.json"
            command = [str(binary), f"--{experiment}", "--parents", str(parents),
                       "--tile-parents", str(tile), "--samples", str(samples), "--warmup", str(warmup)]
            started = time.perf_counter()
            returncode = _monitored_command(command, log_path, telemetry_path, telemetry_interval)
            parsed = parse_run(log_path.read_text(encoding="utf-8"), expected_parents=parents,
                expected_tile=tile, expected_samples=samples, expected_warmup=warmup,
                returncode=returncode, expected_experiment=experiment)
            run = {**current, "command": command, "returncode": returncode,
                "wall_seconds": time.perf_counter() - started, "raw_log": log_path.name,
                "telemetry_file": telemetry_path.name, "summary": summarize_run(parsed)}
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
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--experiment", choices=tuple(EXPERIMENT_VARIANTS), default="locality")
    parser.add_argument("--batches", default="256")
    parser.add_argument("--tiles", default="8,16,32,64")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        result = run_locality(binary=args.binary, output=args.output,
            batches=[int(v) for v in args.batches.split(",")], tiles=[int(v) for v in args.tiles.split(",")],
            samples=args.samples, warmup=args.warmup, passes=args.passes,
            source_root=args.source_root, telemetry_interval=args.telemetry_interval,
            experiment=args.experiment)
    except (ValueError, OSError) as exc:
        print(f"locality run failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"status": result["status"], "accepted_runs": len(result["runs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

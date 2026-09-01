"""CPU-only contracts for matched full-model core-locality experiments."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/e2e57_locality.py"


def test_cli_loads_sibling_helpers_when_launched_outside_repository(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "--tile" in result.stdout


def implementation():
    spec = importlib.util.spec_from_file_location("e2e57_locality", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records(parents=256, tile=16, samples=3, experiment="locality"):
    result = [{"type": "metadata", "parents": parents, "tile_parents": tile,
               "samples": samples, "warmup": 2, "seed": 1729,
               "gpu": "Tesla T4", "cc": "7.5", "base_calls": 24,
               "routes": 66, "route_calls": 234, "total_core_calls": 258,
               "weight_mode": "deterministic_nonzero", "state_mode": "synthetic_nonzero",
               "workspace_bytes": 123456, "l2_bytes": 4194304}]
    variants = ["half2", "tiled", "compact"]
    for sample in range(samples):
        shift = sample % 3
        for variant in variants[shift:] + variants[:shift]:
            result.append({"type": "sample", "variant": variant, "sample": sample,
                           "parents": parents,
                           "ms": (sample + 1) * {"half2": 6, "tiled": 3, "compact": 2}[variant]})
    result.extend({"type": "check", "variant": variant, "finite": True,
                   "max_abs_score": 0.5, "checksum": -1.0,
                   "bitwise_equal_control": True, "nonzero_rows": True} for variant in variants)
    if experiment == "geometry":
        result[0].update(experiment="geometry", candidate_cta=[64, 64, 32],
                         candidate_warp=[32, 32, 32])
        for row in result[1:]:
            row["variant"] = {"half2": "half2", "tiled": "compact", "compact": "compact64"}[row["variant"]]
    return result


def parse(module, rows, **kwargs):
    return module.parse_run("\n".join(map(json.dumps, rows)), expected_parents=256,
                            expected_tile=16, expected_samples=3, expected_warmup=2, **kwargs)


def test_summary_preserves_pairing_without_claiming_hbm_traffic():
    m = implementation()
    result = m.summarize_run(parse(m, records()))
    assert result["variants"]["compact"]["sample_ms"] == [2, 4, 6]
    assert result["variants"]["compact"]["p50_ms"] == 4
    assert result["variants"]["compact"]["p95_ms"] == pytest.approx(5.8)
    assert result["paired_control_over_candidate"]["tiled"]["ratios"] == [2, 2, 2]
    assert result["paired_control_over_candidate"]["compact"]["p50"] == 3
    assert result["variants"]["compact"]["parents_per_second"] == 64000
    assert result["hbm_traffic"] == "not_measured"


def test_geometry_summary_separates_geometry_gain_from_tiling():
    m = implementation()
    parsed = parse(m, records(experiment="geometry"), expected_experiment="geometry")
    assert parsed["variants"] == ["half2", "compact", "compact64"]
    result = m.summarize_run(parsed)
    assert list(result["variants"]) == ["half2", "compact", "compact64"]
    assert result["paired_control_over_candidate"]["compact"]["p50"] == 2
    assert result["paired_control_over_candidate"]["compact64"]["p50"] == 3
    assert result["paired_compact_over_compact64"]["ratios"] == [1.5, 1.5, 1.5]
    assert result["paired_compact_over_compact64"]["p50"] == 1.5


@pytest.mark.parametrize("field,value", [
    ("experiment", "locality"), ("experiment", None),
    ("candidate_cta", [128, 256, 32]), ("candidate_cta", [64.0, 64, 32]),
    ("candidate_cta", [64, 64]), ("candidate_warp", [64, 64, 32]),
])
def test_geometry_requires_exact_explicit_geometry_identity(field, value):
    m = implementation()
    rows = records(experiment="geometry")
    rows[0][field] = value
    with pytest.raises(ValueError):
        parse(m, rows, expected_experiment="geometry")


def test_experiment_mode_is_not_autodetected_and_wrong_variant_is_rejected():
    m = implementation()
    with pytest.raises(ValueError):
        parse(m, records(experiment="geometry"))
    with pytest.raises(ValueError):
        parse(m, records(), expected_experiment="unknown")
    rows = records(experiment="geometry")
    rows[2]["variant"] = "tiled"
    with pytest.raises(ValueError):
        parse(m, rows, expected_experiment="geometry")


@pytest.mark.parametrize("field,value", [
    ("bitwise_equal_control", False), ("bitwise_equal_control", 1),
    ("nonzero_rows", False),
    ("finite", False), ("max_abs_score", 0), ("checksum", float("nan")),
])
def test_parser_rejects_failed_exact_or_nonzero_checks(field, value):
    m = implementation()
    rows = records()
    rows[-1][field] = value
    with pytest.raises(ValueError):
        parse(m, rows)


@pytest.mark.parametrize("mutation", ["tile", "routes", "missing", "duplicate", "order",
                                      "nan", "unknown", "exit", "missing_check"])
def test_parser_rejects_wrong_workload_or_incomplete_samples(mutation):
    m = implementation()
    rows = records()
    if mutation == "tile": rows[0]["tile_parents"] = 8
    elif mutation == "routes": rows[0]["route_calls"] = 24
    elif mutation == "missing": del rows[1]
    elif mutation == "duplicate": rows.insert(2, copy.deepcopy(rows[1]))
    elif mutation == "order": rows[1], rows[2] = rows[2], rows[1]
    elif mutation == "nan": rows[1]["ms"] = float("nan")
    elif mutation == "unknown": rows[1]["variant"] = "baseline"
    elif mutation == "missing_check": rows.pop()
    with pytest.raises(ValueError):
        parse(m, rows, returncode=9 if mutation == "exit" else 0)


def test_plan_filters_oversized_tiles_and_reverses_cases_not_only_batches():
    m = implementation()
    assert m.run_plan([16, 64], [8, 32], 2) == [
        (0, 16, 8), (0, 64, 8), (0, 64, 32),
        (1, 64, 32), (1, 64, 8), (1, 16, 8)]
    for batches, tiles, passes in [([], [8], 1), ([16], [], 1), ([16], [32], 1),
                                    ([16], [0], 1), ([16], [8, 8], 1), ([16], [8], 0)]:
        with pytest.raises(ValueError):
            m.run_plan(batches, tiles, passes)


def test_plan_rejects_native_graph_tile_limit_before_running():
    with pytest.raises(ValueError, match="32"):
        implementation().run_plan([4096], [8], 1)


def test_sample_timestamps_are_preserved_but_must_be_finite_and_ordered():
    m = implementation()
    rows = records()
    rows[1].update(start_unix_seconds=100.0, end_unix_seconds=100.01)
    assert parse(m, rows)["samples"][0]["end_unix_seconds"] == 100.01
    for end in (99.0, float("nan")):
        rows[1]["end_unix_seconds"] = end
        with pytest.raises(ValueError):
            parse(m, rows)


def fake_binary(tmp_path, fail=False):
    source = tmp_path / "fake_locality.py"
    source.write_text(
        "import argparse,json,sys\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--locality',action='store_true')\n"
        "p.add_argument('--geometry',action='store_true')\n"
        "for k in ['parents','tile-parents','samples','warmup']: p.add_argument('--'+k,type=int)\n"
        "a=p.parse_args()\n"
        f"rows=json.loads({json.dumps(records())!r})\n"
        "rows[0].update(parents=a.parents,tile_parents=a.tile_parents)\n"
        "assert a.locality != a.geometry\n"
        "if a.geometry:\n"
        " rows[0].update(experiment='geometry',candidate_cta=[64,64,32],candidate_warp=[32,32,32])\n"
        " for r in rows[1:]: r['variant']={'half2':'half2','tiled':'compact','compact':'compact64'}[r['variant']]\n"
        "print('CPU child diagnostics',flush=True)\n"
        "for r in rows:\n"
        " if r['type']=='sample': r['parents']=a.parents\n"
        " print(json.dumps(r),flush=True)\n"
        f"sys.exit({9 if fail else 0})\n", encoding="utf-8")
    binary = tmp_path / ("fake.cmd" if os.name == "nt" else "fake")
    if os.name == "nt":
        binary.write_text(f'@"{sys.executable}" "%~dp0fake_locality.py" %*\n', encoding="utf-8")
    else:
        import shlex
        binary.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(source))} "$@"\n')
        binary.chmod(0o755)
    return binary


def test_runner_retains_raw_telemetry_hashes_and_fail_closed_summary(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m, "gpu_metadata", lambda: {"status": "cpu_fixture", "stdout": "sample"})
    result = m.run_locality(binary=fake_binary(tmp_path), output=tmp_path / "out",
                            batches=[256], tiles=[16], samples=3, warmup=2, passes=2)
    assert result["status"] == "complete"
    assert len(result["runs"]) == 2
    assert len(result["fingerprints"]["binary"]["sha256"]) == 64
    assert "scripts/e2e57_locality.py" in result["fingerprints"]["sources"]
    for run in result["runs"]:
        telemetry = json.loads((tmp_path / "out" / run["telemetry_file"]).read_text())
        assert telemetry["samples"][0]["query"]["status"] == "cpu_fixture"
        assert "CPU child diagnostics" in (tmp_path / "out" / run["raw_log"]).read_text()
    assert "by_parents" not in result  # no pooled causal batch/locality optimum
    with pytest.raises(FileExistsError):
        m.run_locality(binary=tmp_path / ("fake.cmd" if os.name == "nt" else "fake"),
                       output=tmp_path / "out", batches=[256], tiles=[16], samples=3)


def test_runner_preserves_failed_log_and_never_launches_next_case(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="exit"):
        m.run_locality(binary=fake_binary(tmp_path, fail=True), output=output,
                       batches=[256], tiles=[8, 16], samples=3, warmup=2, passes=1)
    result = json.loads((output / "summary.json").read_text())
    assert result["status"] == "failed"
    assert result["failure"]["tile_parents"] == 8
    assert len(list(output.glob("run_*.log"))) == 1
    assert len(list(output.glob("run_*_telemetry.json"))) == 1


def test_geometry_runner_invokes_real_child_with_explicit_mode(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_locality(binary=fake_binary(tmp_path), output=tmp_path / "geometry",
                            batches=[256], tiles=[16], samples=3, warmup=2, passes=1,
                            experiment="geometry")
    assert result["status"] == "complete"
    assert result["requested"]["experiment"] == "geometry"
    run = result["runs"][0]
    assert "--geometry" in run["command"] and "--locality" not in run["command"]
    assert run["summary"]["paired_compact_over_compact64"]["p50"] == 1.5

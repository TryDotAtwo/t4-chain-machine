"""Fail-closed sweep contracts, using CPU JSONL fixtures only."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "e2e57_sweep.py"


def implementation():
    assert SCRIPT.is_file(), "native sweep parser/runner must exist"
    spec = importlib.util.spec_from_file_location("e2e57_sweep", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records(parents=16, samples=3):
    rows = [{"type": "metadata", "gpu": "Tesla T4", "cc": "7.5",
             "parents": parents, "seed": 1729, "weight_mode": "deterministic_nonzero",
             "base_calls": 24, "routes": 66, "route_calls": 234,
             "total_core_calls": 258, "warmup": 2, "samples": samples,
             "workspace_bytes": 123456, "l2_bytes": 4194304}]
    for sample in range(samples):
        order = ("baseline", "half2") if sample % 2 == 0 else ("half2", "baseline")
        for variant in order:
            rows.append({"type": "sample", "variant": variant, "sample": sample,
                         "parents": parents, "ms": (sample + 1) * (2.0 if variant == "baseline" else 1.0)})
    for variant in ("baseline", "half2"):
        rows.append({"type": "check", "variant": variant, "finite": True,
                     "max_abs_score": 0.5, "checksum": 1.25})
    return rows


def parse(module, rows, **kwargs):
    return module.parse_run("\n".join(json.dumps(row) for row in rows),
                            expected_parents=16, expected_samples=3,
                            expected_warmup=2, **kwargs)


def test_summary_uses_paired_samples_and_exact_useful_flops():
    module = implementation()
    result = module.summarize_run(parse(module, records()))
    assert module.useful_flops_per_parent() == 23_073_755_136
    assert result["variants"]["baseline"]["p50_ms"] == 4.0
    assert result["variants"]["baseline"]["p95_ms"] == pytest.approx(5.8)
    assert result["variants"]["half2"]["parents_per_second"] == 8000.0
    assert result["variants"]["half2"]["useful_tflops_per_second"] == pytest.approx(184.590041088)
    assert result["paired_baseline_over_half2"]["ratios"] == [2.0, 2.0, 2.0]
    assert result["paired_baseline_over_half2"]["p50"] == 2.0


@pytest.mark.parametrize("field,value", [
    ("base_calls", 23), ("routes", 65), ("route_calls", 233),
    ("total_core_calls", 257), ("seed", 0), ("weight_mode", "zero"),
    ("parents", 32), ("samples", 2), ("warmup", 1), ("cc", "8.0"),
    ("workspace_bytes", -1), ("l2_bytes", 0),
])
def test_parser_rejects_wrong_metadata(field, value):
    module = implementation()
    rows = records()
    rows[0][field] = value
    with pytest.raises(ValueError):
        parse(module, rows)


@pytest.mark.parametrize("field,value", [
    ("ms", 0), ("ms", -2), ("ms", float("nan")), ("ms", float("inf")),
    ("ms", True), ("parents", 32), ("sample", 3), ("sample", True),
    ("variant", "other"),
])
def test_parser_rejects_invalid_sample(field, value):
    module = implementation()
    rows = records()
    rows[1][field] = value
    with pytest.raises(ValueError):
        parse(module, rows)


@pytest.mark.parametrize("field,value", [
    ("finite", False), ("finite", 1), ("max_abs_score", 0),
    ("max_abs_score", float("nan")), ("checksum", float("inf")),
])
def test_parser_rejects_failed_finite_or_nonzero_checks(field, value):
    module = implementation()
    rows = records()
    rows[-1][field] = value
    with pytest.raises(ValueError):
        parse(module, rows)


@pytest.mark.parametrize("mutation", ["missing_sample", "duplicate_sample", "missing_check",
                                     "duplicate_check", "missing_metadata", "duplicate_metadata",
                                     "failed_record", "wrong_pair_order"])
def test_parser_rejects_incomplete_or_ambiguous_runs(mutation):
    module = implementation()
    rows = records()
    if mutation == "missing_sample":
        del rows[1]
    elif mutation == "duplicate_sample":
        rows.insert(2, copy.deepcopy(rows[1]))
    elif mutation == "missing_check":
        rows.pop()
    elif mutation == "duplicate_check":
        rows.append(copy.deepcopy(rows[-1]))
    elif mutation == "missing_metadata":
        del rows[0]
    elif mutation == "duplicate_metadata":
        rows.insert(0, copy.deepcopy(rows[0]))
    elif mutation == "failed_record":
        rows.append({"type": "error", "message": "CUDA failure"})
    else:
        rows[3], rows[4] = rows[4], rows[3]
    with pytest.raises(ValueError):
        parse(module, rows)


def test_parser_rejects_nonzero_exit_even_with_complete_output():
    module = implementation()
    with pytest.raises(ValueError, match="exit"):
        parse(module, records(), returncode=1)


def test_parser_accepts_human_diagnostics_but_not_malformed_json():
    module = implementation()
    content = "diagnostic: warmup starts\n" + "\n".join(map(json.dumps, records()))
    result = module.parse_run(content, expected_parents=16, expected_samples=3, expected_warmup=2)
    assert len(result["samples"]) == 6
    with pytest.raises(ValueError):
        module.parse_run(content + '\n{"type":', expected_parents=16,
                         expected_samples=3, expected_warmup=2)


def test_plan_reverses_every_second_pass_and_preserves_explicit_batches():
    module = implementation()
    assert module.run_plan([16, 32, 64], 2) == [(0, 16), (0, 32), (0, 64),
                                              (1, 64), (1, 32), (1, 16)]
    for batches, passes in [([], 2), ([0], 2), ([16, 16], 2), ([16], 0)]:
        with pytest.raises(ValueError):
            module.run_plan(batches, passes)


def fake_binary(tmp_path, *, fail=False):
    """A real CPU child process with the native CLI/JSONL boundary."""
    script = tmp_path / "fake_benchmark.py"
    script.write_text(
        "import argparse,json,sys\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('--sweep',action='store_true')\n"
        "p.add_argument('--parents',type=int,required=True)\n"
        "p.add_argument('--samples',type=int,required=True)\n"
        "p.add_argument('--warmup',type=int,required=True)\n"
        "a=p.parse_args()\n"
        f"rows=json.loads({json.dumps(records())!r})\n"
        "rows[0]['parents']=a.parents\n"
        "print('CPU fixture diagnostic',flush=True)\n"
        "for row in rows:\n"
        " if row['type']=='sample': row['parents']=a.parents\n"
        " print(json.dumps(row),flush=True)\n"
        f"sys.exit({9 if fail else 0})\n", encoding="utf-8")
    if os.name == "nt":
        binary = tmp_path / "fake_benchmark.cmd"
        binary.write_text(f'@"{sys.executable}" "%~dp0fake_benchmark.py" %*\n', encoding="utf-8")
    else:
        import shlex
        binary = tmp_path / "fake_benchmark"
        binary.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n', encoding="utf-8")
        binary.chmod(0o755)
    return binary


def test_runner_retains_streams_fingerprints_and_reversed_pass_summary(tmp_path, monkeypatch):
    module = implementation()
    monkeypatch.setattr(module, "gpu_metadata", lambda: {"status": "CPU fixture"})
    binary = fake_binary(tmp_path)
    source_root = tmp_path / "source"
    for relative in ("native/src/e2e57_sm75.cu", "native/tests/benchmark_e2e57_sm75.cu",
                     "native/include/contract.h", "native/include/kernels.cuh"):
        file = source_root / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("fixture content\n", encoding="utf-8")
    output = tmp_path / "results"
    result = module.run_sweep(binary=binary, output=output, batches=[16, 32], samples=3,
                              warmup=2, passes=2, source_root=source_root)
    assert result["status"] == "complete"
    assert [(run["pass"], run["parents"]) for run in result["runs"]] == [(0, 16), (0, 32), (1, 32), (1, 16)]
    assert len(list(output.glob("*.log"))) == 4
    assert len(list(output.glob("run_*.json"))) == 4
    assert "CPU fixture diagnostic" in (output / result["runs"][0]["raw_log"]).read_text()
    assert len(result["fingerprints"]["binary"]["sha256"]) == 64
    assert len(result["fingerprints"]["sources"]) == 4
    assert "native/include/kernels.cuh" in result["fingerprints"]["sources"]
    assert result["by_parents"]["16"]["variants"]["baseline"]["count"] == 6
    assert result["by_parents"]["16"]["paired_baseline_over_half2"]["p50"] == 2.0
    assert json.loads((output / "summary.json").read_text())["status"] == "complete"
    with pytest.raises(FileExistsError):
        module.run_sweep(binary=binary, output=output, batches=[16], samples=3,
                         warmup=2, passes=1)


def test_runner_preserves_failed_log_and_stops_without_next_batch(tmp_path, monkeypatch):
    module = implementation()
    monkeypatch.setattr(module, "gpu_metadata", lambda: {"status": "CPU fixture"})
    binary = fake_binary(tmp_path, fail=True)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="exit"):
        module.run_sweep(binary=binary, output=output, batches=[16, 32], samples=3,
                         warmup=2, passes=2)
    assert len(list(output.glob("*.log"))) == 1
    assert "CPU fixture diagnostic" in next(output.glob("*.log")).read_text()
    result = json.loads((output / "summary.json").read_text())
    assert result["status"] == "failed"
    assert result["runs"] == []
    assert result["failure"]["parents"] == 16


def test_runner_missing_source_inputs_fail_before_launch(tmp_path, monkeypatch):
    module = implementation()
    monkeypatch.setattr(module, "gpu_metadata", lambda: {"status": "CPU fixture"})
    binary = fake_binary(tmp_path)
    with pytest.raises(FileNotFoundError):
        module.run_sweep(binary=binary, output=tmp_path / "missing", batches=[16],
                         samples=3, warmup=2, passes=1, source_root=tmp_path / "missing_source")

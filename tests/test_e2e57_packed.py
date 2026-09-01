"""CPU contracts for full-batch packed GateUp, not performance evidence."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/e2e57_packed.py"


def implementation():
    assert SCRIPT.is_file(), "packed full-batch orchestration is not implemented"
    spec = importlib.util.spec_from_file_location("e2e57_packed", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records(parents=64, samples=3):
    rows = [{"type": "metadata", "experiment": "packed_gateup", "parents": parents,
             "samples": samples, "warmup": 2, "seed": 1729, "gpu": "Tesla T4", "cc": "7.5",
             "base_calls": 24, "routes": 66, "route_calls": 234, "total_core_calls": 258,
             "weight_mode": "deterministic_nonzero", "state_mode": "synthetic_nonzero",
             "weight_layout": "core_gate_up_interleaved_g_u", "packed_core_cells": 3,
             "workspace_bytes": 123456, "allocated_bytes": 999999, "l2_bytes": 4194304,
             "driver_version": 12080, "runtime_version": 12080, "packing_in_timed_region": False,
             "traffic_counters_measured": False, "tile_parents": 0}]
    def checks(phase):
        return [{"type": "check", "variant": v, "phase": phase, "finite": True,
                 "nonzero_rows": True, "bitwise_equal_control": True,
                 "max_abs_score": 0.5, "checksum": -1.0} for v in ("half2", "packed_gateup")]
    rows += checks("eager") + checks("captured")
    for i in range(samples):
        for variant in (("half2", "packed_gateup") if i % 2 == 0 else ("packed_gateup", "half2")):
            rows.append({"type": "sample", "variant": variant, "sample": i, "parents": parents,
                         "ms": (i + 1) * (6 if variant == "half2" else 3),
                         "start_unix_seconds": 1000 + i, "end_unix_seconds": 1000.5 + i})
    return rows + checks("final")


def parse(module, rows, **kwargs):
    return module.parse_run("\n".join(map(json.dumps, rows)), expected_parents=64,
                            expected_samples=3, expected_warmup=2, **kwargs)


def test_packed_summary_pairs_control_not_compact_and_keeps_raw_samples():
    m = implementation()
    parsed = parse(m, records())
    result = m.summarize_run(parsed)
    assert result["variants"]["packed_gateup"]["sample_ms"] == [3, 6, 9]
    assert result["variants"]["packed_gateup"]["p50_ms"] == 6
    assert result["paired_half2_over_packed_gateup"]["ratios"] == [2, 2, 2]
    assert result["raw_samples"][0]["start_unix_seconds"] == 1000
    assert result["hbm_traffic"] == "not_measured"
    assert set(parsed["checks"]) == {"eager", "captured", "final"}


@pytest.mark.parametrize("field,value", [
    ("experiment", "geometry"), ("packed_core_cells", 2), ("weight_layout", "planar"),
    ("weight_mode", "zero"), ("state_mode", "zero"), ("tile_parents", 8),
    ("total_core_calls", 24), ("cc", "8.6"), ("traffic_counters_measured", True),
    ("packing_in_timed_region", True), ("gpu", 42), ("allocated_bytes", 0),
    ("driver_version", 0), ("runtime_version", 0),
])
def test_rejects_wrong_fixture_or_runtime(field, value):
    rows = records()
    rows[0][field] = value
    with pytest.raises(ValueError):
        parse(implementation(), rows)


def test_paired_median_is_not_the_ratio_of_separate_medians():
    rows = records()
    for row in rows:
        if row["type"] == "sample":
            row["ms"] = {"half2": [6, 12, 100], "packed_gateup": [3, 100, 9]}[row["variant"]][row["sample"]]
    m = implementation()
    summary = m.summarize_run(parse(m, rows))
    assert summary["paired_half2_over_packed_gateup"]["p50"] == 2
    assert summary["variants"]["half2"]["p50_ms"] / summary["variants"]["packed_gateup"]["p50_ms"] == pytest.approx(4 / 3)


@pytest.mark.parametrize("phase", ["eager", "captured", "final"])
@pytest.mark.parametrize("field", ["finite", "nonzero_rows", "bitwise_equal_control"])
def test_every_phase_must_pass_all_output_gates(phase, field):
    rows = records()
    next(r for r in rows if r.get("phase") == phase and r["variant"] == "packed_gateup")[field] = False
    with pytest.raises(ValueError):
        parse(implementation(), rows)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong_variant", "order", "timestamp", "late_precheck"])
def test_rejects_incomplete_or_untrustworthy_run(mutation):
    rows = records()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(dict(rows[-1]))
    elif mutation == "wrong_variant":
        rows[5]["variant"] = "compact"
    elif mutation == "order":
        rows[5], rows[6] = rows[6], rows[5]
    elif mutation == "timestamp":
        rows[5]["end_unix_seconds"] = 1
    else:
        rows.append(rows.pop(1))
    with pytest.raises(ValueError):
        parse(implementation(), rows)


def fake_binary(tmp_path, fail=False):
    source = tmp_path / "fake_packed.py"
    source.write_text(
        "import argparse,json,sys\n"
        "p=argparse.ArgumentParser()\n"
        "g=p.add_mutually_exclusive_group(required=True)\n"
        "g.add_argument('--packed-gateup',action='store_true')\n"
        "g.add_argument('--output-norm',action='store_true')\n"
        "g.add_argument('--down-next-norm',action='store_true')\n"
        "g.add_argument('--down-route-mix',action='store_true')\n"
        "g.add_argument('--down-route-mix-next-start',action='store_true')\n"
        "g.add_argument('--down-route-mix-next-start-k16',action='store_true')\n"
        "g.add_argument('--down-fused-k16-256',action='store_true')\n"
        "for k in ['parents','samples','warmup']: p.add_argument('--'+k,type=int,required=True)\n"
        "a=p.parse_args()\n"
        f"rows=json.loads({json.dumps(records())!r})\n"
        "rows[0].update(parents=a.parents,samples=a.samples,warmup=a.warmup)\n"
        "if a.output_norm or a.down_next_norm or a.down_route_mix or a.down_route_mix_next_start or a.down_route_mix_next_start_k16 or a.down_fused_k16_256:\n"
        " rows[0].update(experiment='output_norm',fused_core_output_norm_calls=258)\n"
        " for r in rows[1:]:\n"
        "  r['variant']={'half2':'packed_gateup','packed_gateup':'output_norm'}[r['variant']]\n"
        "  if r.get('phase')=='captured':\n"
        "   n=2000 if r['variant']=='packed_gateup' else 1742\n"
        "   r.update(graph_nodes=n,graph_kernel_nodes=n)\n"
        "if a.down_next_norm or a.down_route_mix or a.down_route_mix_next_start or a.down_route_mix_next_start_k16 or a.down_fused_k16_256:\n"
        " rows[0].update(experiment='down_next_norm',fused_core_down_next_norm_transitions=191)\n"
        " for r in rows[1:]:\n"
        "  r['variant']={'packed_gateup':'output_norm','output_norm':'down_next_norm'}[r['variant']]\n"
        "  if r.get('phase')=='captured':\n"
        "   n=1742 if r['variant']=='output_norm' else 1551\n"
        "   r.update(graph_nodes=n,graph_kernel_nodes=n)\n"
        "if a.down_route_mix or a.down_route_mix_next_start or a.down_route_mix_next_start_k16 or a.down_fused_k16_256:\n"
        " rows[0].update(experiment='down_route_mix',fused_core_down_route_mix_endpoints=66)\n"
        " for r in rows[1:]:\n"
        "  r['variant']={'output_norm':'down_next_norm','down_next_norm':'down_route_mix'}[r['variant']]\n"
        "  if r.get('phase')=='captured':\n"
        "   n=1551 if r['variant']=='down_next_norm' else 1485\n"
        "   r.update(graph_nodes=n,graph_kernel_nodes=n)\n"
        "if a.down_route_mix_next_start or a.down_route_mix_next_start_k16 or a.down_fused_k16_256:\n"
        " rows[0].update(experiment='down_route_mix_next_start',fused_core_down_route_mix_next_start_transitions=65)\n"
        " for r in rows[1:]:\n"
        "  r['variant']={'down_next_norm':'down_route_mix','down_route_mix':'down_route_mix_next_start'}[r['variant']]\n"
        "  if r.get('phase')=='captured':\n"
        "   n=1485 if r['variant']=='down_route_mix' else 1420\n"
        "   r.update(graph_nodes=n,graph_kernel_nodes=n)\n"
        "if a.down_route_mix_next_start_k16:\n"
        " rows[0].update(experiment='down_route_mix_next_start_k16',fused_core_down_route_mix_next_start_k16_transitions=65)\n"
        " for r in rows[1:]:\n"
        "  r['variant']={'down_route_mix':'down_route_mix_next_start','down_route_mix_next_start':'down_route_mix_next_start_k16'}[r['variant']]\n"
        "  if r.get('phase')=='captured': r.update(graph_nodes=1420,graph_kernel_nodes=1420)\n"
        "if a.down_fused_k16_256:\n"
        " rows[0].update(experiment='down_fused_k16_256',fused_core_down_next_norm_k16_transitions=191,fused_core_down_route_mix_next_start_k16_transitions=65)\n"
        " for r in rows[1:]:\n"
        "  r['variant']={'down_route_mix':'down_route_mix_next_start','down_route_mix_next_start':'down_fused_k16_256'}[r['variant']]\n"
        "  if r.get('phase')=='captured': r.update(graph_nodes=1420,graph_kernel_nodes=1420)\n"
        "print('CPU child fixture',flush=True)\n"
        "for r in rows:\n"
        " if r['type']=='sample': r['parents']=a.parents\n"
        " print(json.dumps(r),flush=True)\n"
        f"sys.exit({9 if fail else 0})\n", encoding="utf-8")
    binary = tmp_path / ("fake.cmd" if os.name == "nt" else "fake")
    if os.name == "nt":
        binary.write_text(f'@"{sys.executable}" "%~dp0fake_packed.py" %*\n', encoding="utf-8")
    else:
        import shlex
        binary.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(source))} "$@"\n')
        binary.chmod(0o755)
    return binary


def test_real_child_invocation_retains_reversed_passes_raw_logs_hashes_and_telemetry(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_packed(binary=fake_binary(tmp_path), output=tmp_path / "out",
                          batches=[64, 256], samples=3, warmup=2, passes=2)
    assert result["status"] == "complete"
    assert [r["parents"] for r in result["runs"]] == [64, 256, 256, 64]
    assert "by_parents" not in result
    assert len(result["fingerprints"]["binary"]["sha256"]) == 64
    assert "scripts/e2e57_packed.py" in result["fingerprints"]["sources"]
    for run in result["runs"]:
        telemetry = json.loads((tmp_path / "out" / run["telemetry_file"]).read_text())
        assert telemetry["monitor_stopped"] is True
        assert telemetry["samples"][0]["query"]["status"] == "cpu_fixture"
        assert "CPU child fixture" in (tmp_path / "out" / run["raw_log"]).read_text()


def test_failure_preserves_partial_artifacts_and_stops_before_next_batch(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="exit"):
        m.run_packed(binary=fake_binary(tmp_path, fail=True), output=output,
                     batches=[64, 256], samples=3, warmup=2, passes=2)
    assert json.loads((output / "summary.json").read_text())["status"] == "failed"
    assert len(list(output.glob("run_*.log"))) == 1


@pytest.mark.parametrize("kwargs", [{"batches": [4097]}, {"samples": 1}, {"warmup": 0}, {"passes": 0}])
def test_invalid_native_bounds_rejected_before_output_creation(tmp_path, kwargs):
    options = dict(binary=tmp_path / "missing", output=tmp_path / "out", batches=[64])
    options.update(kwargs)
    with pytest.raises(ValueError):
        implementation().run_packed(**options)
    assert not (tmp_path / "out").exists()


def output_norm_records():
    rows = records()
    rows[0].update(experiment="output_norm", fused_core_output_norm_calls=258)
    for row in rows[1:]:
        row["variant"] = {"half2": "packed_gateup", "packed_gateup": "output_norm"}[row["variant"]]
        if row.get("phase") == "captured":
            nodes = 2000 if row["variant"] == "packed_gateup" else 1742
            row.update(graph_nodes=nodes, graph_kernel_nodes=nodes)
    return rows


def test_output_norm_compares_to_packed_control_and_validates_258_fewer_nodes():
    m = implementation()
    result = m.summarize_run(parse(m, output_norm_records(), expected_experiment="output_norm"))
    assert set(result["variants"]) == {"packed_gateup", "output_norm"}
    assert result["paired_packed_gateup_over_output_norm"]["p50"] == 2
    assert result["graph_node_reduction"] == 258
    assert result["graph_kernel_node_reduction"] == 258


@pytest.mark.parametrize("mutation", ["wrong_control", "wrong_mode", "missing_nodes", "wrong_nodes", "wrong_kernels", "wrong_call_count"])
def test_output_norm_rejects_nonmatched_variant_or_fusion_identity(mutation):
    rows = output_norm_records()
    candidate = next(r for r in rows if r.get("phase") == "captured" and r["variant"] == "output_norm")
    if mutation == "wrong_control":
        rows[1]["variant"] = "half2"
    elif mutation == "wrong_mode":
        rows[0]["experiment"] = "packed_gateup"
    elif mutation == "missing_nodes":
        candidate.pop("graph_nodes")
    elif mutation == "wrong_nodes":
        candidate["graph_nodes"] = 1741
    elif mutation == "wrong_kernels":
        candidate["graph_kernel_nodes"] = 1743
    else:
        rows[0]["fused_core_output_norm_calls"] = 24
    with pytest.raises(ValueError):
        parse(implementation(), rows, expected_experiment="output_norm")


@pytest.mark.parametrize("phase", ["eager", "captured", "final"])
@pytest.mark.parametrize("field", ["finite", "nonzero_rows", "bitwise_equal_control"])
def test_output_norm_requires_every_output_gate(phase, field):
    rows = output_norm_records()
    next(r for r in rows if r.get("phase") == phase and r["variant"] == "output_norm")[field] = False
    with pytest.raises(ValueError):
        parse(implementation(), rows, expected_experiment="output_norm")


def test_output_norm_runner_invokes_explicit_native_mode_and_retains_paired_summary(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_packed(binary=fake_binary(tmp_path), output=tmp_path / "out",
        batches=[64], samples=3, warmup=2, passes=1, experiment="output_norm")
    assert result["experiment"] == "output_norm"
    run = result["runs"][0]
    assert "--output-norm" in run["command"] and "--packed-gateup" not in run["command"]
    assert run["summary"]["paired_packed_gateup_over_output_norm"]["p50"] == 2
    with pytest.raises(ValueError):
        parse(m, output_norm_records())  # Never autodetect a different experiment.


def down_next_norm_records():
    rows = output_norm_records()
    rows[0].update(experiment="down_next_norm", fused_core_down_next_norm_transitions=191)
    for row in rows[1:]:
        row["variant"] = {
            "packed_gateup": "output_norm", "output_norm": "down_next_norm",
        }[row["variant"]]
        if row.get("phase") == "captured":
            nodes = 1742 if row["variant"] == "output_norm" else 1551
            row.update(graph_nodes=nodes, graph_kernel_nodes=nodes)
    return rows


def test_down_next_norm_compares_to_output_norm_and_validates_191_fused_transitions():
    m = implementation()
    result = m.summarize_run(parse(
        m, down_next_norm_records(), expected_experiment="down_next_norm"))
    assert set(result["variants"]) == {"output_norm", "down_next_norm"}
    assert result["paired_output_norm_over_down_next_norm"]["p50"] == 2
    assert result["graph_node_reduction"] == 191
    assert result["graph_kernel_node_reduction"] == 191


@pytest.mark.parametrize("mutation", ["wrong_control", "missing_nodes", "wrong_nodes", "wrong_count"])
def test_down_next_norm_rejects_wrong_scope_or_unmatched_control(mutation):
    rows = down_next_norm_records()
    candidate = next(r for r in rows if r.get("phase") == "captured" and r["variant"] == "down_next_norm")
    if mutation == "wrong_control":
        rows[1]["variant"] = "packed_gateup"
    elif mutation == "missing_nodes":
        candidate.pop("graph_nodes")
    elif mutation == "wrong_nodes":
        candidate["graph_nodes"] -= 1
    else:
        rows[0]["fused_core_down_next_norm_transitions"] = 190
    with pytest.raises(ValueError):
        parse(implementation(), rows, expected_experiment="down_next_norm")


def test_down_next_norm_runner_uses_explicit_native_flag(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_packed(binary=fake_binary(tmp_path), output=tmp_path / "out",
        batches=[64], samples=3, warmup=2, passes=1, experiment="down_next_norm")
    run = result["runs"][0]
    assert "--down-next-norm" in run["command"] and "--output-norm" not in run["command"]
    assert run["summary"]["paired_output_norm_over_down_next_norm"]["p50"] == 2


def down_route_mix_records():
    rows = down_next_norm_records()
    rows[0].update(experiment="down_route_mix", fused_core_down_route_mix_endpoints=66)
    for row in rows[1:]:
        row["variant"] = {
            "output_norm": "down_next_norm", "down_next_norm": "down_route_mix",
        }[row["variant"]]
        if row.get("phase") == "captured":
            nodes = 1551 if row["variant"] == "down_next_norm" else 1485
            row.update(graph_nodes=nodes, graph_kernel_nodes=nodes)
    return rows


def test_down_route_mix_compares_to_v22_and_validates_66_fused_endpoints():
    m = implementation()
    result = m.summarize_run(parse(
        m, down_route_mix_records(), expected_experiment="down_route_mix"))
    assert set(result["variants"]) == {"down_next_norm", "down_route_mix"}
    assert result["paired_down_next_norm_over_down_route_mix"]["p50"] == 2
    assert result["graph_node_reduction"] == 66
    assert result["graph_kernel_node_reduction"] == 66


@pytest.mark.parametrize("mutation", ["wrong_control", "wrong_nodes", "wrong_count", "wrong_prior_scope"])
def test_down_route_mix_rejects_wrong_scope_or_unmatched_control(mutation):
    rows = down_route_mix_records()
    candidate = next(r for r in rows if r.get("phase") == "captured" and r["variant"] == "down_route_mix")
    if mutation == "wrong_control":
        rows[1]["variant"] = "output_norm"
    elif mutation == "wrong_nodes":
        candidate["graph_nodes"] -= 1
    elif mutation == "wrong_count":
        rows[0]["fused_core_down_route_mix_endpoints"] = 65
    else:
        rows[0]["fused_core_down_next_norm_transitions"] = 190
    with pytest.raises(ValueError):
        parse(implementation(), rows, expected_experiment="down_route_mix")


def test_down_route_mix_runner_uses_explicit_native_flag(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_packed(binary=fake_binary(tmp_path), output=tmp_path / "out",
        batches=[64], samples=3, warmup=2, passes=1, experiment="down_route_mix")
    run = result["runs"][0]
    assert "--down-route-mix" in run["command"] and "--down-next-norm" not in run["command"]
    assert run["summary"]["paired_down_next_norm_over_down_route_mix"]["p50"] == 2


def down_route_mix_next_start_records():
    rows = down_route_mix_records()
    rows[0].update(
        experiment="down_route_mix_next_start",
        fused_core_down_route_mix_next_start_transitions=65,
    )
    for row in rows[1:]:
        row["variant"] = {
            "down_next_norm": "down_route_mix",
            "down_route_mix": "down_route_mix_next_start",
        }[row["variant"]]
        if row.get("phase") == "captured":
            nodes = 1485 if row["variant"] == "down_route_mix" else 1420
            row.update(graph_nodes=nodes, graph_kernel_nodes=nodes)
    return rows


def test_down_route_mix_next_start_compares_to_v23_and_validates_65_transitions():
    m = implementation()
    result = m.summarize_run(parse(
        m, down_route_mix_next_start_records(),
        expected_experiment="down_route_mix_next_start"))
    assert set(result["variants"]) == {
        "down_route_mix", "down_route_mix_next_start"}
    assert result["paired_down_route_mix_over_down_route_mix_next_start"]["p50"] == 2
    assert result["graph_node_reduction"] == 65
    assert result["graph_kernel_node_reduction"] == 65


@pytest.mark.parametrize("mutation", ["wrong_control", "wrong_nodes", "wrong_count", "wrong_prior_scope"])
def test_down_route_mix_next_start_rejects_wrong_scope_or_unmatched_control(mutation):
    rows = down_route_mix_next_start_records()
    candidate = next(r for r in rows
                     if r.get("phase") == "captured" and
                     r["variant"] == "down_route_mix_next_start")
    if mutation == "wrong_control":
        rows[1]["variant"] = "down_next_norm"
    elif mutation == "wrong_nodes":
        candidate["graph_nodes"] -= 1
    elif mutation == "wrong_count":
        rows[0]["fused_core_down_route_mix_next_start_transitions"] = 64
    else:
        rows[0]["fused_core_down_route_mix_endpoints"] = 65
    with pytest.raises(ValueError):
        parse(implementation(), rows,
              expected_experiment="down_route_mix_next_start")


def test_down_route_mix_next_start_runner_uses_explicit_native_flag(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_packed(
        binary=fake_binary(tmp_path), output=tmp_path / "out",
        batches=[64], samples=3, warmup=2, passes=1,
        experiment="down_route_mix_next_start")
    run = result["runs"][0]
    assert "--down-route-mix-next-start" in run["command"]
    assert run["summary"][
        "paired_down_route_mix_over_down_route_mix_next_start"]["p50"] == 2


def down_route_mix_next_start_k16_records():
    rows = down_route_mix_next_start_records()
    rows[0].update(
        experiment="down_route_mix_next_start_k16",
        fused_core_down_route_mix_next_start_k16_transitions=65,
    )
    for row in rows[1:]:
        row["variant"] = {
            "down_route_mix": "down_route_mix_next_start",
            "down_route_mix_next_start": "down_route_mix_next_start_k16",
        }[row["variant"]]
        if row.get("phase") == "captured":
            row.update(graph_nodes=1420, graph_kernel_nodes=1420)
    return rows


def test_k16_compares_to_v24_with_identical_graph_and_exact_scope():
    m = implementation()
    result = m.summarize_run(parse(
        m, down_route_mix_next_start_k16_records(),
        expected_experiment="down_route_mix_next_start_k16"))
    assert set(result["variants"]) == {
        "down_route_mix_next_start", "down_route_mix_next_start_k16"}
    assert result[
        "paired_down_route_mix_next_start_over_down_route_mix_next_start_k16"
    ]["p50"] == 2
    assert result["graph_node_reduction"] == 0
    assert result["graph_kernel_node_reduction"] == 0


@pytest.mark.parametrize("mutation", ["wrong_control", "wrong_nodes", "wrong_count"])
def test_k16_rejects_unmatched_control_or_geometry_scope(mutation):
    rows = down_route_mix_next_start_k16_records()
    candidate = next(r for r in rows if r.get("phase") == "captured" and
                     r["variant"] == "down_route_mix_next_start_k16")
    if mutation == "wrong_control":
        rows[1]["variant"] = "down_route_mix"
    elif mutation == "wrong_nodes":
        candidate["graph_nodes"] -= 1
    else:
        rows[0]["fused_core_down_route_mix_next_start_k16_transitions"] = 64
    with pytest.raises(ValueError):
        parse(implementation(), rows,
              expected_experiment="down_route_mix_next_start_k16")


def test_k16_runner_uses_explicit_native_flag(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_packed(
        binary=fake_binary(tmp_path), output=tmp_path / "out",
        batches=[256], samples=3, warmup=2, passes=1,
        experiment="down_route_mix_next_start_k16")
    run = result["runs"][0]
    assert "--down-route-mix-next-start-k16" in run["command"]
    assert run["summary"][
        "paired_down_route_mix_next_start_over_down_route_mix_next_start_k16"
    ]["p50"] == 2


def down_fused_k16_256_records():
    rows = down_route_mix_next_start_records()
    rows[0].update(
        experiment="down_fused_k16_256",
        fused_core_down_next_norm_k16_transitions=191,
        fused_core_down_route_mix_next_start_k16_transitions=65,
    )
    for row in rows[1:]:
        row["variant"] = {
            "down_route_mix": "down_route_mix_next_start",
            "down_route_mix_next_start": "down_fused_k16_256",
        }[row["variant"]]
        if row.get("phase") == "captured":
            row.update(graph_nodes=1420, graph_kernel_nodes=1420)
    return rows


def test_fused_k16_256_compares_to_v24_with_identical_graph_and_scope():
    m = implementation()
    result = m.summarize_run(parse(
        m, down_fused_k16_256_records(),
        expected_experiment="down_fused_k16_256"))
    assert set(result["variants"]) == {
        "down_route_mix_next_start", "down_fused_k16_256"}
    assert result[
        "paired_down_route_mix_next_start_over_down_fused_k16_256"
    ]["p50"] == 2
    assert result["graph_node_reduction"] == 0
    assert result["graph_kernel_node_reduction"] == 0


@pytest.mark.parametrize("field,value", [
    ("fused_core_down_next_norm_k16_transitions", 190),
    ("fused_core_down_route_mix_next_start_k16_transitions", 64),
])
def test_fused_k16_256_rejects_incomplete_geometry_scope(field, value):
    rows = down_fused_k16_256_records()
    rows[0][field] = value
    with pytest.raises(ValueError):
        parse(implementation(), rows, expected_experiment="down_fused_k16_256")


def test_fused_k16_256_runner_uses_explicit_native_flag(tmp_path, monkeypatch):
    m = implementation()
    monkeypatch.setattr(m.monitor, "gpu_metadata", lambda: {"status": "cpu_fixture"})
    result = m.run_packed(
        binary=fake_binary(tmp_path), output=tmp_path / "out",
        batches=[128], samples=3, warmup=2, passes=1,
        experiment="down_fused_k16_256")
    run = result["runs"][0]
    assert "--down-fused-k16-256" in run["command"]
    assert run["summary"][
        "paired_down_route_mix_next_start_over_down_fused_k16_256"
    ]["p50"] == 2


def qkv_n128_records():
    rows = down_route_mix_next_start_records()
    rows[0].update(experiment="qkv_n128", core_qkv_n128_calls=258)
    for row in rows[1:]:
        row["variant"] = {
            "down_route_mix": "down_route_mix_next_start",
            "down_route_mix_next_start": "qkv_n128",
        }[row["variant"]]
        if row.get("phase") == "captured":
            row.update(graph_nodes=1420, graph_kernel_nodes=1420)
    return rows


def test_qkv_n128_compares_to_v24_with_identical_graph_and_full_scope():
    module = implementation()
    result = module.summarize_run(parse(
        module, qkv_n128_records(), expected_experiment="qkv_n128"))
    assert set(result["variants"]) == {
        "down_route_mix_next_start", "qkv_n128"}
    assert result[
        "paired_down_route_mix_next_start_over_qkv_n128"]["p50"] == 2
    assert result["graph_node_reduction"] == 0
    assert result["graph_kernel_node_reduction"] == 0


@pytest.mark.parametrize("mutation", ["wrong_scope", "wrong_nodes"])
def test_qkv_n128_rejects_partial_scope_or_changed_topology(mutation):
    rows = qkv_n128_records()
    if mutation == "wrong_scope":
        rows[0]["core_qkv_n128_calls"] = 257
    else:
        next(row for row in rows if row.get("phase") == "captured" and
             row["variant"] == "qkv_n128")["graph_nodes"] -= 1
    with pytest.raises(ValueError):
        parse(implementation(), rows, expected_experiment="qkv_n128")

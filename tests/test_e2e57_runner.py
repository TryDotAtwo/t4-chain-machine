"""CPU orchestration gates; only the external CUDA/Kaggle process boundary is fake."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_kaggle_e2e57.py"


def runner_fixture(tmp_path, monkeypatch, fail=None, experiment="packed_gateup"):
    spec = importlib.util.spec_from_file_location("run_kaggle_e2e57", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    root, output = tmp_path / "source", tmp_path / "output"
    root.mkdir()
    output.mkdir()
    (root / "source_manifest.json").write_text(json.dumps({"files": {}}))
    monkeypatch.setattr(m, "__file__", str(root / "scripts/run_kaggle_e2e57.py"))
    monkeypatch.chdir(output)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--experiment", experiment])
    monkeypatch.setattr(m.shutil, "which", lambda name: "compute-sanitizer")
    calls = []
    def capability(command, **kwargs):
        assert command == ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
        return "7.5\n7.5\n"
    def external(command, *, stdout, stderr, check):
        calls.append(command)
        stage = Path(stdout.name).stem
        stdout.write(f"CPU external-process fixture: {stage}\n")
        if stage == fail:
            return subprocess.CompletedProcess(command, 97)
        if command[0] == "nvcc":
            Path(command[command.index("-o") + 1]).write_bytes(b"CPU binary artifact")
        elif len(command) > 1 and Path(command[1]).name == "parity_e2e57.py":
            Path(command[5]).write_text(json.dumps({"native_comparison": {"byte_exact": True}}))
        elif len(command) > 1 and Path(command[1]).name in (
                "e2e57_packed.py", "e2e57_locality.py", "e2e57_sweep.py"):
            destination = Path(command[command.index("--output") + 1])
            destination.mkdir()
            (destination / "summary.json").write_text(json.dumps({"status": "complete", "runs": []}))
        elif len(command) > 1 and Path(command[1]).name == "e2e57_profile.py":
            destination = Path(command[command.index("--output") + 1])
            destination.mkdir()
            (destination / "summary.json").write_text(json.dumps({
                "status": "complete", "profiled_variant": "down_route_mix_next_start",
                "parents": 64, "tools": {"nsys": {"available": True}},
            }))
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(m.subprocess, "check_output", capability)
    monkeypatch.setattr(m.subprocess, "run", external)
    return m, output, calls


def test_packed_runner_places_all_correctness_gates_before_measurement(tmp_path, monkeypatch):
    m, output, calls = runner_fixture(tmp_path, monkeypatch)
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "complete_native_full66_nonzero_packed_gateup"
    stages = {s["name"]: s for s in result["stages"]}
    names = list(stages)
    required = ["test_paired_swiglu_sm75", "paired_swiglu_memcheck", "paired_swiglu_synccheck",
                "parity_half2", "parity_packed_gateup_b5", "parity_packed_gateup_b17",
                "parity_packed_gateup_b31", "packed_gateup_memcheck", "packed_gateup_synccheck"]
    assert all(names.index(name) < names.index("packed_gateup") for name in required)
    assert names.index("packed_gateup_synccheck") < names.index("paired_swiglu_benchmark") < names.index("packed_gateup")
    isolated = stages["paired_swiglu_benchmark"]["command"]
    assert Path(isolated[0]).name == "test_paired_swiglu_sm75"
    assert isolated[1:] == ["--benchmark"]
    assert "--quick" not in stages["test_paired_swiglu_sm75"]["command"]
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[f"paired_swiglu_{mode}"]["command"]
        assert "--packed-gateup" in stages[f"packed_gateup_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[f"parity_packed_gateup_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_packed_gateup" in command
        assert command[command.index("--parents") + 1] == str(parents)
        assert command[command.index("--compare-native-symbol") + 1] == "t4chain_launch_e2e57_half2_norm_abi"
        assert "--tile-parents" not in command
    measure = stages["packed_gateup"]["command"]
    assert Path(measure[1]).name == "e2e57_packed.py"
    assert measure[measure.index("--batches") + 1] == "64,256"
    assert measure[measure.index("--passes") + 1] == "2"
    assert measure[measure.index("--warmup") + 1] == "3"


@pytest.mark.parametrize("failure", ["paired_swiglu_memcheck", "parity_packed_gateup_b17", "packed_gateup_synccheck", "paired_swiglu_benchmark"])
def test_packed_runner_never_measures_after_failed_gate(tmp_path, monkeypatch, failure):
    m, output, calls = runner_fixture(tmp_path, monkeypatch, fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed"
    assert result["stages"][-1]["name"] == failure
    assert not any(len(c) > 1 and Path(c[1]).name == "e2e57_packed.py" for c in calls)


@pytest.mark.parametrize("experiment", ["sweep", "locality", "geometry"])
def test_prior_modes_keep_their_dispatch_and_do_not_run_packed_experiment(tmp_path, monkeypatch, experiment):
    m, output, calls = runner_fixture(tmp_path, monkeypatch, experiment=experiment)
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == f"complete_native_full66_nonzero_{experiment}"
    assert not any(s["name"].startswith("packed") for s in result["stages"])


def test_output_norm_runner_requires_unit_parity_sanitizers_and_packed_control(tmp_path, monkeypatch):
    m, output, calls = runner_fixture(tmp_path, monkeypatch, experiment="output_norm")
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "complete_native_full66_nonzero_output_norm"
    stages = {s["name"]: s for s in result["stages"]}
    names = list(stages)
    required = ["test_output_residual_norm_sm75", "output_norm_unit_memcheck", "output_norm_unit_synccheck",
                "parity_output_norm_b5", "parity_output_norm_b17", "parity_output_norm_b31",
                "output_norm_memcheck", "output_norm_synccheck", "output_norm_benchmark"]
    assert all(names.index(name) < names.index("output_norm") for name in required)
    assert names.index("output_norm_synccheck") < names.index("output_norm_benchmark")
    assert stages["output_norm_benchmark"]["command"][-1] == "--benchmark"
    assert Path(stages["output_norm_benchmark"]["command"][0]).name == "test_output_residual_norm_sm75"
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[f"output_norm_unit_{mode}"]["command"]
        assert "--output-norm" in stages[f"output_norm_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[f"parity_output_norm_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_output_norm" in command
        assert command[command.index("--compare-native-symbol") + 1] == "t4chain_e2e57_launch_packed_gateup"
    command = stages["output_norm"]["command"]
    assert command[command.index("--experiment") + 1] == "output_norm"
    assert command[command.index("--batches") + 1] == "64,256"
    assert command[command.index("--samples") + 1] == "6"
    assert command[command.index("--passes") + 1] == "2"


@pytest.mark.parametrize("failure", ["output_norm_unit_memcheck", "parity_output_norm_b17", "output_norm_synccheck"])
def test_output_norm_runner_stops_before_timing_on_failed_gate(tmp_path, monkeypatch, failure):
    m, output, calls = runner_fixture(tmp_path, monkeypatch, experiment="output_norm", fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed" and result["stages"][-1]["name"] == failure
    assert not any(len(c) > 1 and Path(c[1]).name == "e2e57_packed.py" for c in calls)


def test_down_next_norm_runner_gates_fullgraph_on_unit_parity_and_sanitizers(tmp_path, monkeypatch):
    m, output, calls = runner_fixture(tmp_path, monkeypatch, experiment="down_next_norm")
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "complete_native_full66_nonzero_down_next_norm"
    stages = {s["name"]: s for s in result["stages"]}
    names = list(stages)
    required = [
        "test_down_residual_next_norm_sm75",
        "down_next_norm_unit_memcheck", "down_next_norm_unit_synccheck",
        "parity_down_next_norm_b5", "parity_down_next_norm_b17", "parity_down_next_norm_b31",
        "down_next_norm_memcheck", "down_next_norm_synccheck",
        "down_next_norm_benchmark",
    ]
    assert all(names.index(name) < names.index("down_next_norm") for name in required)
    assert Path(stages["down_next_norm_benchmark"]["command"][0]).name == "test_down_residual_next_norm_sm75"
    assert stages["down_next_norm_benchmark"]["command"][-1] == "--benchmark"
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[f"down_next_norm_unit_{mode}"]["command"]
        assert "--down-next-norm" in stages[f"down_next_norm_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[f"parity_down_next_norm_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_down_next_norm" in command
        assert command[command.index("--compare-native-symbol") + 1] == "t4chain_e2e57_launch_output_norm"
    command = stages["down_next_norm"]["command"]
    assert command[command.index("--experiment") + 1] == "down_next_norm"


@pytest.mark.parametrize("failure", [
    "down_next_norm_unit_memcheck", "parity_down_next_norm_b17", "down_next_norm_synccheck",
])
def test_down_next_norm_runner_stops_before_timing_on_failed_gate(tmp_path, monkeypatch, failure):
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment="down_next_norm", fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed" and result["stages"][-1]["name"] == failure
    assert not any(len(c) > 1 and Path(c[1]).name == "e2e57_packed.py" for c in calls)


def test_down_route_mix_runner_gates_fullgraph_on_both_fused_units_and_v22_control(tmp_path, monkeypatch):
    m, output, calls = runner_fixture(tmp_path, monkeypatch, experiment="down_route_mix")
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "complete_native_full66_nonzero_down_route_mix"
    stages = {stage["name"]: stage for stage in result["stages"]}
    names = list(stages)
    required = [
        "test_down_residual_next_norm_sm75", "test_down_residual_route_mix_sm75",
        "down_next_norm_unit_memcheck", "down_next_norm_unit_synccheck",
        "down_route_mix_unit_memcheck", "down_route_mix_unit_synccheck",
        "parity_down_route_mix_b5", "parity_down_route_mix_b17", "parity_down_route_mix_b31",
        "down_route_mix_memcheck", "down_route_mix_synccheck", "down_route_mix_benchmark",
    ]
    assert all(names.index(name) < names.index("down_route_mix") for name in required)
    assert Path(stages["down_route_mix_benchmark"]["command"][0]).name == "test_down_residual_route_mix_sm75"
    assert stages["down_route_mix_benchmark"]["command"][-1] == "--benchmark"
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[f"down_route_mix_unit_{mode}"]["command"]
        assert "--down-route-mix" in stages[f"down_route_mix_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[f"parity_down_route_mix_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_down_route_mix" in command
        assert command[command.index("--compare-native-symbol") + 1] == "t4chain_e2e57_launch_down_next_norm"
    command = stages["down_route_mix"]["command"]
    assert command[command.index("--experiment") + 1] == "down_route_mix"


@pytest.mark.parametrize("failure", [
    "down_route_mix_unit_memcheck", "parity_down_route_mix_b17", "down_route_mix_synccheck",
])
def test_down_route_mix_runner_stops_before_timing_on_failed_gate(tmp_path, monkeypatch, failure):
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment="down_route_mix", fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed" and result["stages"][-1]["name"] == failure
    assert not any(len(command) > 1 and Path(command[1]).name == "e2e57_packed.py"
                   for command in calls)


def test_down_route_mix_next_start_runner_gates_fullgraph_on_all_units_and_v23_control(tmp_path, monkeypatch):
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment="down_route_mix_next_start")
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "complete_native_full66_nonzero_down_route_mix_next_start"
    stages = {stage["name"]: stage for stage in result["stages"]}
    names = list(stages)
    required = [
        "test_down_residual_next_norm_sm75",
        "test_down_residual_route_mix_sm75",
        "test_down_residual_route_mix_next_start_sm75",
        "down_next_norm_unit_memcheck", "down_next_norm_unit_synccheck",
        "down_route_mix_unit_memcheck", "down_route_mix_unit_synccheck",
        "down_route_mix_next_start_unit_memcheck",
        "down_route_mix_next_start_unit_synccheck",
        "parity_down_route_mix_next_start_b5",
        "parity_down_route_mix_next_start_b17",
        "parity_down_route_mix_next_start_b31",
        "down_route_mix_next_start_memcheck",
        "down_route_mix_next_start_synccheck",
        "down_route_mix_next_start_benchmark",
    ]
    assert all(names.index(name) < names.index("down_route_mix_next_start")
               for name in required)
    isolated = stages["down_route_mix_next_start_benchmark"]["command"]
    assert Path(isolated[0]).name == "test_down_residual_route_mix_next_start_sm75"
    assert isolated[-1] == "--benchmark"
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[f"down_route_mix_next_start_unit_{mode}"]["command"]
        assert "--down-route-mix-next-start" in stages[
            f"down_route_mix_next_start_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[f"parity_down_route_mix_next_start_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_down_route_mix_next_start" in command
        assert command[command.index("--compare-native-symbol") + 1] == (
            "t4chain_e2e57_launch_down_route_mix")
    command = stages["down_route_mix_next_start"]["command"]
    assert command[command.index("--experiment") + 1] == "down_route_mix_next_start"


@pytest.mark.parametrize("failure", [
    "down_route_mix_next_start_unit_memcheck",
    "parity_down_route_mix_next_start_b17",
    "down_route_mix_next_start_synccheck",
])
def test_down_route_mix_next_start_runner_stops_before_timing_on_failed_gate(
        tmp_path, monkeypatch, failure):
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment="down_route_mix_next_start",
        fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed" and result["stages"][-1]["name"] == failure
    assert not any(len(command) > 1 and Path(command[1]).name == "e2e57_packed.py"
                   for command in calls)


def test_k16_runner_gates_geometry_on_v24_control_and_dedicated_unit(
        tmp_path, monkeypatch):
    experiment = "down_route_mix_next_start_k16"
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment=experiment)
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == f"complete_native_full66_nonzero_{experiment}"
    stages = {stage["name"]: stage for stage in result["stages"]}
    names = list(stages)
    required = [
        "test_down_residual_route_mix_next_start_sm75",
        "test_down_residual_route_mix_next_start_k16_sm75",
        "down_route_mix_next_start_unit_memcheck",
        "down_route_mix_next_start_unit_synccheck",
        "down_route_mix_next_start_k16_unit_memcheck",
        "down_route_mix_next_start_k16_unit_synccheck",
        "parity_down_route_mix_next_start_k16_b5",
        "parity_down_route_mix_next_start_k16_b17",
        "parity_down_route_mix_next_start_k16_b31",
        "down_route_mix_next_start_k16_memcheck",
        "down_route_mix_next_start_k16_synccheck",
        "down_route_mix_next_start_k16_benchmark",
    ]
    assert all(names.index(name) < names.index(experiment) for name in required)
    build = stages[
        "build_test_down_residual_route_mix_next_start_k16_sm75"]["command"]
    assert "-DT4CHAIN_TEST_DOWN_ROUTE_MIX_NEXT_START_K16=1" in build
    isolated = stages["down_route_mix_next_start_k16_benchmark"]["command"]
    assert Path(isolated[0]).name == (
        "test_down_residual_route_mix_next_start_k16_sm75")
    assert isolated[-1] == "--benchmark"
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[
            f"down_route_mix_next_start_k16_unit_{mode}"]["command"]
        assert "--down-route-mix-next-start-k16" in stages[
            f"down_route_mix_next_start_k16_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[
            f"parity_down_route_mix_next_start_k16_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_down_route_mix_next_start_k16" in command
        assert command[command.index("--compare-native-symbol") + 1] == (
            "t4chain_e2e57_launch_down_route_mix_next_start")
    command = stages[experiment]["command"]
    assert command[command.index("--experiment") + 1] == experiment


@pytest.mark.parametrize("failure", [
    "down_route_mix_next_start_k16_unit_memcheck",
    "parity_down_route_mix_next_start_k16_b17",
    "down_route_mix_next_start_k16_synccheck",
])
def test_k16_runner_stops_before_timing_on_failed_gate(
        tmp_path, monkeypatch, failure):
    experiment = "down_route_mix_next_start_k16"
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment=experiment, fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed"
    assert result["stages"][-1]["name"] == failure
    assert not any(len(command) > 1 and Path(command[1]).name == "e2e57_packed.py"
                   for command in calls)


def test_fused_k16_256_runner_gates_both_geometries_and_threshold_sweep(
        tmp_path, monkeypatch):
    experiment = "down_fused_k16_256"
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment=experiment)
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == f"complete_native_full66_nonzero_{experiment}"
    stages = {stage["name"]: stage for stage in result["stages"]}
    names = list(stages)
    required = [
        "test_down_residual_next_norm_k16_sm75",
        "test_down_residual_route_mix_next_start_k16_sm75",
        "down_next_norm_k16_unit_memcheck",
        "down_next_norm_k16_unit_synccheck",
        "down_route_mix_next_start_k16_unit_memcheck",
        "down_route_mix_next_start_k16_unit_synccheck",
        "parity_down_fused_k16_256_b5",
        "parity_down_fused_k16_256_b17",
        "parity_down_fused_k16_256_b31",
        "down_fused_k16_256_memcheck",
        "down_fused_k16_256_synccheck",
        "down_next_norm_k16_benchmark",
        "down_route_mix_next_start_k16_benchmark",
    ]
    assert all(names.index(name) < names.index(experiment) for name in required)
    build = stages["build_test_down_residual_next_norm_k16_sm75"]["command"]
    assert "-DT4CHAIN_TEST_DOWN_NEXT_NORM_K16=1" in build
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[f"down_next_norm_k16_unit_{mode}"]["command"]
        assert "--down-fused-k16-256" in stages[
            f"down_fused_k16_256_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[f"parity_down_fused_k16_256_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_down_fused_k16_256" in command
        assert command[command.index("--compare-native-symbol") + 1] == (
            "t4chain_e2e57_launch_down_route_mix_next_start")
    measure = stages[experiment]["command"]
    assert measure[measure.index("--experiment") + 1] == experiment
    assert measure[measure.index("--batches") + 1] == "64,128,192,256"


@pytest.mark.parametrize("failure", [
    "down_next_norm_k16_unit_memcheck",
    "parity_down_fused_k16_256_b17",
    "down_fused_k16_256_synccheck",
])
def test_fused_k16_256_runner_stops_before_timing_on_failed_gate(
        tmp_path, monkeypatch, failure):
    experiment = "down_fused_k16_256"
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment=experiment, fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed"
    assert result["stages"][-1]["name"] == failure
    assert not any(len(command) > 1 and Path(command[1]).name == "e2e57_packed.py"
                   for command in calls)


def test_v24_profile_runner_gates_timeline_on_exact_parity_and_sanitizers(
        tmp_path, monkeypatch):
    experiment = "profile_v24"
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment=experiment)
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "complete_native_full66_nonzero_profile_v24"
    assert result["profile_v24_summary"]["status"] == "complete"
    stages = {stage["name"]: stage for stage in result["stages"]}
    names = list(stages)
    required = [
        "test_down_residual_next_norm_sm75",
        "test_down_residual_route_mix_sm75",
        "test_down_residual_route_mix_next_start_sm75",
        "down_route_mix_next_start_unit_memcheck",
        "down_route_mix_next_start_unit_synccheck",
        "parity_profile_v24_b5", "parity_profile_v24_b17",
        "parity_profile_v24_b31", "profile_v24_memcheck",
        "profile_v24_synccheck",
    ]
    assert all(names.index(name) < names.index("profile_v24") for name in required)
    for parents in (5, 17, 31):
        command = stages[f"parity_profile_v24_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_down_route_mix_next_start" in command
        assert command[command.index("--compare-native-symbol") + 1] == (
            "t4chain_e2e57_launch_down_route_mix")
    profile = stages["profile_v24"]["command"]
    assert Path(profile[1]).name == "e2e57_profile.py"
    assert profile[profile.index("--parents") + 1] == "64"
    assert Path(profile[profile.index("--binary") + 1]).name == "benchmark_e2e57"
    assert not any(len(command) > 1 and Path(command[1]).name == "e2e57_packed.py"
                   for command in calls)


@pytest.mark.parametrize("failure", [
    "parity_profile_v24_b17", "profile_v24_synccheck",
])
def test_v24_profile_never_starts_after_failed_correctness_gate(
        tmp_path, monkeypatch, failure):
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment="profile_v24", fail=failure)
    with pytest.raises(RuntimeError, match="Stage failed"):
        m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "failed"
    assert result["stages"][-1]["name"] == failure
    assert not any(len(command) > 1 and Path(command[1]).name == "e2e57_profile.py"
                   for command in calls)


def test_qkv_n128_runner_gates_fullgraph_on_unit_exact_parity_and_v24_control(
        tmp_path, monkeypatch):
    experiment = "qkv_n128"
    m, output, calls = runner_fixture(
        tmp_path, monkeypatch, experiment=experiment)
    m.main()
    result = json.loads((output / "e2e57.json").read_text())
    assert result["status"] == "complete_native_full66_nonzero_qkv_n128"
    stages = {stage["name"]: stage for stage in result["stages"]}
    names = list(stages)
    required = [
        "test_qkv_sm75", "qkv_unit_memcheck", "qkv_unit_synccheck",
        "parity_qkv_n128_b5", "parity_qkv_n128_b17",
        "parity_qkv_n128_b31", "qkv_n128_memcheck",
        "qkv_n128_synccheck", "qkv_n128_benchmark",
    ]
    assert all(names.index(name) < names.index(experiment) for name in required)
    assert stages["qkv_n128_benchmark"]["command"][-1] == "--benchmark"
    assert Path(stages["qkv_n128_benchmark"]["command"][0]).name == "test_qkv_sm75"
    for mode in ("memcheck", "synccheck"):
        assert "--quick" in stages[f"qkv_unit_{mode}"]["command"]
        assert "--qkv-n128" in stages[f"qkv_n128_{mode}"]["command"]
    for parents in (5, 17, 31):
        command = stages[f"parity_qkv_n128_b{parents}"]["command"]
        assert "t4chain_e2e57_launch_qkv_n128" in command
        assert command[command.index("--compare-native-symbol") + 1] == (
            "t4chain_e2e57_launch_down_route_mix_next_start")
    measure = stages[experiment]["command"]
    assert measure[measure.index("--experiment") + 1] == experiment
    assert measure[measure.index("--batches") + 1] == "64,128,192,256"

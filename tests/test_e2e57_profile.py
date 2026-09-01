"""CPU contracts for the bounded V24 Nsight Systems capture."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_native_benchmark_exposes_one_replay_cuda_profiler_range():
    source = (ROOT / "native/tests/benchmark_e2e57_sm75.cu").read_text(
        encoding="utf-8")
    assert "--profile-once" in source
    assert "cudaProfilerStart()" in source
    assert "cudaProfilerStop()" in source
    assert '"type":"profile_replay"' in source


def test_profile_driver_uses_cuda_profiler_range_and_never_changes_variant():
    source = (ROOT / "scripts/e2e57_profile.py").read_text(encoding="utf-8")
    assert "--capture-range=cudaProfilerApi" in source
    assert "--down-route-mix-next-start" in source
    assert "--profile-once" in source
    assert "--down-fused-k16-256" not in source

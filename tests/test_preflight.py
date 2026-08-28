import json
import os
import subprocess
import sys

from t4chain.config import T4Hardware
from t4chain.full_model import T4ModelConfig
from t4chain.preflight import build_preflight


def test_preflight_exposes_cache_roofline_and_unmeasured_gates() -> None:
    report = build_preflight(T4ModelConfig(), T4Hardware())
    assert report["cache"]["model_fits_l2"] is False
    assert report["cache"]["packed_core_fits_l2"] is True
    assert report["cache"]["tape_fits_constant_cache"] is True
    assert 10_000_000 <= report["cache"]["parameter_count"] <= 12_000_000
    assert report["cache"]["packed_core_bytes"] < 4 * 1024 * 1024
    assert report["cache"]["selected_core_cell_bytes"] < 640 * 1024
    assert report["cache"]["selected_core_cell_bytes"] * 3 < T4Hardware().l2_bytes
    assert 51.0 < report["roofline"]["t4_l2_balance_flops_per_byte"] < 52.0
    assert report["t4_optimizer"]["selected"]["token_rows_per_cta"] == 32
    assert report["t4_optimizer"]["selected"]["extra_route_cell_calls"] == 24
    assert report["throughput_gates_candidates_per_second_2xt4"]["measured_end_to_end_native"] is None


def test_preflight_module_prints_valid_json() -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    result = subprocess.run(
        [sys.executable, "-m", "t4chain.preflight"],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    payload = json.loads(result.stdout)
    assert payload["architecture"] == "t4-cacheloop-cube4-v1"

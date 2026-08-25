import json
import os
import subprocess
import sys

from t4chain.config import ChainConfig, T4Hardware
from t4chain.preflight import build_preflight


def test_preflight_exposes_cache_roofline_and_unmeasured_gates() -> None:
    report = build_preflight(ChainConfig(), T4Hardware())
    assert report["cache"]["model_fits_l2"] is True
    assert report["cache"]["tape_fits_constant_cache"] is True
    assert 65.0 < report["roofline"]["cta_flops_per_selected_weight_byte"] < 66.0
    assert 51.0 < report["roofline"]["t4_l2_balance_flops_per_byte"] < 52.0
    assert 28.9 < report["comparison"]["baseline_arithmetic_ratio"] < 29.0
    assert report["throughput_gates_candidates_per_second_2xt4"]["measured"] is None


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
    assert payload["architecture"] == "t4-chain-machine-v1"

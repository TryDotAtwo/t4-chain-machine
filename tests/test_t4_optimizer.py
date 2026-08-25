from t4chain.config import T4Hardware
from t4chain.full_model import T4ModelConfig
from t4chain.t4_optimizer import optimize_t4_inference


def test_optimizer_rejects_ctas_that_cannot_hold_state_and_hot_cell() -> None:
    result = optimize_t4_inference(T4ModelConfig(), T4Hardware())

    by_batch = {row["parents_per_cta"]: row for row in result["cta_sweep"]}
    assert by_batch[16]["shared_bytes"] == 60_992
    assert by_batch[16]["fits_shared"] is True
    assert by_batch[24]["shared_bytes"] == 73_280
    assert by_batch[24]["fits_shared"] is False
    assert result["selected"]["parents_per_cta"] == 16


def test_optimizer_accounts_for_the_full_cube4_model_and_24_children() -> None:
    result = optimize_t4_inference(T4ModelConfig(), T4Hardware())

    assert result["selected"]["base_core_cell_calls"] == 24
    assert result["selected"]["extra_route_cell_calls"] == 24
    assert result["selected"]["flops_per_parent"] == 20_455_936
    assert result["selected"]["child_candidates_per_parent"] == 24
    assert 0.19 < result["selected"]["required_peak_fraction_for_30m"] < 0.20
    assert result["selected"]["modeled_candidates_per_second_2xt4"] > 30_000_000


def test_optimizer_emits_a_persistent_sm75_launch_contract() -> None:
    result = optimize_t4_inference(T4ModelConfig(), T4Hardware())
    selected = result["selected"]

    assert selected["blocks_per_gpu"] == 40
    assert selected["parents_per_gpu_microtile"] == 640
    assert selected["threads_per_block"] == 512
    assert selected["active_warps_per_sm"] == 16
    assert selected["max_registers_per_thread"] == 128
    assert selected["dynamic_shared_opt_in_required"] is True
    assert result["multi_gpu"]["hot_path_collective"] == "none"

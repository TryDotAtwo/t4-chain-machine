from t4chain.config import T4Hardware
from t4chain.full_model import T4ModelConfig
from t4chain.t4_optimizer import (
    ComputeBoundSweep,
    enumerate_compute_bound_candidates,
    optimize_t4_inference,
)


def test_optimizer_tiles_token_rows_without_staging_a_whole_parent_or_cell() -> None:
    result = optimize_t4_inference(T4ModelConfig(), T4Hardware())

    by_rows = {row["token_rows_per_cta"]: row for row in result["cta_sweep"]}
    assert by_rows[32]["fits_shared"] is True
    assert by_rows[64]["fits_shared"] is False
    assert result["selected"]["token_rows_per_cta"] == 32
    assert result["selected"]["stages_full_cell_in_shared"] is False


def test_optimizer_accounts_for_the_full_cube4_model_and_24_children() -> None:
    result = optimize_t4_inference(T4ModelConfig(), T4Hardware())

    assert result["selected"]["base_core_cell_calls"] == 24
    assert result["selected"]["extra_route_cell_calls"] == 24
    assert result["selected"]["flops_per_parent"] > 0
    assert result["selected"]["child_candidates_per_parent"] == 24
    assert result["selected"]["sequence_tokens"] == 57


def test_optimizer_emits_a_persistent_sm75_launch_contract() -> None:
    result = optimize_t4_inference(T4ModelConfig(), T4Hardware())
    selected = result["selected"]

    assert selected["blocks_per_gpu"] == 80
    assert selected["token_rows_per_gpu_wave"] == 2560
    assert selected["threads_per_block"] == 256
    assert selected["active_warps_per_sm"] == 8
    assert selected["max_registers_per_thread"] == 256
    assert selected["dynamic_shared_opt_in_required"] is True
    assert result["multi_gpu"]["hot_path_collective"] == "none"


def test_compute_bound_sweep_reports_each_memory_roofline_separately() -> None:
    rows = enumerate_compute_bound_candidates(
        T4Hardware(),
        ComputeBoundSweep(
            widths=(64,),
            ffn_widths=(128,),
            physical_cells=(4,),
            states_per_cta=(16,),
            segment_calls=(1, 8),
        ),
    )

    by_calls = {row["segment_calls"]: row for row in rows}
    assert set(by_calls[1]["intensity_flops_per_byte"]) == {"hbm", "l2", "l1", "shared"}
    assert set(by_calls[1]["compute_bound_at"]) == {"hbm", "l2", "l1", "shared"}
    assert by_calls[8]["intensity_flops_per_byte"]["hbm"] > by_calls[1]["intensity_flops_per_byte"]["hbm"]
    assert by_calls[8]["intensity_flops_per_byte"]["l2"] > by_calls[1]["intensity_flops_per_byte"]["l2"]


def test_compute_bound_sweep_rejects_invalid_tensor_core_and_shared_shapes() -> None:
    rows = enumerate_compute_bound_candidates(
        T4Hardware(),
        ComputeBoundSweep(
            widths=(60, 64),
            ffn_widths=(96,),
            physical_cells=(2,),
            states_per_cta=(16, 512),
            segment_calls=(8,),
        ),
    )

    assert len(rows) == 4
    invalid_width = next(row for row in rows if row["width"] == 60 and row["states_per_cta"] == 16)
    excessive_tile = next(row for row in rows if row["width"] == 64 and row["states_per_cta"] == 512)
    assert "tensor_core_shape" in invalid_width["rejection_reasons"]
    assert "shared_capacity" in excessive_tile["rejection_reasons"]


def test_compute_bound_candidates_require_headroom_at_all_memory_levels() -> None:
    rows = enumerate_compute_bound_candidates(
        T4Hardware(),
        ComputeBoundSweep(
            widths=(128, 160, 192),
            ffn_widths=(384, 512, 768),
            physical_cells=(2, 4, 6),
            states_per_cta=(8, 16, 32),
            segment_calls=(4, 8, 16, 32),
        ),
    )
    accepted = [row for row in rows if row["accepted_analytically"]]

    assert accepted
    for row in accepted:
        assert all(row["compute_bound_at"].values())
        assert row["model_bytes"] <= T4Hardware().l2_bytes
        assert row["shared_bytes"] <= T4Hardware().preferred_shared_bytes
        assert row["tensor_core_compatible"] is True

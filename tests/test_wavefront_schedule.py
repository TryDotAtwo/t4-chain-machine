import pytest

from t4chain.wavefront import compile_cell_major_schedule


def test_compiler_preserves_exact_call_order_and_coalesces_runs() -> None:
    schedule = compile_cell_major_schedule((2, 2, 2, 0, 0, 3, 3, 3, 3), minimum_reuse=2)

    assert [(segment.cell_id, segment.start, segment.calls) for segment in schedule.segments] == [
        (2, 0, 3),
        (0, 3, 2),
        (3, 5, 4),
    ]
    assert schedule.expanded_cell_ids() == (2, 2, 2, 0, 0, 3, 3, 3, 3)
    assert schedule.cell_switches == 2


def test_compiler_rejects_schedules_that_cannot_amortize_l2_weight_loads() -> None:
    with pytest.raises(ValueError, match="reuse contract"):
        compile_cell_major_schedule((0, 1, 0, 1), minimum_reuse=2)


def test_compiler_rejects_invalid_cell_identifiers_and_empty_schedules() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compile_cell_major_schedule((), minimum_reuse=1)
    with pytest.raises(ValueError, match="cell identifiers"):
        compile_cell_major_schedule((0, -1), minimum_reuse=1)
    with pytest.raises(ValueError, match="minimum reuse"):
        compile_cell_major_schedule((0,), minimum_reuse=0)

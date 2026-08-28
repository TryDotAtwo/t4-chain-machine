from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CellSegment:
    cell_id: int
    start: int
    calls: int


@dataclass(frozen=True, slots=True)
class CellMajorSchedule:
    segments: tuple[CellSegment, ...]
    step_count: int

    @property
    def cell_switches(self) -> int:
        return len(self.segments) - 1

    def expanded_cell_ids(self) -> tuple[int, ...]:
        return tuple(
            segment.cell_id
            for segment in self.segments
            for _ in range(segment.calls)
        )


def compile_cell_major_schedule(
    cell_ids: tuple[int, ...] | list[int], *, minimum_reuse: int
) -> CellMajorSchedule:
    """Compile exact consecutive cell runs; never reorder nonlinear calls."""
    ids = tuple(cell_ids)
    if not ids:
        raise ValueError("cell-major schedule must be non-empty")
    if minimum_reuse <= 0:
        raise ValueError("minimum reuse must be positive")
    if any(not isinstance(cell_id, int) or cell_id < 0 for cell_id in ids):
        raise ValueError("cell identifiers must be non-negative integers")

    segments: list[CellSegment] = []
    start = 0
    for index in range(1, len(ids) + 1):
        if index == len(ids) or ids[index] != ids[start]:
            calls = index - start
            if calls < minimum_reuse:
                raise ValueError(
                    f"cell {ids[start]} at step {start} violates the reuse contract: "
                    f"{calls} < {minimum_reuse}"
                )
            segments.append(CellSegment(ids[start], start, calls))
            start = index
    return CellMajorSchedule(tuple(segments), len(ids))

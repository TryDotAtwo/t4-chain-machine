from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from .routes import PairRoute


@dataclass(frozen=True, slots=True)
class RouteMeasurement:
    route_id: int
    quality_drop: float
    latency_us: float
    activity: float


@dataclass(frozen=True, slots=True)
class PruningResult:
    schedule: tuple[int, ...]
    removed: tuple[int, ...]
    cell_calls: int
    estimated_latency_us: float
    accumulated_quality_drop: float


def prune_static_schedule(
    catalog: tuple[PairRoute, ...],
    measurements: list[RouteMeasurement],
    *,
    initial_schedule: tuple[int, ...],
    max_cell_calls: int,
    max_quality_drop: float,
    minimum_routes: int,
    prune_pair_segments: bool = False,
) -> PruningResult:
    by_id = {measurement.route_id: measurement for measurement in measurements}
    active = set(initial_schedule)
    if active - by_id.keys():
        raise ValueError("every active route requires a measurement")
    if minimum_routes <= 0 or minimum_routes > len(active):
        raise ValueError("invalid minimum route gate")

    if prune_pair_segments:
        ordered = sorted(active, key=lambda route_id: (catalog[route_id].pair, route_id))
        groups = [tuple(group) for _, group in groupby(ordered, key=lambda route_id: catalog[route_id].pair)]
    else:
        groups = [(route_id,) for route_id in active]

    def group_priority(group: tuple[int, ...]) -> float:
        quality = sum(max(0.0, by_id[index].quality_drop) for index in group)
        saved = sum(max(1e-9, by_id[index].latency_us) for index in group)
        activity = sum(by_id[index].activity for index in group) / len(group)
        return quality * (0.25 + max(0.0, activity)) / saved

    removed: list[int] = []
    quality_drop = 0.0
    for group in sorted(groups, key=group_priority):
        group = tuple(index for index in group if index in active)
        group_quality = sum(max(0.0, by_id[index].quality_drop) for index in group)
        if len(active) - len(group) < minimum_routes:
            continue
        if quality_drop + group_quality > max_quality_drop:
            continue
        for index in group:
            active.remove(index)
            removed.append(index)
        quality_drop += group_quality
        calls = sum(len(catalog[index].cells) for index in active)
        if calls <= max_cell_calls and not prune_pair_segments:
            break

    cell_calls = sum(len(catalog[index].cells) for index in active)
    if cell_calls > max_cell_calls:
        raise RuntimeError("no schedule satisfies latency and quality gates")
    return PruningResult(
        schedule=tuple(sorted(active)),
        removed=tuple(sorted(removed)),
        cell_calls=cell_calls,
        estimated_latency_us=sum(by_id[index].latency_us for index in active),
        accumulated_quality_drop=quality_drop,
    )

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product


@dataclass(frozen=True, slots=True)
class PairRoute:
    route_id: int
    pair: tuple[int, int]
    cells: tuple[int, ...]


def cache_aware_pair_order(cell_count: int = 6) -> list[tuple[int, int]]:
    if cell_count < 2:
        raise ValueError("at least two physical cells are required")
    remaining = set(combinations(range(cell_count), 2))
    order = [min(remaining)]
    remaining.remove(order[0])
    while remaining:
        previous = set(order[-1])
        sharing = [pair for pair in remaining if previous.intersection(pair)]
        candidates = sharing or list(remaining)
        # Preserve future connectivity so the rare non-sharing transition is late.
        chosen = max(
            candidates,
            key=lambda pair: (
                sum(bool(set(pair).intersection(other)) for other in remaining if other != pair),
                tuple(-value for value in pair),
            ),
        )
        order.append(chosen)
        remaining.remove(chosen)
    return order


def build_pair_route_catalog(cell_count: int = 6) -> tuple[PairRoute, ...]:
    routes: list[PairRoute] = []
    for pair in cache_aware_pair_order(cell_count):
        for length in (2, 3, 4):
            for cells in product(pair, repeat=length):
                if len(set(cells)) == 2:
                    routes.append(PairRoute(len(routes), pair, cells))
    return tuple(routes)

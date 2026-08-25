from collections import Counter

from t4chain.routes import build_pair_route_catalog, cache_aware_pair_order


def test_catalog_contains_all_330_pair_chains_exactly_once() -> None:
    routes = build_pair_route_catalog(6)
    assert len(routes) == 330
    assert len({route.cells for route in routes}) == 330
    lengths = Counter(len(route.cells) for route in routes)
    assert lengths == {2: 30, 3: 90, 4: 210}
    for route in routes:
        assert len(set(route.cells)) == 2


def test_each_unordered_pair_has_22_routes_and_78_cell_calls() -> None:
    routes = build_pair_route_catalog(6)
    grouped = Counter(route.pair for route in routes)
    calls = Counter()
    for route in routes:
        calls[route.pair] += len(route.cells)
    assert set(grouped.values()) == {22}
    assert set(calls.values()) == {78}
    assert sum(calls.values()) == 1170


def test_cache_aware_pair_order_covers_all_pairs_and_reuses_when_possible() -> None:
    order = cache_aware_pair_order(6)
    assert len(order) == 15
    assert len(set(order)) == 15
    assert set(order) == {(left, right) for left in range(6) for right in range(left + 1, 6)}
    shared_transitions = sum(bool(set(a) & set(b)) for a, b in zip(order, order[1:]))
    assert shared_transitions >= 13

from t4chain.pruning import RouteMeasurement, prune_static_schedule
from t4chain.routes import build_pair_route_catalog


def test_pruning_respects_quality_latency_and_minimum_route_gates() -> None:
    catalog = build_pair_route_catalog()
    measurements = [
        RouteMeasurement(route_id=i, quality_drop=0.01 * (i + 1), latency_us=2.0, activity=1.0)
        for i in range(8)
    ]
    result = prune_static_schedule(
        catalog,
        measurements,
        initial_schedule=tuple(range(8)),
        max_cell_calls=9,
        max_quality_drop=0.30,
        minimum_routes=2,
    )
    assert len(result.schedule) >= 2
    assert result.cell_calls <= 9
    assert result.accumulated_quality_drop <= 0.30
    assert tuple(sorted(result.schedule)) == result.schedule
    assert set(result.removed).isdisjoint(result.schedule)


def test_cache_segment_pruning_can_remove_whole_pair() -> None:
    catalog = build_pair_route_catalog()
    first_pair = catalog[0].pair
    initial = tuple(route.route_id for route in catalog if route.pair in (first_pair, catalog[22].pair))
    measurements = [
        RouteMeasurement(
            route_id=route_id,
            quality_drop=0.0001 if catalog[route_id].pair == first_pair else 1.0,
            latency_us=1.0,
            activity=0.01 if catalog[route_id].pair == first_pair else 1.0,
        )
        for route_id in initial
    ]
    result = prune_static_schedule(
        catalog,
        measurements,
        initial_schedule=initial,
        max_cell_calls=sum(len(catalog[i].cells) for i in initial),
        max_quality_drop=0.01,
        minimum_routes=1,
        prune_pair_segments=True,
    )
    assert all(catalog[route_id].pair != first_pair for route_id in result.schedule)

import importlib.util
from pathlib import Path

from t4chain.routes import build_pair_route_catalog


def _module():
    path = Path(__file__).parents[1] / "scripts" / "benchmark_2xt4.py"
    spec = importlib.util.spec_from_file_location("benchmark_2xt4", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_schedule_uses_the_exact_requested_cell_call_budget() -> None:
    module = _module()
    schedule = module.select_route_schedule(24)
    catalog = build_pair_route_catalog(3)

    assert sum(len(catalog[route_id].cells) for route_id in schedule) == 24
    assert len(schedule) >= 6


def test_schedule_rejects_unrepresentable_budget() -> None:
    module = _module()

    try:
        module.select_route_schedule(1)
    except ValueError as error:
        assert "cannot exactly represent" in str(error)
    else:
        raise AssertionError("a one-cell route budget must be rejected")

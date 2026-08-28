from scripts.benchmark_architecture_t4 import DistinctCellCore, candidate_configs
from t4chain.supernet import RecurrentChainSupernet, SupernetConfig


def test_architecture_sweep_only_varies_hardware_degrees_of_freedom() -> None:
    candidates = candidate_configs()
    assert candidates
    for name, config in candidates.items():
        assert config.sequence_tokens == 57
        assert (config.outer_width, config.middle_width, config.core_width) == (256, 192, 128)
        assert config.outer_blocks_per_side == config.middle_blocks_per_side == 1
        assert config.physical_cells >= 2
        assert config.base_steps >= 1
        assert name.startswith("p256_192_128_")


def test_matched_shared_and_distinct_cores_have_24_identical_shape_calls() -> None:
    config = SupernetConfig(width=128, sequence_tokens=57, q_heads=4, kv_heads=1,
                            head_dim=32, ffn_width=512, physical_cells=6, base_steps=4)
    shared = RecurrentChainSupernet(config)
    distinct = DistinctCellCore(config)
    assert len(shared.cells) == 6
    assert len(distinct.cells) == 24
    assert shared.config.physical_cells * shared.config.base_steps == distinct.logical_calls == 24

import json
import torch

from scripts.train_2xt4 import _legal_scramble_batch, build_parser, run
from t4chain.cube4_moves import Cube4Moves


def test_cpu_smoke_train_exports_metrics_and_model(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--device",
            "cpu",
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--route-count",
            "1",
            "--prune-stages",
            "2",
            "--recovery-steps",
            "1",
            "--output",
            str(tmp_path),
            "--synthetic",
        ]
    )
    metrics = run(args)
    assert metrics["steps"] == 1
    assert metrics["base_only_steps"] == 0
    assert metrics["chain_training_steps"] == 1
    assert metrics["measured"] is True
    assert metrics["candidates_per_second"] > 0
    assert metrics["prune_recovery"][0]["actual_cell_calls"] == 2
    assert metrics["prune_recovery"][0]["recovery_steps"] == 1
    assert metrics["prune_recovery"][0]["nested_from_previous_stage"] is True
    assert (tmp_path / "manifest.json").exists()
    persisted = json.loads((tmp_path / "training_metrics.json").read_text(encoding="utf-8"))
    assert persisted["world_size"] == 1


def test_online_scrambles_are_reachable_colour_preserving_states() -> None:
    moves = Cube4Moves.from_json("_teacher_dataset/generators/p002.json")
    torch.manual_seed(3)
    states, targets = _legal_scramble_batch(32, torch.device("cpu"), moves, 12)
    assert states.shape == (32, 96)
    assert targets.shape == (32, 24)
    counts = torch.stack([(states == colour).sum(1) for colour in range(6)], dim=1)
    assert torch.equal(counts, torch.full_like(counts, 16))
    solved = (torch.arange(96) // 16).expand_as(states)
    assert torch.all(torch.any(states != solved, dim=1))


def test_production_parser_accepts_cosine_schedule_and_progress_interval() -> None:
    args = build_parser().parse_args(
        ["--synthetic", "--lr-schedule", "cosine", "--warmup-steps", "100", "--progress-every", "250"]
    )

    assert args.lr_schedule == "cosine"
    assert args.warmup_steps == 100
    assert args.progress_every == 250

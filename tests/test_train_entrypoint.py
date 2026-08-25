import json

from scripts.train_2xt4 import build_parser, run


def test_cpu_smoke_train_exports_metrics_and_model(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--device",
            "cpu",
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--program-length",
            "1",
            "--output",
            str(tmp_path),
            "--synthetic",
        ]
    )
    metrics = run(args)
    assert metrics["steps"] == 1
    assert metrics["measured"] is True
    assert metrics["candidates_per_second"] > 0
    assert (tmp_path / "manifest.json").exists()
    persisted = json.loads((tmp_path / "training_metrics.json").read_text(encoding="utf-8"))
    assert persisted["world_size"] == 1

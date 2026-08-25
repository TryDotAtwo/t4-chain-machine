import torch

from t4chain.diagnostics import representation_diagnostics


def test_representation_diagnostics_reports_norm_collapse_and_effective_rank() -> None:
    anchors = {
        "healthy": torch.eye(4).unsqueeze(0),
        "collapsed": torch.ones(2, 4, 8),
    }
    report = representation_diagnostics(anchors)
    assert set(report["healthy"]) == {"rms", "mean_pair_cosine", "effective_rank"}
    assert report["healthy"]["effective_rank"] > 2.9
    assert report["collapsed"]["mean_pair_cosine"] > 0.99
    assert report["collapsed"]["effective_rank"] < 1.01

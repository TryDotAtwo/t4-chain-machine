from __future__ import annotations

import torch
from torch.nn import functional as F


def representation_diagnostics(anchors: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    for name, value in anchors.items():
        flat = value.detach().float().reshape(-1, value.shape[-1])
        normalized = F.normalize(flat, dim=-1)
        cosine = normalized @ normalized.T
        off_diagonal = ~torch.eye(cosine.shape[0], dtype=torch.bool, device=cosine.device)
        mean_cosine = cosine[off_diagonal].mean() if off_diagonal.any() else cosine.new_zeros(())
        singular = torch.linalg.svdvals(flat - flat.mean(dim=0, keepdim=True))
        probabilities = singular.square() / singular.square().sum().clamp_min(1e-12)
        effective_rank = torch.exp(-(probabilities * probabilities.clamp_min(1e-12).log()).sum())
        report[name] = {
            "rms": float(value.detach().float().square().mean().sqrt()),
            "mean_pair_cosine": float(mean_cosine),
            "effective_rank": float(effective_rank),
        }
    return report

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class TeacherArtifact:
    checkpoint: Path
    tokenizer: Path
    checkpoint_sha256: str
    tokenizer_sha256: str

    @classmethod
    def from_files(cls, checkpoint: str | Path, tokenizer: str | Path) -> "TeacherArtifact":
        checkpoint_path, tokenizer_path = Path(checkpoint), Path(tokenizer)
        return cls(
            checkpoint_path,
            tokenizer_path,
            _file_hash(checkpoint_path),
            _file_hash(tokenizer_path),
        )

    def verify(self) -> bool:
        return (
            self.checkpoint.exists()
            and self.tokenizer.exists()
            and _file_hash(self.checkpoint) == self.checkpoint_sha256
            and _file_hash(self.tokenizer) == self.tokenizer_sha256
        )


class DistillationObjective(nn.Module):
    """Training-only projectors and score/listwise/anchor objectives."""

    def __init__(
        self,
        *,
        teacher_widths: dict[str, int],
        student_widths: dict[str, int],
        score_weight: float = 1.0,
        listwise_weight: float = 0.25,
        anchor_weight: float = 0.25,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if teacher_widths.keys() != student_widths.keys():
            raise ValueError("teacher and student anchor zones must match")
        self.projectors = nn.ModuleDict(
            {
                zone: nn.Linear(teacher_widths[zone], student_widths[zone], bias=False)
                for zone in teacher_widths
            }
        )
        self.score_weight = score_weight
        self.listwise_weight = listwise_weight
        self.anchor_weight = anchor_weight
        self.temperature = temperature

    def forward(
        self,
        student_costs: torch.Tensor,
        teacher_costs: torch.Tensor,
        student_anchors: dict[str, torch.Tensor],
        teacher_anchors: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        score = F.mse_loss(student_costs, teacher_costs)
        teacher_distribution = F.softmax(-teacher_costs / self.temperature, dim=-1)
        student_log_distribution = F.log_softmax(-student_costs / self.temperature, dim=-1)
        listwise = F.kl_div(student_log_distribution, teacher_distribution, reduction="batchmean")
        anchor_losses = [
            F.mse_loss(student_anchors[zone], projector(teacher_anchors[zone]))
            for zone, projector in self.projectors.items()
        ]
        anchors = torch.stack(anchor_losses).mean() if anchor_losses else score.new_zeros(())
        total = self.score_weight * score + self.listwise_weight * listwise + self.anchor_weight * anchors
        return total, {
            "score": float(score.detach()),
            "listwise": float(listwise.detach()),
            "anchors": float(anchors.detach()),
            "total": float(total.detach()),
        }


class CurriculumPhase(Enum):
    BASE = auto()
    ROUTES_L2 = auto()
    ROUTES_L3 = auto()
    ROUTES_L4 = auto()
    STABILIZE = auto()
    PRUNE = auto()
    RECOVERY = auto()
    MXFP4_QAT = auto()


@dataclass(frozen=True, slots=True)
class ChainCurriculum:
    phase_epochs: tuple[int, int, int, int, int, int, int, int]

    def phase_for_epoch(self, epoch: int) -> CurriculumPhase:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        phases = tuple(CurriculumPhase)
        boundary = 0
        for phase, duration in zip(phases, self.phase_epochs):
            boundary += duration
            if epoch < boundary:
                return phase
        return CurriculumPhase.MXFP4_QAT

    def allowed_route_lengths(self, epoch: int) -> tuple[int, ...]:
        phase = self.phase_for_epoch(epoch)
        if phase is CurriculumPhase.BASE:
            return ()
        if phase is CurriculumPhase.ROUTES_L2:
            return (2,)
        if phase is CurriculumPhase.ROUTES_L3:
            return (2, 3)
        return (2, 3, 4)


def mine_hard_states(
    states: torch.Tensor,
    student_costs: torch.Tensor,
    teacher_costs: torch.Tensor,
    *,
    count: int,
) -> torch.Tensor:
    if student_costs.shape != teacher_costs.shape or states.shape[0] != student_costs.shape[0]:
        raise ValueError("states and cost batches must align")
    disagreement = (student_costs - teacher_costs).square().mean(dim=1)
    indices = disagreement.topk(min(count, states.shape[0]), largest=True, sorted=True).indices
    return states.index_select(0, indices)

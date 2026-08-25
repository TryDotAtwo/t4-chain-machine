from __future__ import annotations

import random
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from .program import ProgramBank, decode_opcode, encode_opcode

if TYPE_CHECKING:
    from .model import T4ChainModel


def chain_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    ranking_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    if predicted.shape != target.shape:
        raise ValueError("predicted and target cost tensors must have equal shape")
    regression = F.mse_loss(predicted, target)
    target_delta = target.unsqueeze(2) - target.unsqueeze(1)
    predicted_delta = predicted.unsqueeze(2) - predicted.unsqueeze(1)
    direction = target_delta.sign()
    mask = direction != 0
    if mask.any():
        ranking = F.relu(-direction[mask] * predicted_delta[mask]).mean()
    else:
        ranking = regression.new_zeros(())
    total = regression + ranking_weight * ranking
    return total, {
        "regression": float(regression.detach()),
        "ranking": float(ranking.detach()),
    }


def depth_bucket_for_step(step: int, buckets: int, *, seed: int = 0) -> int:
    if step < 0 or buckets <= 0:
        raise ValueError("step must be non-negative and buckets positive")
    order = list(range(buckets))
    random.Random(seed).shuffle(order)
    return order[step % buckets]


def _clone(bank: ProgramBank, payload: bytearray | bytes) -> ProgramBank:
    return ProgramBank.from_bytes(bytes(payload), bank.config)


def ablate_program(bank: ProgramBank, mode: str, *, seed: int = 0) -> ProgramBank:
    rng = random.Random(seed)
    rows = [list(row) for row in bank.tapes.tolist()]
    if mode == "shuffled":
        for row in rows:
            rng.shuffle(row)
    elif mode == "reversed":
        rows = [list(reversed(row)) for row in rows]
    elif mode == "cyclic":
        shift = 1 + seed % (bank.config.program_length - 1)
        rows = [row[shift:] + row[:shift] for row in rows]
    elif mode in ("random_attention", "random_ffn"):
        for row_id, row in enumerate(rows):
            for step, opcode in enumerate(row):
                attention, ffn, scale = decode_opcode(opcode)
                if mode == "random_attention":
                    attention = rng.randrange(bank.config.attention_primitives)
                else:
                    ffn = rng.randrange(bank.config.ffn_primitives)
                rows[row_id][step] = encode_opcode(attention, ffn, scale)
    else:
        raise ValueError(f"unknown ablation mode: {mode}")
    flat = bytearray(value for row in rows for value in row)
    result = _clone(bank, flat)
    if result.to_bytes() == bank.to_bytes():
        return mutate_program(bank, mutations=1, seed=seed)
    return result


def mutate_program(bank: ProgramBank, *, mutations: int, seed: int = 0) -> ProgramBank:
    if not 1 <= mutations <= bank.config.program_bytes:
        raise ValueError("mutations must be within the tape payload")
    rng = random.Random(seed)
    payload = bytearray(bank.to_bytes())
    for offset in rng.sample(range(len(payload)), mutations):
        attention, ffn, scale = decode_opcode(payload[offset])
        choices = []
        if bank.config.attention_primitives > 1:
            choices.append("attention")
        if bank.config.ffn_primitives > 1:
            choices.append("ffn")
        choices.append("scale")
        field = rng.choice(choices)
        if field == "attention":
            attention = (attention + 1 + rng.randrange(bank.config.attention_primitives - 1)) % bank.config.attention_primitives
        elif field == "ffn":
            ffn = (ffn + 1 + rng.randrange(bank.config.ffn_primitives - 1)) % bank.config.ffn_primitives
        else:
            scale = 1.0 if scale == 0.5 else 0.5
        payload[offset] = encode_opcode(attention, ffn, scale)
    return _clone(bank, payload)


def select_best_program(
    current: ProgramBank,
    candidates: Iterable[ProgramBank],
    score: Callable[[ProgramBank], float],
) -> tuple[ProgramBank, list[float]]:
    all_candidates = list(candidates)
    if not all_candidates:
        raise ValueError("at least one candidate program is required")
    for candidate in all_candidates:
        if candidate.config != current.config:
            raise ValueError("candidate configuration differs from current program")
    scores = [float(score(candidate)) for candidate in all_candidates]
    best = min(range(len(scores)), key=scores.__getitem__)
    return ProgramBank.from_bytes(all_candidates[best].to_bytes(), current.config), scores


def score_program(
    model: "T4ChainModel",
    program: ProgramBank,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor, int]],
    *,
    ranking_weight: float = 0.1,
) -> float:
    if program.config != model.config:
        raise ValueError("program configuration differs from model")
    original = model.programs
    was_training = model.training
    total = 0.0
    count = 0
    try:
        model.programs = program
        model.eval()
        with torch.no_grad():
            for state, target, depth_bucket in batches:
                loss, _ = chain_loss(
                    model(state, depth_bucket), target, ranking_weight=ranking_weight
                )
                total += float(loss)
                count += 1
    finally:
        model.programs = original
        model.train(was_training)
    if count == 0:
        raise ValueError("at least one validation batch is required")
    return total / count

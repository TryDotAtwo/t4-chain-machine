from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .mxfp4 import fake_quantize_mxfp4
from .routes import PairRoute, build_pair_route_catalog


@dataclass(frozen=True, slots=True)
class SupernetConfig:
    width: int = 128
    sequence_tokens: int = 57
    q_heads: int = 4
    kv_heads: int = 1
    head_dim: int = 32
    ffn_width: int = 512
    physical_cells: int = 6
    base_steps: int = 4
    route_gate_init: float = -3.0
    mxfp4_qat: bool = False

    def __post_init__(self) -> None:
        if self.width != self.q_heads * self.head_dim:
            raise ValueError("width must equal q_heads * head_dim")
        if self.q_heads % self.kv_heads:
            raise ValueError("q_heads must be divisible by kv_heads")
        if self.physical_cells < 2 or self.base_steps < 1:
            raise ValueError("chain core requires at least two cells and one base step")


class PhysicalCell(nn.Module):
    """Shared GQA + SwiGLU weights; norms and gates belong to call sites."""

    def __init__(self, config: SupernetConfig) -> None:
        super().__init__()
        kv_width = config.kv_heads * config.head_dim
        self.config = config
        self.q = nn.Linear(config.width, config.width, bias=False)
        self.k = nn.Linear(config.width, kv_width, bias=False)
        self.v = nn.Linear(config.width, kv_width, bias=False)
        self.o = nn.Linear(config.width, config.width, bias=False)
        self.gate = nn.Linear(config.width, config.ffn_width, bias=False)
        self.up = nn.Linear(config.width, config.ffn_width, bias=False)
        self.down = nn.Linear(config.ffn_width, config.width, bias=False)

    def attention(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = hidden.shape
        q = self.q(hidden).view(batch, tokens, self.config.q_heads, self.config.head_dim).transpose(1, 2)
        k = self.k(hidden).view(batch, tokens, self.config.kv_heads, self.config.head_dim).transpose(1, 2)
        v = self.v(hidden).view(batch, tokens, self.config.kv_heads, self.config.head_dim).transpose(1, 2)
        repeats = self.config.q_heads // self.config.kv_heads
        if repeats != 1:
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.config.head_dim)
        causal = torch.ones(tokens, tokens, dtype=torch.bool, device=hidden.device).triu(1)
        scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
        attended = torch.matmul(scores.softmax(dim=-1), v)
        return self.o(attended.transpose(1, 2).reshape(batch, tokens, self.config.width))

    def mlp(self, hidden: torch.Tensor) -> torch.Tensor:
        if not self.config.mxfp4_qat:
            return self.down(F.silu(self.gate(hidden)) * self.up(hidden))
        gate = F.linear(hidden, fake_quantize_mxfp4(self.gate.weight))
        up = F.linear(hidden, fake_quantize_mxfp4(self.up.weight))
        return F.linear(F.silu(gate) * up, fake_quantize_mxfp4(self.down.weight))


class RouteParameters(nn.Module):
    def __init__(self, spec: PairRoute, config: SupernetConfig) -> None:
        super().__init__()
        self.spec = spec
        self.norm = nn.RMSNorm(config.width)
        self.route_embedding = nn.Parameter(torch.zeros(config.width))
        self.position_embeddings = nn.Parameter(torch.zeros(4, config.width))
        self.route_gate_logit = nn.Parameter(torch.tensor(config.route_gate_init))
        self.local_transition_gates = nn.Parameter(torch.full((4,), 0.5))
        self.activity_logit = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.route_embedding, std=0.02)
        nn.init.normal_(self.position_embeddings, std=0.02)


class RecurrentChainSupernet(nn.Module):
    def __init__(self, config: SupernetConfig) -> None:
        super().__init__()
        self.config = config
        self.cells = nn.ModuleList(PhysicalCell(config) for _ in range(config.physical_cells))
        self.step_embeddings = nn.Parameter(torch.zeros(config.base_steps, config.width))
        nn.init.normal_(self.step_embeddings, std=0.02)
        calls = config.physical_cells * config.base_steps
        self.base_attention_norms = nn.ModuleList(nn.RMSNorm(config.width) for _ in range(calls))
        self.base_mlp_norms = nn.ModuleList(nn.RMSNorm(config.width) for _ in range(calls))
        self.base_attention_gates = nn.Parameter(torch.full((config.physical_cells, config.base_steps), 0.5))
        self.base_mlp_gates = nn.Parameter(torch.full((config.physical_cells, config.base_steps), 0.5))
        self.routes = nn.ModuleList(
            RouteParameters(spec, config) for spec in build_pair_route_catalog(config.physical_cells)
        )

    def packed_weight_bytes(self) -> int:
        """Runtime bytes: FP16 attention/metadata and MXFP4 FFN with E8M0 block scales."""
        total = 0
        for cell in self.cells:
            attention_elements = sum(
                layer.weight.numel() for layer in (cell.q, cell.k, cell.v, cell.o)
            )
            total += attention_elements * 2
            for layer in (cell.gate, cell.up, cell.down):
                elements = layer.weight.numel()
                total += (elements + 1) // 2
                total += (elements + 31) // 32
        cell_parameter_ids = {
            id(parameter) for cell in self.cells for parameter in cell.parameters()
        }
        metadata_elements = sum(
            parameter.numel()
            for parameter in self.parameters()
            if id(parameter) not in cell_parameter_ids
        )
        return total + metadata_elements * 2

    def forward_base(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or tuple(hidden.shape[1:]) != (self.config.sequence_tokens, self.config.width):
            raise ValueError("hidden must have shape [batch, sequence_tokens, width]")
        for cell_id, cell in enumerate(self.cells):
            for step in range(self.config.base_steps):
                call = cell_id * self.config.base_steps + step
                attended = cell.attention(self.base_attention_norms[call](hidden + self.step_embeddings[step]))
                hidden = hidden + self.base_attention_gates[cell_id, step] * attended
                mlp = cell.mlp(self.base_mlp_norms[call](hidden))
                hidden = hidden + self.base_mlp_gates[cell_id, step] * mlp
        return hidden

    @staticmethod
    def _rms_rescale(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        target = reference.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        current = value.square().mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return value * (target / current).to(value.dtype)

    def _apply_route(self, hidden: torch.Tensor, route: RouteParameters) -> torch.Tensor:
        candidate = route.norm(hidden + route.route_embedding)
        for position, cell_id in enumerate(route.spec.cells):
            cell = self.cells[cell_id]
            local = route.norm(candidate + route.position_embeddings[position])
            gate = route.local_transition_gates[position]
            candidate = candidate + gate * cell.attention(local)
            candidate = candidate + gate * cell.mlp(route.norm(candidate))
        effective_gate = torch.sigmoid(route.route_gate_logit + route.activity_logit)
        mixed = hidden + effective_gate * (candidate - hidden)
        return self._rms_rescale(mixed, hidden)

    def forward_routes(self, hidden: torch.Tensor, route_ids: tuple[int, ...] | list[int]) -> torch.Tensor:
        for route_id in route_ids:
            hidden = self._apply_route(hidden, self.routes[route_id])
        return hidden

    def forward(self, hidden: torch.Tensor, route_ids: tuple[int, ...] | list[int]) -> torch.Tensor:
        return self.forward_routes(self.forward_base(hidden), route_ids)

    def compile_schedule(
        self,
        *,
        max_cell_calls: int,
        minimum_routes: int = 1,
        candidate_route_ids: tuple[int, ...] | None = None,
    ) -> tuple[int, ...]:
        if max_cell_calls <= 0 or minimum_routes <= 0:
            raise ValueError("schedule budgets must be positive")
        candidates = range(len(self.routes)) if candidate_route_ids is None else candidate_route_ids
        if any(not 0 <= index < len(self.routes) for index in candidates):
            raise ValueError("candidate route id is out of range")
        ranked = sorted(
            candidates,
            key=lambda index: float(
                (
                    torch.sigmoid(self.routes[index].route_gate_logit)
                    * torch.sigmoid(self.routes[index].activity_logit)
                ).detach()
            ) / len(self.routes[index].spec.cells),
            reverse=True,
        )
        selected: list[int] = []
        calls = 0
        for route_id in ranked:
            cost = len(self.routes[route_id].spec.cells)
            if calls + cost <= max_cell_calls:
                selected.append(route_id)
                calls += cost
        if len(selected) < minimum_routes:
            raise RuntimeError("latency budget cannot retain the minimum number of routes")
        return tuple(sorted(selected))

# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""The optimized version of chapter 11's model: the same math, with documented techniques only.

OptimizedBlock subclasses naive.NaiveBlock, so both have the same parameters and load the same
state_dict; each rewrite can be switched on alone to measure it in isolation:

  zero_copy_qkv  split the fused projection with .view() + torch.unbind(dim=2), keeping the Q/K/V
                 axis next to (H, D). Q, K and V are slices of the projection buffer, and their
                 gradients land directly in its layout: no copy in backward. (FLUX case study,
                 Milestone 1.)
  compact_rope   store [cos, sin] pairs, (L, D/2, 2), and rotate with elementwise math: half the
                 table, no 6-D contraction, and it fuses with its neighbours under compilation.
                 Same multiplications and additions, so the result is bit-identical.
                 (FLUX case study, Milestone 2.)

And for the loop (TorchTitan TPU optimization guide, sections 4 and 6):

  train(..., log_every=N)  read the loss on the host every N steps, not every step.
  compile_model(model, device)
                 torch.compile(model, backend="tpu", dynamic=False) on a TPU. Training shapes are
                 fixed, so dynamic=False is the guide's setting. TorchTitan compiles per
                 transformer block (apply_compile); for a two-block model the whole model is the
                 same thing. On the CPU, pass a counting backend instead (compare.py does) to check
                 that the step compiles once and never again.

Nothing here changes what the model computes; compare.py checks that.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

import torch

from naive import HOST_READ, Model, ModelConfig, NaiveBlock, train_step


def rope_table_compact(pos: torch.Tensor, dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Compact [cos, sin] pairs: shape (L, dim/2, 2)."""
    scale = torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.float(), omega)
    return torch.stack([torch.cos(out).float(), torch.sin(out).float()], dim=-1)


def apply_rope_compact(xq: torch.Tensor, xk: torch.Tensor, table: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """(x0, x1) -> (x0 cos - x1 sin, x0 sin + x1 cos), elementwise. xq, xk: (B, L, H, D)."""
    cos = table[None, :, None, :, 0]                          # (1, L, 1, D/2)
    sin = table[None, :, None, :, 1]
    b, s, h, d = xq.shape
    xq_ = xq.float().view(b, s, h, d // 2, 2)
    xk_ = xk.float().view(b, s, h, d // 2, 2)
    xq0, xq1 = xq_[..., 0], xq_[..., 1]
    xk0, xk1 = xk_[..., 0], xk_[..., 1]
    xq_out = torch.stack([xq0 * cos - xq1 * sin, xq0 * sin + xq1 * cos], dim=-1).view(b, s, h, d)
    xk_out = torch.stack([xk0 * cos - xk1 * sin, xk0 * sin + xk1 * cos], dim=-1).view(b, s, h, d)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class OptimizedBlock(NaiveBlock):
    """NaiveBlock with the two copy-removing rewrites, each behind its own switch."""

    def __init__(self, cfg: ModelConfig, *, zero_copy_qkv: bool = True, compact_rope: bool = True
                 ) -> None:
        super().__init__(cfg)
        self.zero_copy_qkv = zero_copy_qkv
        self.compact_rope = compact_rope

    def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.zero_copy_qkv:
            return super().split_qkv(qkv)
        b, l, _ = qkv.shape
        q, k, v = torch.unbind(qkv.view(b, l, 3, self.cfg.heads, self.cfg.head_dim), dim=2)
        return q, k, v

    def rope_table(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if not self.compact_rope:
            return super().rope_table(seq_len, device)
        pos = torch.arange(seq_len, device=device)
        return rope_table_compact(pos, self.cfg.head_dim, self.cfg.theta)

    def apply_rope(self, q: torch.Tensor, k: torch.Tensor, table: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.compact_rope:
            return super().apply_rope(q, k, table)
        return apply_rope_compact(q, k, table)


def optimized_model(cfg: ModelConfig = ModelConfig(), *, zero_copy_qkv: bool = True,
                    compact_rope: bool = True) -> Model:
    return Model(cfg, lambda c: OptimizedBlock(c, zero_copy_qkv=zero_copy_qkv,
                                               compact_rope=compact_rope))


def compile_model(model: torch.nn.Module, device: torch.device, backend: Any = None
                  ) -> Callable[[torch.Tensor], torch.Tensor]:
    """torch.compile with the guide's settings. backend defaults to "tpu" on a TPU; on any other
    device a backend must be given (compare.py passes a counting backend on the CPU)."""
    if backend is None:
        if device.type != "tpu":
            raise ValueError("pass a backend when not on a TPU (for example a counting backend)")
        backend = "tpu"
    return torch.compile(model, backend=backend, dynamic=False)


def train(fwd: Callable[[torch.Tensor], torch.Tensor], opt: torch.optim.Optimizer,
          batches: Iterable[tuple[torch.Tensor, torch.Tensor]], *, log_every: int = 10
          ) -> list[float]:
    """The optimized loop: losses stay on the device and are read every `log_every` steps.

    Returns every step's loss, read in one transfer per `log_every` steps, so the loss curve can be
    compared with the naive loop's step for step.
    """
    if log_every < 1:
        raise ValueError("log_every must be at least 1")
    losses: list[float] = []
    pending: list[torch.Tensor] = []
    for x, y in batches:
        pending.append(train_step(fwd, opt, x, y))
        if len(pending) == log_every:
            with torch.profiler.record_function(HOST_READ):
                losses += torch.stack(pending).tolist()     # one host read per log_every steps
            pending = []
    if pending:
        with torch.profiler.record_function(HOST_READ):
            losses += torch.stack(pending).tolist()
    return losses

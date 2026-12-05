# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""The naive version of chapter 11's model: a correct port with the habits the playbook removes.

A small pre-norm transformer block (RMSNorm, fused QKV projection, rotary position embedding,
F.scaled_dot_product_attention, GELU MLP) stacked `depth` times, trained with SGD on an MSE loss.
It runs on any device and computes the right thing. Three habits make it slow on a TPU, each taken
from a source the chapter cites:

  * split_qkv moves the Q/K/V axis to the front (view, then permute, then unbind), the
    einops.rearrange pattern of the FLUX case study's reference DoubleStreamBlock. The forward pass
    returns strided views; in the backward pass autograd has to put the gradient back into the
    projection's layout, which materializes a copy (an aten::clone on the CPU, a `copy` op in
    XProf on a TPU).
  * rope_table / apply_rope build a full 2x2 rotation matrix per frequency pair and contract against
    6-D reshaped queries and keys, the FLUX reference RoPE: twice the table memory and extra stack
    and reshape work ("large copy blocks" in the case study's trace).
  * train() reads the loss with .item() on every step, a host sync that drains the TPU's queue each
    step (TorchTitan TPU optimization guide, section 6; book chapter 4).

optimized.py removes each one without changing what the model computes.

References: the FLUX case study, Milestones 1 and 2, whose reference code these habits follow
(https://torchtpu.readthedocs.io/en/0.2.0/case_studies_flux/); "TorchTPU Performance: Execution
Modes, XProf and Pallas Kernels", Part H
(https://dev.to/gde/torchtpu-performance-execution-modes-xprof-and-pallas-kernels-5995); and the
TorchTitan TPU optimization guide, section 6, host syncs (https://github.com/google-pytorch/
torchtitan/blob/main/torchtitan/experiments/tpu/torch-tpu-optimization-guide.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

# Label for every host read of the loss, so a profile can count them on any device.
HOST_READ = "host_read:loss"


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 256
    heads: int = 2
    mlp_ratio: int = 4
    depth: int = 2
    theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    def __post_init__(self) -> None:
        if self.hidden % self.heads:
            raise ValueError(f"hidden={self.hidden} is not divisible by heads={self.heads}")
        if self.head_dim % 2:
            raise ValueError(f"head_dim={self.head_dim} must be even for the rotary embedding")


# ----------------------------------------------------------------------------------------------- #
# Rotary embedding, reference form (FLUX case study, Milestone 2 "before")                         #
# ----------------------------------------------------------------------------------------------- #

def rope_table_ref(pos: torch.Tensor, dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Rotation matrices [[cos, -sin], [sin, cos]] per frequency pair: shape (L, dim/2, 2, 2)."""
    scale = torch.arange(0, dim, 2, dtype=torch.float32, device=pos.device) / dim
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.float(), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).float()


def apply_rope_ref(xq: torch.Tensor, xk: torch.Tensor, table: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """xq, xk: (B, L, H, D). table: (L, D/2, 2, 2), broadcast over batch and heads."""
    t = table[None, :, None]                                   # (1, L, 1, D/2, 2, 2)
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = t[..., 0] * xq_[..., 0] + t[..., 1] * xq_[..., 1]
    xk_out = t[..., 0] * xk_[..., 0] + t[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


# ----------------------------------------------------------------------------------------------- #
# The block                                                                                        #
# ----------------------------------------------------------------------------------------------- #

class RMSNorm(nn.Module):
    """RMSNorm computed in float32 and cast back (the guide's 'keep norms in fp32')."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).type_as(x)


class NaiveBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, cfg.mlp_ratio * d, bias=False)
        self.fc2 = nn.Linear(cfg.mlp_ratio * d, d, bias=False)

    # The three methods a subclass may override. Everything else is shared, so the naive and the
    # optimized block have the same parameters and load the same state_dict.
    def split_qkv(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B, L, 3*H*D) -> three (B, L, H, D). Moves the Q/K/V axis to the front, like
        einops.rearrange(qkv, "B L (K H D) -> K B L H D"): free in forward, a copy in backward."""
        b, l, _ = qkv.shape
        q, k, v = qkv.view(b, l, 3, self.cfg.heads, self.cfg.head_dim).permute(2, 0, 1, 3, 4).unbind(0)
        return q, k, v

    def rope_table(self, seq_len: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device)
        return rope_table_ref(pos, self.cfg.head_dim, self.cfg.theta)

    def apply_rope(self, q: torch.Tensor, k: torch.Tensor, table: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_rope_ref(q, k, table)

    def forward(self, x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = self.split_qkv(self.qkv(self.norm1(x)))
        q, k = self.apply_rope(q, k, table)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.proj(attn.transpose(1, 2).reshape(b, l, d))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Model(nn.Module):
    """`depth` blocks of one class. The rotary table is built once per forward and shared."""

    def __init__(self, cfg: ModelConfig, block_cls: Callable[[ModelConfig], nn.Module] = NaiveBlock
                 ) -> None:
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList(block_cls(cfg) for _ in range(cfg.depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        table = self.blocks[0].rope_table(x.shape[1], x.device)
        for blk in self.blocks:
            x = blk(x, table)
        return x


def naive_model(cfg: ModelConfig = ModelConfig()) -> Model:
    return Model(cfg, NaiveBlock)


# ----------------------------------------------------------------------------------------------- #
# The naive training loop                                                                          #
# ----------------------------------------------------------------------------------------------- #

def train_step(fwd: Callable[[torch.Tensor], torch.Tensor], opt: torch.optim.Optimizer,
               x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """One step: forward, MSE loss, backward, SGD update. Returns the loss tensor (on device)."""
    opt.zero_grad(set_to_none=True)
    loss = F.mse_loss(fwd(x).float(), y.float())
    loss.backward()
    opt.step()
    return loss.detach()


def train(fwd: Callable[[torch.Tensor], torch.Tensor], opt: torch.optim.Optimizer,
          batches: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> list[float]:
    """The naive loop: logs the loss with .item() on every step, a host sync each step."""
    losses = []
    for x, y in batches:
        loss = train_step(fwd, opt, x, y)
        with torch.profiler.record_function(HOST_READ):
            losses.append(loss.item())      # host sync: the TPU queue drains before the next step
    return losses

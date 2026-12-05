# Copyright 2026 the TorchTPU Book contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-PyTorch reference for the fused residual RMSNorm + SwiGLU kernel.

    h   = x + residual
    y   = h * rsqrt(mean(h^2, -1) + eps) * norm_weight
    out = silu(y @ w_gate) * (y @ w_up)

The add and the normalization run in float32, `y` is rounded to the weights' dtype before the
matmuls, the matmuls accumulate in float32 like the MXU, and the result is cast to the input dtype. `norm_weight` has
shape (1, hidden) so that its Pallas block is a legal 2D tile.

`reference_unfused()` computes the same thing from stock PyTorch modules (`F.rms_norm`, `F.linear`)
so the reference itself is checked against an independent formulation.

Parts of this module derive from code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py
(Apache 2.0; see NOTICE).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def fused_rmsnorm_swiglu_reference(x: torch.Tensor, residual: torch.Tensor,
                                   norm_weight: torch.Tensor, w_gate: torch.Tensor,
                                   w_up: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    h = x.float() + residual.float()
    y = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * norm_weight.float()
    y = y.to(w_gate.dtype)
    g = torch.matmul(y.float(), w_gate.float())
    u = torch.matmul(y.float(), w_up.float())
    return (F.silu(g) * u).to(x.dtype)


def reference_unfused(x: torch.Tensor, residual: torch.Tensor, norm_weight: torch.Tensor,
                      w_gate: torch.Tensor, w_up: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The same block written the way a model usually writes it, in float32."""
    h = (x + residual).float()
    y = F.rms_norm(h, (h.shape[-1],), weight=norm_weight.float().reshape(-1), eps=eps)
    gate = F.linear(y, w_gate.float().t())
    up = F.linear(y, w_up.float().t())
    return F.silu(gate) * up


def make_inputs(rows: int, hidden: int, inter: int, dtype: torch.dtype = torch.float32,
                seed: int = 0, device: str | torch.device = "cpu") -> tuple[torch.Tensor, ...]:
    """x, residual, norm_weight (1, hidden), w_gate and w_up (hidden, inter), scaled like a layer."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, hidden, generator=g)
    res = torch.randn(rows, hidden, generator=g)
    w = 1.0 + 0.1 * torch.randn(1, hidden, generator=g)
    wg = torch.randn(hidden, inter, generator=g) / math.sqrt(hidden)
    wu = torch.randn(hidden, inter, generator=g) / math.sqrt(hidden)
    return tuple(t.to(device=device, dtype=dtype) for t in (x, res, w, wg, wu))


# Tolerances for comparing the kernel with the reference. bf16 has 8 significant bits, so one
# rounding step at the output's magnitude is about 1e-2 (chapter 6); float32 differs only in
# accumulation order.
TOLERANCES = {torch.float32: dict(atol=1e-4, rtol=1e-4),
              torch.bfloat16: dict(atol=2e-2, rtol=2e-2)}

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
"""Chapter 12, problem 6: a fused residual add + RMSNorm kernel with two outputs.

A pre-norm transformer block needs both the new residual stream h = x + residual (for the next
skip connection) and the normalized y = rmsnorm(h) * weight (for the next projection). The kernel
reads x and residual once and writes h and y once; the unfused version writes h, reads it back to
normalize it, and writes y.

    grid (rows // block_rows,)
    in:  x, residual (block_rows, hidden) at (i, 0); weight (1, hidden) at (0, 0)
    out: h, y        (block_rows, hidden) at (i, 0)

Register it from PyTorch on a TPU with
    op = torch.tpu.pallas.jax_op("ch12::residual_rmsnorm", make_residual_rmsnorm(256))
    h, y = op(x, residual, weight)
The return annotation tuple[jax.Array, jax.Array] gives the op two tensor outputs, as the
SplashAttention forward's (out, logsumexp) does in the FLUX case study.

    python code/solutions/ch12/residual_rmsnorm.py --cpu-smoke     # needs jax for the kernel part
"""
# No `from __future__ import annotations`: jax_op needs real annotation objects (see kernel.py).
import argparse
import sys

import torch


def residual_rmsnorm_reference(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                               eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    h = x.float() + residual.float()
    y = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * weight.float()
    return h.to(x.dtype), y.to(x.dtype)


def make_residual_rmsnorm(block_rows=256, eps=1e-6, interpret=False):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    interp = pltpu.InterpretParams() if interpret == "tpu" else bool(interpret)

    def kernel(x_ref, res_ref, w_ref, h_ref, y_ref):
        h = x_ref[...].astype(jnp.float32) + res_ref[...].astype(jnp.float32)
        y = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + eps)
        h_ref[...] = h.astype(h_ref.dtype)
        y_ref[...] = (y * w_ref[...].astype(jnp.float32)).astype(y_ref.dtype)

    def residual_rmsnorm(x: jax.Array, residual: jax.Array,
                         weight: jax.Array) -> tuple[jax.Array, jax.Array]:
        rows, hidden = x.shape
        br = min(block_rows, rows)
        if rows % br:
            raise ValueError(f"block_rows={br} does not divide rows={rows}")
        row_tile = pl.BlockSpec((br, hidden), lambda i: (i, 0))
        out = jax.ShapeDtypeStruct((rows, hidden), x.dtype)
        return pl.pallas_call(
            kernel,
            out_shape=(out, out),
            grid=(rows // br,),
            in_specs=[row_tile, row_tile, pl.BlockSpec((1, hidden), lambda i: (0, 0))],
            out_specs=(row_tile, row_tile),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=interp,
        )(x, residual, weight)

    return residual_rmsnorm


def run_interpreted(x, residual, weight, block_rows=64):
    import jax.numpy as jnp
    import numpy as np

    jdt = jnp.bfloat16 if x.dtype == torch.bfloat16 else jnp.float32
    fn = make_residual_rmsnorm(block_rows, interpret="tpu")
    h, y = fn(*(jnp.asarray(t.float().numpy(), dtype=jdt) for t in (x, residual, weight)))
    return (torch.from_numpy(np.array(h, dtype=np.float32)),
            torch.from_numpy(np.array(y, dtype=np.float32)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.parse_args(argv)
    g = torch.Generator().manual_seed(0)
    x, res = torch.randn(256, 512, generator=g), torch.randn(256, 512, generator=g)
    w = 1.0 + 0.1 * torch.randn(1, 512, generator=g)
    h_ref, y_ref = residual_rmsnorm_reference(x, res, w)
    try:
        import jax  # noqa: F401
    except ImportError:
        print("jax not installed: reference only, output shapes", tuple(h_ref.shape), tuple(y_ref.shape))
        print("cpu-smoke: OK")
        return 0
    h, y = run_interpreted(x, res, w)
    eh, ey = (h - h_ref).abs().max().item(), (y - y_ref).abs().max().item()
    print(f"TPU interpreter, grid=4: max |err| h {eh:.2e}, y {ey:.2e}")
    ok = torch.allclose(h, h_ref, atol=1e-5) and torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)
    print("cpu-smoke: " + ("OK" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

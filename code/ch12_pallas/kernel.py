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
"""The fused residual RMSNorm + SwiGLU kernel in JAX Pallas. No torch import.

The grid has a second axis that tiles the intermediate dimension so that large MLPs fit in VMEM,
and a choice of grid order.

    grid step (i, j):  x, residual blocks      (block_rows, hidden)   index (i, 0)
                       norm weight block        (1, hidden)            index (0, 0)
                       gate, up weight blocks   (hidden, block_inter)  index (0, j)
                       output block             (block_rows, block_inter) index (i, j)

With block_inter == inter the second axis has one step and each row tile runs as one block.

`make_fused_rmsnorm_swiglu()` returns a JAX function annotated with `jax.Array`, which is what
`torch.tpu.pallas.jax_op(name, fn)` needs to infer a PyTorch op schema. Do not add
`from __future__ import annotations` to this file: jax_op reads the annotations with
`inspect.signature(fn, eval_str=True)`, and the factory imports jax lazily, so the annotations must
be real objects when the inner function is defined.

`bug=` builds one of four deliberately broken variants, used by the tests and by
`run.py --cpu-smoke` to show what the interpreter catches and what it does not.

Parts of this module derive from code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py
(Apache 2.0; see NOTICE).
"""

BUGS = (
    "x_map_ignores_i",    # x and residual index maps return (0, 0): every row tile reads tile 0
    "out_map_ignores_j",  # output index map returns (i, 0): every inter tile writes column tile 0
    "x_map_off_by_one",   # x index map returns (i + 1, 0): the last step reads past the array
    "floor_grid",         # no divisibility check: grid = rows // block_rows drops the tail rows
)


def jax_available() -> bool:
    try:
        import jax  # noqa: F401
        from jax.experimental import pallas  # noqa: F401
    except ImportError:
        return False
    return True


def tpu_interpret_params():
    """The TPU interpreter the JAX Pallas guide recommends checking kernels against.

    Unlike `interpret=True`, it fills memory the kernel never wrote with NaN and raises on an
    out-of-bounds block read instead of clamping it (checked with jax 0.12.1)."""
    from jax.experimental.pallas import tpu as pltpu
    return pltpu.InterpretParams()


def make_fused_rmsnorm_swiglu(block_rows=256, block_inter=None, eps=1e-6,
                              grid_order="rows_outer", interpret=False,
                              vmem_limit_bytes=None, bug=None):
    """Returns `fused_rmsnorm_swiglu(x, residual, norm_weight, w_gate, w_up) -> out` (needs jax).

    interpret: False on a TPU (via jax_op); True for the generic Pallas interpreter;
        "tpu" for `pltpu.InterpretParams()`, the stricter TPU interpreter.
    vmem_limit_bytes: passed to `pltpu.CompilerParams`, the per-kernel scoped VMEM limit that
        torch_tpu's own rowwise_scaled_grouped_mm kernel sets (48 MiB there).
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if grid_order not in ("rows_outer", "inter_outer"):
        raise ValueError(f"unknown grid_order {grid_order!r}")
    if bug is not None and bug not in BUGS:
        raise ValueError(f"unknown bug {bug!r}; choose from {BUGS}")
    interp = tpu_interpret_params() if interpret == "tpu" else bool(interpret)

    def kernel(x_ref, res_ref, w_ref, wg_ref, wu_ref, o_ref):
        # VPU, float32: residual add and RMSNorm of one (block_rows, hidden) tile.
        h = x_ref[...].astype(jnp.float32) + res_ref[...].astype(jnp.float32)
        y = h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + eps)
        y = (y * w_ref[...].astype(jnp.float32)).astype(wg_ref.dtype)
        # MXU, float32 accumulation: one (hidden, block_inter) slice of each projection.
        g = jnp.dot(y, wg_ref[...], preferred_element_type=jnp.float32)
        u = jnp.dot(y, wu_ref[...], preferred_element_type=jnp.float32)
        o_ref[...] = (jax.nn.silu(g) * u).astype(o_ref.dtype)

    def fused_rmsnorm_swiglu(x: jax.Array, residual: jax.Array, norm_weight: jax.Array,
                             w_gate: jax.Array, w_up: jax.Array) -> jax.Array:
        rows, hidden = x.shape
        inter = w_gate.shape[1]
        br = min(block_rows, rows)
        bi = inter if block_inter is None else min(block_inter, inter)
        if bug != "floor_grid" and (rows % br or inter % bi):
            raise ValueError(f"blocks ({br}, {bi}) do not divide (rows={rows}, inter={inter}); "
                             "the grid would skip the remainder")
        nr, ni = rows // br, inter // bi

        # Index maps written in (row tile i, inter tile j); the grid order only permutes arguments.
        def x_map(i, j):
            if bug == "x_map_ignores_i":
                return (0, 0)
            if bug == "x_map_off_by_one":
                return (i + 1, 0)
            return (i, 0)

        def w_map(i, j):
            return (0, j)

        def out_map(i, j):
            return (i, 0) if bug == "out_map_ignores_j" else (i, j)

        def const_map(i, j):
            return (0, 0)

        if grid_order == "rows_outer":
            grid = (nr, ni)
            def order(f):
                return lambda a, b: f(a, b)
        else:
            grid = (ni, nr)
            def order(f):
                return lambda a, b: f(b, a)

        x_spec = pl.BlockSpec((br, hidden), order(x_map))
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((rows, inter), x.dtype),
            grid=grid,
            in_specs=[
                x_spec,
                x_spec,
                pl.BlockSpec((1, hidden), order(const_map)),
                pl.BlockSpec((hidden, bi), order(w_map)),
                pl.BlockSpec((hidden, bi), order(w_map)),
            ],
            out_specs=pl.BlockSpec((br, bi), order(out_map)),
            # Every output block depends on one (i, j) only: both axes are independent.
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=vmem_limit_bytes,
            ),
            interpret=interp,
            name="ch12_fused_rmsnorm_swiglu",
        )(x, residual, norm_weight, w_gate, w_up)

    return fused_rmsnorm_swiglu

# Chapter 12 companion code: custom kernels with Pallas

Code for [chapter 12](../../docs/book/part3/ch12-pallas-kernels.md): a fused residual
RMSNorm + SwiGLU kernel in a standalone kernel module, a PyTorch reference and a tile planner, with
a second grid axis over the intermediate dimension and a choice of grid order. Parts of this code
derive from the sample code in [`code/samples`](../samples/) (Apache 2.0; see `NOTICE`).

| File | What it does |
| :- | :- |
| `kernel.py` | JAX Pallas only, no torch. `make_fused_rmsnorm_swiglu(block_rows, block_inter, eps, grid_order, interpret, vmem_limit_bytes, bug)` returns the `jax.Array`-annotated function that `torch.tpu.pallas.jax_op` registers. `interpret="tpu"` uses `pltpu.InterpretParams()`, `interpret=True` the generic interpreter. `bug=` builds one of four broken variants (`BUGS`) for the failure-mode demos. |
| `reference.py` | `fused_rmsnorm_swiglu_reference` (the fused block's math in plain PyTorch), `reference_unfused` (the same block from `F.rms_norm` and `F.linear`), `make_inputs`, `TOLERANCES`. |
| `tiles.py` | Pure Python. `plan_tiles` checks block alignment and grid coverage and estimates the double-buffered VMEM footprint (padded to whole tiles, chapter 5) and the HBM bytes read for each grid order; `best_block_inter` finds the largest intermediate block that fits a VMEM budget. |
| `run.py` | `--cpu-smoke`: plans, reference check, the kernel in both interpreters against the reference, and the broken variants. Without the flag, on a TPU VM: `jax_op` registration, `verifier.verify(..., mode=STATIC)`, eager and compiled parity, timing against the compiled reference, `--profile-dir` traces. |

```bash
python code/ch12_pallas/run.py --cpu-smoke          # any machine; ends "cpu-smoke: OK"
pytest tests/ch12 -q

# Optional, to run the kernel in the Pallas interpreter on the CPU (otherwise skipped):
pip install -r requirements-optional.txt            # jax[cpu]

# On a TPU VM with TorchTPU and jax installed (defaults: a 4096 x 4096 x 14336 bf16 MLP,
# block_inter 1024, inter_outer, a 64 MiB scoped VMEM limit for the kernel)
python code/ch12_pallas/run.py
python code/ch12_pallas/run.py --profile-dir /tmp/ch12_traces
xprof --logdir=/tmp/ch12_traces --port=6006
```

What each path shows:

- **Planner (always).** The chapter's default shape (1024 rows, hidden 512, intermediate 1024,
  256-row blocks) needs 8.53 MiB of VMEM; a
  4096 x 14336 MLP needs about 502 MiB without tiling the intermediate dimension and 47.25 MiB
  with 1024-wide blocks. With those blocks, `rows_outer` re-reads both weight matrices for every
  row tile (3,648 MiB of HBM reads, 244 FLOPs per byte, below v6e's ridge of 560) while
  `inter_outer` reads them once (1,120 MiB, 745 FLOPs per byte).
- **Interpreter (with jax).** The kernel matches the reference to 4.8e-6 in float32 and 7.8e-3 in
  bf16 (one bf16 rounding step) for every grid order and tiling. Four broken variants show what
  each interpreter catches: an index map that ignores the row index gives wrong rows and no error;
  an output map that ignores the column index, or a grid that drops the tail, leaves memory
  unwritten, which the interpreter fills with NaN; an off-by-one index map raises an
  out-of-bounds error in `pltpu.InterpretParams()` but is silently clamped by `interpret=True`.
  A 36-row block runs correctly in the interpreter although it breaks the TPU tile rule: only the
  planner (and, on a TPU, lowering) catches alignment and VMEM problems.
- **TPU (not run in CI).** Registers the kernel, verifies it statically, compares eager and
  compiled outputs with the reference at bf16 tolerance, and reports the mean step time of the
  kernel against the compiled reference. No TPU timing is claimed for this kernel; keep it only if
  it is faster on your chip and the trace shows why.

Notes:

- **Do not add `from __future__ import annotations` to `kernel.py`.** `jax_op` reads the
  `jax.Array` annotations with `inspect.signature(fn, eval_str=True)` to build the op schema.
- **One owner of the TPU per process.** In the TPU path the kernel is only traced by JAX, on
  abstract shapes; the verifier runs in `STATIC` mode, which never creates JAX devices. The CPU
  smoke sets `JAX_PLATFORMS=cpu` before JAX is imported.
- **Unwritten memory on a TPU is not NaN.** The interpreter's NaN fill makes coverage bugs
  visible on a CPU; on the TPU the same bug returns whatever the output buffer held.

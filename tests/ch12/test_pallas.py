"""Tests for code/ch12_pallas (CPU only).

The planner and the reference always run. The kernel tests run the Pallas kernel in the
interpreter on the CPU and are skipped cleanly when `jax` is not installed
(pip install -r requirements-optional.txt).
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch12_pallas"
SOL = ROOT / "code" / "solutions" / "ch12"


def _load(name: str, where: Path = CODE, prefix: str = ""):
    if str(where) not in sys.path:
        sys.path.insert(0, str(where))
    spec = importlib.util.spec_from_file_location(prefix + name, where / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[prefix + name] = mod
    spec.loader.exec_module(mod)
    return mod


tiles = _load("tiles")
reference = _load("reference")
kernel = _load("kernel")
run = _load("run")
sol = _load("residual_rmsnorm", SOL, "ch12_sol_")

HAS_JAX = kernel.jax_available()
needs_jax = pytest.mark.skipif(not HAS_JAX, reason="jax not installed (requirements-optional.txt)")


# ---- the planner ------------------------------------------------------------------------------

def test_default_plan_matches_the_estimate_plus_tile_padding():
    p = tiles.plan_tiles(1024, 512, 1024, block_rows=256)
    assert p.ok and p.grid == (4, 1)
    # The basic block-size formula gives 8,914,944 bytes (8.50 MiB); padding the (1, 512) norm weight
    # block to a (16, 512) bf16 tile adds 2 * 15 * 512 * 2 bytes.
    assert p.vmem_bytes == 8_914_944 + 2 * 15 * 512 * 2


def test_padded_bytes_follow_the_chapter_5_tile_rule():
    assert tiles.sublanes(4) == 8 and tiles.sublanes(2) == 16 and tiles.sublanes(1) == 32
    assert tiles.padded_bytes(1, 512, 2) == 16 * 512 * 2
    assert tiles.padded_bytes(20, 200, 4) == 24 * 256 * 4


def test_alignment_and_coverage_problems():
    assert not tiles.plan_tiles(1024, 500, 1024).aligned                     # lanes
    assert not tiles.plan_tiles(216, 256, 512, dtype_bytes=4, block_rows=36).aligned
    p = tiles.plan_tiles(288, 256, 512, block_rows=64)                       # 32 rows left over
    assert any("never be computed" in s for s in p.problems)
    q = tiles.plan_tiles(1024, 512, 1024, block_rows=8)                      # legal, half-packed bf16
    assert q.aligned and q.notes


def test_large_mlp_needs_inter_tiling_and_the_grid_order_sets_hbm_reads():
    full = tiles.plan_tiles(4096, 4096, 14336, block_rows=256)
    assert not full.fits
    best = tiles.best_block_inter(4096, 4096, 14336, block_rows=256)
    assert best is not None and best.block_inter == 1024 and best.fits
    rows_outer = tiles.plan_tiles(4096, 4096, 14336, block_rows=256, block_inter=1024)
    inter_outer = tiles.plan_tiles(4096, 4096, 14336, block_rows=256, block_inter=1024,
                                   grid_order="inter_outer")
    mib = tiles.MiB
    # rows_outer: x once (64 MiB) + weights 16 times (224 MiB each pass); inter_outer: the reverse.
    assert rows_outer.hbm_read_bytes == 64 * mib + 16 * 224 * mib + 8192
    assert inter_outer.hbm_read_bytes == 224 * mib + 14 * 64 * mib + 8192
    assert rows_outer.intensity < tiles.RIDGE["v6e"] < inter_outer.intensity


def test_unknown_grid_order_rejected():
    with pytest.raises(ValueError):
        tiles.plan_tiles(256, 256, 256, grid_order="diagonal")


# ---- the reference ----------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reference_matches_stock_pytorch_modules(dtype):
    args = reference.make_inputs(64, 256, 512, dtype=dtype)
    ref = reference.fused_rmsnorm_swiglu_reference(*args).float()
    alt = reference.reference_unfused(*args)
    tol = dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else reference.TOLERANCES[dtype]
    torch.testing.assert_close(ref, alt, **tol)


def test_cpu_smoke_runs_without_jax(monkeypatch, capsys):
    monkeypatch.setattr(run.K, "jax_available", lambda: False)
    assert run.run_cpu_smoke() == 0
    assert "skipped: jax is not installed" in capsys.readouterr().out


def test_cpu_smoke_subprocess_exits_zero():
    proc = subprocess.run([sys.executable, str(CODE / "run.py"), "--cpu-smoke"],
                          capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "cpu-smoke: OK" in proc.stdout


# ---- the kernel in the interpreter ------------------------------------------------------------

def _interp(args, **kw):
    return run.run_interpreted(args, **kw)


@needs_jax
def test_kernel_signature_is_what_jax_op_needs():
    import jax

    sig = inspect.signature(kernel.make_fused_rmsnorm_swiglu(), eval_str=True)
    assert all(p.annotation is jax.Array for p in sig.parameters.values())
    assert sig.return_annotation is jax.Array


@needs_jax
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("order", ["rows_outer", "inter_outer"])
@pytest.mark.parametrize("block_inter", [None, 128])
def test_kernel_matches_reference(dtype, order, block_inter):
    args = reference.make_inputs(128, 256, 512, dtype=dtype)
    ref = reference.fused_rmsnorm_swiglu_reference(*args).float()
    out = _interp(args, interpret="tpu", block_rows=32, block_inter=block_inter, grid_order=order)
    torch.testing.assert_close(out, ref, **reference.TOLERANCES[dtype])


@needs_jax
def test_grid_order_and_inter_tiling_do_not_change_the_result():
    args = reference.make_inputs(128, 256, 512)
    a = _interp(args, block_rows=32, block_inter=None)
    b = _interp(args, block_rows=32, block_inter=128, grid_order="inter_outer")
    assert torch.equal(a, b)


@needs_jax
def test_divisibility_guard():
    args = reference.make_inputs(288, 256, 512)
    with pytest.raises(ValueError, match="do not divide"):
        _interp(args, block_rows=64, block_inter=128)


@needs_jax
def test_ignored_row_index_gives_silently_wrong_rows():
    args = reference.make_inputs(256, 256, 512)
    out = _interp(args, block_rows=64, block_inter=128, bug="x_map_ignores_i")
    ref = reference.fused_rmsnorm_swiglu_reference(*args)
    assert not torch.isnan(out).any()                       # no NaN: nothing looks wrong
    torch.testing.assert_close(out[:64], ref[:64])          # tile 0 is right
    assert not torch.allclose(out[64:], ref[64:])           # every other row tile is wrong


@needs_jax
@pytest.mark.parametrize("bug,nan", [("out_map_ignores_j", 256 * 384), ("floor_grid", 32 * 512)])
def test_unwritten_output_is_nan_in_the_interpreter(bug, nan):
    rows = 288 if bug == "floor_grid" else 256
    args = reference.make_inputs(rows, 256, 512)
    out = _interp(args, block_rows=64, block_inter=128, bug=bug)
    assert int(torch.isnan(out).sum()) == nan


@needs_jax
def test_out_of_bounds_block_raises_only_in_the_tpu_interpreter():
    args = reference.make_inputs(256, 256, 512)
    with pytest.raises(Exception, match="Out-of-bounds block index"):
        _interp(args, interpret="tpu", block_rows=64, block_inter=128, bug="x_map_off_by_one")
    out = _interp(args, interpret=True, block_rows=64, block_inter=128, bug="x_map_off_by_one")
    assert not torch.isnan(out).any()                      # clamped read: wrong but no error
    assert not torch.allclose(out, reference.fused_rmsnorm_swiglu_reference(*args))


@needs_jax
def test_interpreter_does_not_check_tile_alignment():
    args = reference.make_inputs(216, 256, 512)
    out = _interp(args, block_rows=36, block_inter=128)
    torch.testing.assert_close(out, reference.fused_rmsnorm_swiglu_reference(*args),
                               **reference.TOLERANCES[torch.float32])
    assert not tiles.plan_tiles(216, 256, 512, dtype_bytes=4, block_rows=36).aligned


# ---- the worked-problem solution --------------------------------------------------------------

def test_solution_reference_shapes():
    x = torch.randn(64, 256)
    h, y = sol.residual_rmsnorm_reference(x, x, torch.ones(1, 256))
    assert h.shape == y.shape == (64, 256)


@needs_jax
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_solution_kernel_matches_reference(dtype):
    g = torch.Generator().manual_seed(1)
    x, res = torch.randn(128, 256, generator=g), torch.randn(128, 256, generator=g)
    w = 1.0 + 0.1 * torch.randn(1, 256, generator=g)
    x, res, w = (t.to(dtype) for t in (x, res, w))
    h_ref, y_ref = sol.residual_rmsnorm_reference(x, res, w)
    h, y = sol.run_interpreted(x, res, w, block_rows=32)
    tol = reference.TOLERANCES[dtype]
    torch.testing.assert_close(h, h_ref.float(), **tol)
    torch.testing.assert_close(y, y_ref.float(), **tol)


def test_solution_cpu_smoke():
    proc = subprocess.run([sys.executable, str(SOL / "residual_rmsnorm.py"), "--cpu-smoke"],
                          capture_output=True, text=True, timeout=300, cwd=ROOT,
                          env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert proc.returncode == 0, proc.stdout + proc.stderr

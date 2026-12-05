"""Tests for the chapter 2 companion code (CPU only)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch02_rooflines"


def _load(name: str):
    # `code` is also a stdlib module name, so load by path instead of importing a package.
    spec = importlib.util.spec_from_file_location(f"ch02_{name}", CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rl = _load("roofline")
V6E = rl.CHIPS["v6e"]
V7X = rl.CHIPS["v7x"]


def test_square_gemm_intensity():
    # Chapter 2: a [4096, 4096] x [4096, 4096] bf16 GEMM has intensity 1365.3 FLOPs/byte.
    assert rl.arithmetic_intensity(4096, 4096, 4096) == pytest.approx(1365.3, abs=0.05)


@pytest.mark.parametrize("chip", ["v6e", "v7x"])
def test_square_gemm_is_compute_bound(chip):
    c = rl.CHIPS[chip]
    ai = rl.arithmetic_intensity(4096, 4096, 4096)
    assert rl.bound(ai, c.bf16_flops_per_device, c.hbm_bw_per_device) == "compute"


def test_ridge_points_v6e_v7x():
    # Chapter 2 table: v6e ridge about 560, v7x about 313 FLOPs/byte (peak); per chip and per device agree.
    assert rl.ridge_point(V6E.bf16_flops_per_chip, V6E.hbm_bw_per_chip) == pytest.approx(560.4, abs=0.1)
    assert rl.ridge_point(V7X.bf16_flops_per_chip, V7X.hbm_bw_per_chip) == pytest.approx(312.6, abs=0.1)
    assert rl.ridge_point(V7X.bf16_flops_per_device, V7X.hbm_bw_per_device) == pytest.approx(
        rl.ridge_point(V7X.bf16_flops_per_chip, V7X.hbm_bw_per_chip))


def test_v5e_ridge_matches_scaling_book():
    # Scaling book Part 1: about 240 FLOPs/byte for v5e (1.97e14 / 8.2e11).
    v5e = rl.CHIPS["v5e"]
    assert rl.ridge_point(v5e.bf16_flops_per_chip, v5e.hbm_bw_per_chip) == pytest.approx(240, rel=0.01)


def test_bound_memory_for_gemv():
    ai = rl.arithmetic_intensity(1, 8192, 8192)
    assert ai < 1.01
    assert rl.bound(ai, V7X.bf16_flops_per_device, V7X.hbm_bw_per_device) == "memory"


def test_bound_rejects_bad_input():
    with pytest.raises(ValueError):
        rl.bound(-1.0, 1e15, 1e12)
    with pytest.raises(ValueError):
        rl.bound(10.0, 0.0, 1e12)


def test_small_batch_intensity_is_about_batch():
    # B << D, F: intensity tends to B (scaling book Part 1).
    assert rl.arithmetic_intensity(64, 16384, 16384) == pytest.approx(64, rel=0.01)


def test_int8_bytes_double_intensity():
    assert rl.arithmetic_intensity(512, 512, 512, bytes_per_el=1) == pytest.approx(
        2 * rl.arithmetic_intensity(512, 512, 512, bytes_per_el=2))


def test_elementwise_add_intensity():
    # bf16 add: 1 FLOP per element, 2 reads + 1 write of 2 bytes each.
    assert rl.elementwise_intensity(flops_per_el=1, n_inputs=2, n_outputs=1, bytes_per_el=2) == pytest.approx(1 / 6)


def test_estimate_square_gemm_v6e():
    e = rl.estimate(rl.matmul_flops(4096, 4096, 4096), rl.matmul_bytes(4096, 4096, 4096),
                    V6E.bf16_flops_per_device, V6E.hbm_bw_per_device)
    assert e.t_math == pytest.approx(149.7e-6, rel=0.01)
    assert e.t_mem == pytest.approx(61.5e-6, rel=0.01)
    assert e.lower == e.t_math
    assert e.upper == pytest.approx(e.t_math + e.t_mem)
    assert e.bound == "compute"


def test_attainable_is_min_of_roofs():
    peak, bw = V6E.bf16_flops_per_device, V6E.hbm_bw_per_device
    assert rl.attainable_flops(1.0, peak, bw) == pytest.approx(bw)
    assert rl.attainable_flops(1e6, peak, bw) == peak


@pytest.mark.parametrize("chip,expected", [("v6e", 650), ("v7x", 339)])
def test_critical_batch_exact(chip, expected):
    c = rl.CHIPS[chip]
    b = rl.critical_batch(8192, 8192, c.bf16_flops_per_device, c.hbm_bw_per_device)
    assert b == expected
    ridge = rl.ridge_point(c.bf16_flops_per_device, c.hbm_bw_per_device)
    # Smallest integer B that is compute-bound: B is at or above the ridge, B - 1 is below it.
    assert rl.arithmetic_intensity(b, 8192, 8192) >= ridge
    assert rl.arithmetic_intensity(b - 1, 8192, 8192) < ridge


def test_critical_batch_none_when_layer_too_small():
    # D = F = 1024 caps intensity at D*F/(D+F) = 512, below the v6e ridge.
    assert rl.critical_batch(1024, 1024, V6E.bf16_flops_per_device, V6E.hbm_bw_per_device) is None


def test_ici_two_chip_threshold():
    # Scaling book Part 1 network example: v5e numbers give D > 8755.
    assert rl.ici_critical_d(1.97e14, 4.5e10) == pytest.approx(8755, abs=1)
    # v6e: 918e12 FLOP/s, 90 GB/s one way per link.
    assert rl.ici_critical_d(918e12, 90e9) == pytest.approx(20400)


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(CODE / "roofline.py"), "--cpu-smoke"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "1365.3" in r.stdout
    assert "cpu-smoke OK" in r.stdout

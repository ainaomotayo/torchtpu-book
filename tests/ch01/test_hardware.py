"""Tests for the chapter 1 companion code (CPU only)."""
from __future__ import annotations

import importlib.util
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch01_hardware"


def _load(name: str):
    # `code` is also a stdlib module name, so load by path instead of importing a package.
    spec = importlib.util.spec_from_file_location(f"ch01_{name}", CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


hw = _load("hardware_math")
sy = _load("systolic")


def test_v7x_peak_matches_spec():
    # 2 MXUs x 2 TensorCores x 2.2 GHz, bf16[8,256] @ bf16[256,256] every 4 cycles.
    peak = hw.peak_bf16_flops(mxus_per_core=2, cores_per_chip=2, clock_hz=2.2e9)
    assert peak == pytest.approx(hw.CHIPS["v7x"].bf16_flops_per_chip, rel=0.01)


def test_one_mxu_rate():
    # Scaling book: about 5.8e14 bf16 FLOP/s per MXU on v7x at 2.2 GHz.
    assert hw.mxu_flops_per_cycle() * 2.2e9 == pytest.approx(5.8e14, rel=0.01)


def test_pre_v6e_mxu_is_quarter_rate_per_cycle():
    assert hw.mxu_flops_per_cycle(dim=128, cycles=8) * 8 == hw.mxu_flops_per_cycle()


def test_v6e_pod_totals():
    pod = hw.pod_totals(chips=256, chips_per_host=8, cores_per_chip=1, chip=hw.CHIPS["v6e"])
    assert pod["hosts"] == 32
    assert pod["tensorcores"] == 256
    assert pod["hbm_bytes"] == 8 * 2**40


def test_weight_stream_lower_bound():
    # Scaling book Question 1: 200e9 bf16 params on 32 v6e chips at 1.6e12 B/s is about 7.8 ms.
    chip = hw.Chip("v6e-book", 918e12, 32 * 2**30, 1.6e12, 1)
    assert hw.weight_stream_seconds(200e9, 2, 32, chip) == pytest.approx(7.8e-3, rel=0.01)


def test_ici_transfer():
    t = hw.ici_transfer_seconds(2 * 8 * 128 * 8192, links=2, link_bw_one_way=4.5e10, hops=6, hop_latency_s=1e-6)
    assert t == pytest.approx(192.4e-6, rel=0.01)


@pytest.mark.parametrize("shape", [(3, 3, 3), (1, 1, 1), (2, 5, 4), (6, 3, 2), (8, 8, 8)])
def test_systolic_matches_matmul(shape):
    b, k, n = shape
    rng = random.Random(sum(shape))
    x = [[rng.randint(-4, 4) for _ in range(k)] for _ in range(b)]
    w = [[rng.randint(-4, 4) for _ in range(n)] for _ in range(k)]
    y, snaps = sy.simulate(x, w)
    assert y == sy.matmul(x, w)
    assert len(snaps) == sy.cycles_for(b, k, n)
    # Every output leaves the array exactly once.
    leaving = [key for s in snaps for key in s.outputs]
    assert sorted(leaving) == [(i, j) for i in range(b) for j in range(n)]


def test_systolic_rejects_bad_shapes():
    with pytest.raises(ValueError):
        sy.simulate([[1, 2]], [[1], [2], [3]])


@pytest.mark.parametrize("script", ["hardware_math.py", "systolic.py"])
def test_cpu_smoke_exits_zero(script):
    r = subprocess.run([sys.executable, str(CODE / script), "--cpu-smoke"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "cpu-smoke OK" in r.stdout

"""Tests for the chapter 2 worked-problem solutions (CPU only)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOL = ROOT / "code" / "solutions" / "ch02"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"ch02_sol_{name}", SOL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cb = _load("critical_batch")
mlp = _load("mlp_estimate")


def test_critical_batch_table():
    t = cb.table()
    assert t[("v6e", 1024)] is None            # intensity caps at 512 < 560.4
    assert t[("v7x", 1024)] == 803
    assert t[("v6e", 4096)] == 772
    assert t[("v7x", 4096)] == 369
    assert t[("v6e", 8192)] == 650
    assert t[("v7x", 8192)] == 339
    # Bigger layers reach the ridge at smaller batches, and v7x always before v6e.
    for d in (4096, 8192):
        assert t[("v7x", d)] < t[("v6e", d)]


def test_mlp_block_estimate():
    rows, lo, hi = mlp.block_estimate(4096, 4096, 14336)
    bounds = {op.name: e.bound for op, e in rows}
    assert bounds["h = silu(gate) * up"] == "memory"
    assert all(b == "compute" for n, b in bounds.items() if "@" in n)
    assert lo == pytest.approx(1347e-6, rel=0.01)
    assert hi == pytest.approx(1578e-6, rel=0.01)
    assert lo <= hi


@pytest.mark.parametrize("script", ["critical_batch.py", "mlp_estimate.py"])
def test_solution_cpu_smoke(script):
    r = subprocess.run([sys.executable, str(SOL / script), "--cpu-smoke"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "cpu-smoke OK" in r.stdout

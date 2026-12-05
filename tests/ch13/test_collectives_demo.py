"""Tests for code/ch13_collectives/collectives_demo.py (CPU, gloo)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch13_collectives" / "collectives_demo.py"


def _load():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("ch13_collectives_demo", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


demo = _load()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_expected_outputs_are_consistent_with_inputs(world):
    # Recompute every collective from the inputs in plain Python.
    ins = [demo.collective_inputs(r, world) for r in range(world)]
    for r in range(world):
        want = demo.expected_outputs(r, world)
        assert want["all_gather"] == [float(x["all_gather"][0]) for x in ins]
        assert want["reduce_scatter"] == [float(sum(x["reduce_scatter"][r] for x in ins))]
        assert want["all_reduce"] == [float(sum(x["all_reduce"][0] for x in ins))]
        assert want["all_to_all"] == [float(x["all_to_all"][r]) for x in ins]


def test_cpu_smoke_runs_and_reports_every_collective():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True,
                          text=True, timeout=300, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    assert "cpu-smoke: OK" in out
    for kind in ("all_gather", "reduce_scatter", "all_reduce", "all_to_all"):
        assert kind in out
    assert "WRONG" not in out
    assert "rank 3: in [30, 31, 32, 33]       out [3, 13, 23, 33]" in out
    assert "rank 0's tp group: ranks [0, 1]" in out
    assert "rank 0's dp group: ranks [0, 2]" in out
    assert "reduce_scatter_tensor x1" in out and "all_reduce x1" in out


def test_tpu_path_without_torchtpu_exits_2(capsys):
    if demo._tpu_present():
        pytest.skip("TorchTPU is installed")
    assert demo.main([]) == 2
    assert "--cpu-smoke" in capsys.readouterr().out

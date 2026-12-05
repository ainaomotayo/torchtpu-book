"""Tests for code/ch03_stack/port_example (CPU only)."""
from __future__ import annotations

import difflib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PORT = ROOT / "code" / "ch03_stack" / "port_example"
BEFORE = PORT / "before_cuda.py"
AFTER = PORT / "after_tpu.py"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"ch03_port_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_after_runs_on_cpu_fallback_and_learns():
    r = subprocess.run([sys.executable, str(AFTER), "--steps", "30"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CPU FALLBACK" in r.stdout
    assert "loss decreased" in r.stdout


def test_after_accepts_cpu_smoke_flag():
    r = subprocess.run([sys.executable, str(AFTER), "--cpu-smoke", "--steps", "30"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "loss decreased" in r.stdout


def test_after_forced_cpu():
    after = _load(AFTER)
    assert after.pick_device(force_cpu=True).type == "cpu"


def test_before_without_cuda_says_it_needs_a_gpu():
    import torch

    if torch.cuda.is_available():
        pytest.skip("a CUDA GPU is present; the message path is not taken")
    r = subprocess.run([sys.executable, str(BEFORE), "--steps", "2"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0
    assert "needs an NVIDIA GPU" in r.stdout


def test_model_and_data_are_identical():
    before, after = _load(BEFORE), _load(AFTER)
    assert (before.DIM, before.HIDDEN, before.BATCH) == (after.DIM, after.HIDDEN, after.BATCH)
    import inspect

    for name in ("build_model", "make_batch"):
        assert inspect.getsource(getattr(before, name)) == inspect.getsource(getattr(after, name))


def _code_without_module_docstring(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    first = next(i for i, l in enumerate(lines) if l.startswith('"""'))
    last = next(i for i in range(first, len(lines)) if lines[i].rstrip().endswith('"""') and
                (i > first or lines[i].count('"""') == 2))
    return lines[:first] + lines[last + 1:]


def _changed_code_lines():
    a = _code_without_module_docstring(BEFORE)
    b = _code_without_module_docstring(AFTER)
    return [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]


def test_after_has_no_cuda_calls():
    src = AFTER.read_text()
    assert "torch.cuda" not in src
    assert '"cuda"' not in src


def test_port_changes_only_device_backend_and_precision_lines():
    # Every added code line in the port must be about device choice, the compile backend, seeding,
    # precision, autocast, synchronization or memory telemetry: the CUDA-specific surface of the script.
    allowed = re.compile(
        r"pick_device|current_accelerator|is_available|force_cpu|torch\.device\(\"cpu\"\)|return acc|"
        r"on_tpu|device: |CPU FALLBACK|--cpu-smoke|manual_seed|set_float32_matmul_precision|"
        r"backend=\"tpu\"|autocast|synchronize|max_memory_allocated|get_device_properties|"
        r"if acc is not None|^\s*else:|^\s*$|^\s*def |^\s*\"\"\"")
    added = [l[1:] for l in _changed_code_lines() if l.startswith("+")]
    unexpected = [l for l in added if not allowed.search(l)]
    assert unexpected == []

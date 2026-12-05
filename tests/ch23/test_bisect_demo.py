"""Tests for code/ch23_correctness/bisect_demo.py (CPU only)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch23_correctness" / "bisect_demo.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch23_bisect_demo", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


D = _load()


@pytest.fixture(scope="module")
def res():
    return D.run()


def test_clean_like_with_like_passes_every_layer(res):
    assert res["a_first_clean"] is None
    assert max(res["a_clean_ratio"]) < 1
    # summation-order noise accumulates: the last blocks sit above the first one
    assert max(res["a_clean_ratio"][-4:]) > res["a_clean_ratio"][0]


def test_injected_bug_is_found_at_its_layer(res):
    k = res["bug_layer"]
    assert res["a_first_bug"] == k
    assert all(r > 1 for r in res["a_bug_ratio"][k:])          # persists downstream
    assert all(r < 1 for r in res["a_bug_ratio"][:k])


def test_bisection_needs_few_probes(res):
    assert res["bisect_found"] == res["bug_layer"]
    assert len(res["probes"]) <= 4 < len(res["names"])


def test_bf16_dilution_hides_bug_at_block_level(res):
    tol = D.parity.BF16_VS_FP32_PEAK_TOL
    assert res["b_first_clean"] is None
    assert res["b_first_bug"] is None                           # every block row and the head pass
    assert res["b_bug_peak"][-1] < tol
    assert not res["b_head_allclose"]                           # bf16 default allclose is a false alarm here


def test_module_rows_name_fc1(res):
    assert res["module_first_clean"] is None
    i = res["module_first_bug"]
    assert res["module_names"][i] == f"blocks.{res['bug_layer']}.fc1"
    assert res["module_bug_peak"][i] > D.parity.BF16_VS_FP32_PEAK_TOL


@pytest.mark.parametrize("layer", [0, 3, 11])
def test_other_bug_layers(layer):
    r = D.run(bug_layer=layer)
    assert r["a_first_bug"] == layer and r["bisect_found"] == layer
    assert r["module_names"][r["module_first_bug"]] == f"blocks.{layer}.fc1"


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout


def test_tpu_path_without_tpu_exits_two():
    if D.tpu_available():
        pytest.skip("a TPU is present")
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2

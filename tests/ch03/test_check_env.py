"""Tests for code/ch03_stack/check_env.py (CPU only)."""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch03_stack"


def _load(name: str):
    # `code` is also a stdlib module name, so load by path instead of importing a package.
    spec = importlib.util.spec_from_file_location(f"ch03_{name}", CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ce = _load("check_env")
EXAMPLE = json.loads(ce.EXAMPLE_FIXTURE.read_text())


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(CODE / "check_env.py"), "--cpu-smoke"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "validator accepts the TPU-shaped report and rejects the CPU run" in r.stdout
    for c in ce.CHECKS:
        assert c.name in r.stdout


def test_tpu_path_without_tpu_says_so():
    r = subprocess.run([sys.executable, str(CODE / "check_env.py")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2
    assert "needs a TPU VM" in r.stdout


def test_example_fixture_passes():
    failures, warnings = ce.validate_report(EXAMPLE)
    assert failures == []
    assert warnings == []


def test_example_fixture_is_marked_hand_written():
    assert "not measured" in EXAMPLE["_note"]


def test_cpu_report_is_rejected_for_the_right_reasons():
    rep = ce.collect_report("cpu")
    failures, _ = ce.validate_report(rep)
    kinds = {f.split(":")[0] for f in failures}
    assert {"backend", "placement", "devices"} <= kinds
    assert rep["tensor_device"] == "cpu"


def test_simulated_bf16_error_sits_between_thresholds():
    err = ce.simulate_bf16_pass_error()
    assert ce.DEFAULT_MIN_REL_ERR < err < ce.DEFAULT_MAX_REL_ERR
    # One bf16 rounding of each input: relative error of order 2**-9, so about 1e-3.
    assert 5e-4 < err < 5e-3


@pytest.mark.parametrize("key,value,expected", [
    ("accelerator", "cuda", "backend"),
    ("tensor_device", "cpu", "placement"),
    ("result_device", "cpu", "placement"),
    ("device_count", 0, "devices"),
    ("torch_tpu", None, "versions"),
    ("matmul_rel_err_default", 0.05, "numerics"),
    ("matmul_rel_err_default", float("nan"), "numerics"),
    ("matmul_rel_err_highest", 3e-3, "numerics"),
])
def test_validator_catches_each_failure(key, value, expected):
    rep = copy.deepcopy(EXAMPLE)
    rep[key] = value
    failures, _ = ce.validate_report(rep)
    assert any(f.startswith(expected + ":") for f in failures), failures


def test_too_exact_default_error_warns_but_passes():
    rep = copy.deepcopy(EXAMPLE)
    rep["matmul_rel_err_default"] = 1e-7
    failures, warnings = ce.validate_report(rep)
    assert failures == []
    assert any(w.startswith("numerics:") for w in warnings)


def test_old_torch_warns():
    rep = copy.deepcopy(EXAMPLE)
    rep["torch"] = "2.9.1"
    failures, warnings = ce.validate_report(rep)
    assert failures == []
    assert any(w.startswith("versions:") for w in warnings)


def test_unexpected_dist_backend_warns():
    rep = copy.deepcopy(EXAMPLE)
    rep["dist_backend"] = "gloo"
    _, warnings = ce.validate_report(rep)
    assert any(w.startswith("distributed:") for w in warnings)


def test_missing_keys_fail():
    failures, _ = ce.validate_report({"torch": "2.11.0"})
    assert failures and failures[0].startswith("report is missing keys")


def test_checks_use_only_documented_tpu_apis():
    # Every torch.tpu / torch.accelerator name the script calls must appear in TorchTPU's public API list
    # (torch_tpu/docs/public_apis.md), as captured here.
    documented = {
        "torch.accelerator.is_available", "torch.accelerator.current_accelerator",
        "torch.accelerator.device_count", "torch.accelerator.current_device_index",
        "torch.tpu.get_device_properties", "torch.tpu.eager_mode", "torch.tpu.precision",
        "torch.tpu.Precision.HIGHEST", "torch.tpu.Precision.DEFAULT",
    }
    import re

    src = (CODE / "check_env.py").read_text()
    used = set(re.findall(r"torch\.(?:tpu|accelerator)(?:\.[A-Za-z_]+)+", src))
    attrs = {"torch.tpu.get_device_properties().name"}  # properties read off the returned object
    assert used - documented - attrs == set(), used - documented

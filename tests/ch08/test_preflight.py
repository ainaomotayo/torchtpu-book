"""Tests for code/ch08_install/preflight.py (CPU only)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch08_install"
FIX = CODE / "fixtures"


def _load():
    # `code` is also a stdlib module name, so load by path instead of importing a package.
    spec = importlib.util.spec_from_file_location("ch08_preflight", CODE / "preflight.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pf = _load()
REPORT = json.loads((FIX / "report_v6e_host.json").read_text())


def _run(*args):
    return subprocess.run([sys.executable, str(CODE / "preflight.py"), *args],
                          capture_output=True, text=True, timeout=300)


def test_cpu_smoke_exits_zero():
    r = _run("--cpu-smoke")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "every fixture parsed and classified as expected" in r.stdout


@pytest.mark.parametrize("name,chips", [
    ("ct6e-standard-4t", 4), ("ct6e-standard-8t", 8), ("ct6e-standard-1t", 1),
    ("ct5p-hightpu-4t", 4), ("tpu7x-standard-4t", 4),
    ("v6e-16", 16), ("v5litepod-4", 4), ("tpu7x-8", 4), ("tpu7x-32", 16), ("v5p-8", 4),
])
def test_chips_from_type(name, chips):
    assert pf.chips_from_type(name) == chips


def test_chips_from_type_rejects_unknown():
    with pytest.raises(ValueError):
        pf.chips_from_type("n2-standard-8")


@pytest.mark.parametrize("value,size", [("2,2,1,2", 8), ("4,4,4,2", 128), ("2x2x1", 4), ('"1,1,1,1"', 1)])
def test_topology_size(value, size):
    assert pf.topology_size(value) == size


def test_topology_rejects_garbage():
    with pytest.raises(ValueError):
        pf.parse_topology("")
    with pytest.raises(ValueError):
        pf.parse_topology("2,two,1")


def test_simple_pytorch_expected_output_passes():
    parsed = pf.parse_simple_pytorch((FIX / "simple_pytorch_expected.txt").read_text())
    assert parsed["primary"] == "tpu:0"
    assert pf.check_simple_pytorch(parsed) == []


def test_simple_pytorch_accepts_plain_tpu_and_rejects_cpu_fallback():
    text = (FIX / "simple_pytorch_expected.txt").read_text()
    assert pf.check_simple_pytorch(pf.parse_simple_pytorch(text.replace("Primary device: tpu:0",
                                                                         "Primary device: tpu"))) == []
    bad = pf.check_simple_pytorch(pf.parse_simple_pytorch(text.replace("tpu_tensor is on: tpu:0",
                                                                        "tpu_tensor is on: cpu")))
    assert any("tpu_tensor" in f for f in bad)
    assert pf.check_simple_pytorch(pf.parse_simple_pytorch("")) != []


def test_launch_env_singlehost():
    env = pf.parse_launch_env((FIX / "launch_env_singlehost_v7x.txt").read_text())
    assert env["TORCH_TPU_TOPOLOGY"] == "2,2,1,2" and env["WORLD_SIZE"] == "8" and env["NODE_RANK"] == "0"
    assert pf.check_launch_env(env) == ([], [])


def test_launch_env_multihost():
    env = pf.parse_launch_env((FIX / "launch_env_multihost_v7x_rank1.txt").read_text())
    assert env["NNODES"] == "2" and env["MASTER_ADDR"] == "host-0"
    assert pf.check_launch_env(env) == ([], [])


def test_launch_env_bad_world_size():
    env = pf.parse_launch_env((FIX / "launch_env_bad_world_size.txt").read_text())
    fails, _ = pf.check_launch_env(env)
    assert any("16 slice builder addresses" in f for f in fails)


def test_launch_env_node_rank_out_of_range_and_missing_keys():
    env = pf.parse_launch_env((FIX / "launch_env_multihost_v7x_rank1.txt").read_text())
    env["NODE_RANK"] = "2"
    fails, _ = pf.check_launch_env(env)
    assert any("outside 0..1" in f for f in fails)
    fails, _ = pf.check_launch_env({"WORLD_SIZE": "8"})
    assert fails and "missing" in fails[0]


def test_report_fixture_passes_with_matching_chips_only():
    assert pf.validate_report(REPORT, chips=4) == ([], [])
    fails, _ = pf.validate_report(REPORT, chips=8)
    assert any(f.startswith("devices:") for f in fails)


@pytest.mark.parametrize("patch,prefix", [
    ({"python": "3.10.12"}, "python:"),
    ({"torch": "2.10.0"}, "torch:"),
    ({"torch_tpu": None}, "torch_tpu:"),
    ({"autoload": "0"}, "autoload:"),
    ({"vfio_entries": []}, "vfio:"),
    ({"accelerator": "cpu"}, "accelerator:"),
    ({"checksum": float("nan")}, "compute:"),
])
def test_report_failures(patch, prefix):
    rep = {**REPORT, **patch}
    fails, _ = pf.validate_report(rep, chips=4)
    assert any(f.startswith(prefix) for f in fails), fails


def test_cuda_build_warns():
    _, warns = pf.validate_report({**REPORT, "cuda": "12.8"}, chips=4)
    assert any(w.startswith("cpu_build:") for w in warns)


def test_summary_line_round_trip():
    line = pf.summary_line(REPORT, "PASS")
    parsed = pf.parse_summary_line(line)
    assert parsed["name"] == "TPU v6e" and parsed["devices"] == "4" and parsed["status"] == "PASS"
    assert pf.parse_summary_line("some other line") is None


def test_aggregate_fixtures():
    assert pf.aggregate(pf.summaries_from_logs(FIX / "workers_ok"), expect_hosts=4) == []
    fails = pf.aggregate(pf.summaries_from_logs(FIX / "workers_bad"), expect_hosts=4)
    assert any("worker 2" in f for f in fails)
    assert any("torch_tpu" in f for f in fails)
    assert pf.aggregate(pf.summaries_from_logs(FIX / "workers_ok"), expect_hosts=8) != []


def test_aggregate_missing_line(tmp_path):
    (tmp_path / "0.log").write_text((FIX / "workers_ok" / "0.log").read_text())
    (tmp_path / "1.log").write_text("ssh: connect to host failed\n")
    fails = pf.aggregate(pf.summaries_from_logs(tmp_path), expect_hosts=2)
    assert any("no PREFLIGHT line" in f for f in fails)


def test_tpu_path_without_tpu_fails_cleanly():
    r = _run("--chips", "4")
    if "accelerator      tpu" in r.stdout:
        pytest.skip("a TPU is present")
    assert r.returncode == 1
    assert "PREFLIGHT " in r.stdout and "status=FAIL" in r.stdout


def test_cli_aggregate():
    r = _run("--aggregate", str(FIX / "workers_bad"), "--expect-hosts", "4")
    assert r.returncode == 1 and "verdict: FAIL" in r.stdout

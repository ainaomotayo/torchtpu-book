"""Tests for code/ch09_porting/port_model.py, moe_tp.py and diffusers_tp.py (CPU only)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch09_porting"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"ch09_{name}", CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pm = _load("port_model")
mt = _load("moe_tp")
dt = _load("diffusers_tp")


def _run(script: str, *args):
    return subprocess.run([sys.executable, str(CODE / script), *args], capture_output=True, text=True,
                          timeout=300)


# ---------------------------------------------------------------- port_model
def test_port_model_cpu_smoke(tmp_path):
    out = tmp_path / "r.json"
    r = _run("port_model.py", "--cpu-smoke", "--json", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CPU FALLBACK" in r.stdout and "PORT CHECK: PASS" in r.stdout
    rep = json.loads(out.read_text())
    assert rep["checks"]["parity"] and rep["checks"]["parity_rejects_bug"]
    assert rep["checks"]["no_recompiles_after_warmup"] and rep["checks"]["step_time"] is None
    assert rep["parity"]["tensors_compared"] == 12          # output, input grad, 10 parameter grads


def test_parity_passes_for_identical_and_fails_for_broken():
    torch.manual_seed(0)
    m = pm.TinyBlock(64, 4)
    x = torch.randn(2, 8, 64)
    good = pm.parity(m, (x,), torch.device("cpu"))
    assert good.passed and good.max_abs_diff == 0.0
    bad = pm.parity(m, (x,), torch.device("cpu"), candidate=pm.broken_copy(m, 1.01))
    assert not bad.passed and bad.max_abs_diff > 0 and bad.message


def test_parity_without_grads_compares_only_outputs():
    m = pm.TinyBlock(64, 4)
    r = pm.parity(m, (torch.randn(1, 4, 64),), torch.device("cpu"), check_grads=False)
    assert r.passed and r.tensors_compared == 1


def test_fixed_shapes_compile_once_and_pass_fail_on_recompile():
    batches = pm.make_batches(6, 2, 16, 64)
    rep = pm.run_steps(torch.device("cpu"), batches, compiled=True, warmup=2, hidden=64)
    assert rep.compiles_at_warmup == rep.compiles_after_warmup == 1
    assert rep.recompile_error == ""


def test_shape_change_after_warmup_is_caught():
    batches = pm.make_batches(3, 2, 16, 64) + pm.make_batches(2, 2, 24, 64)   # new sequence length
    rep = pm.run_steps(torch.device("cpu"), batches, compiled=True, warmup=2, hidden=64)
    assert rep.recompile_error, "fail_on_recompile should have raised"
    rep2 = pm.run_steps(torch.device("cpu"), batches, compiled=True, warmup=2, hidden=64,
                        fail_on_recompile=False)
    assert rep2.compiles_after_warmup > rep2.compiles_at_warmup


def test_eager_run_has_no_compile_counts():
    rep = pm.run_steps(torch.device("cpu"), pm.make_batches(4, 2, 8, 64), compiled=False, warmup=1,
                       hidden=64)
    assert rep.compiles_at_warmup is None and rep.warm_step_ms > 0


def test_pick_device_is_cpu_without_tpu():
    assert pm.pick_device(force_cpu=True).type == "cpu"
    if not pm.tpu_available():
        assert pm.pick_device().type == "cpu"


# ---------------------------------------------------------------- moe_tp
def test_moe_tp_cpu_smoke():
    r = _run("moe_tp.py", "--cpu-smoke")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "batch 64: gather path  4.83 GB, grouped 1.19 GB (4.1x)" in r.stdout
    assert "1 graph(s)" in r.stdout


@pytest.mark.parametrize("sizes", [[3, 0, 5, 2], [0, 0, 10, 0], [1, 1, 1, 1]])
def test_ragged_dot_matches_loop(sizes):
    torch.manual_seed(0)
    m = 12
    lhs = torch.randn(m, 16, dtype=torch.float64)
    rhs = torch.randn(len(sizes), 24, 16, dtype=torch.float64)
    gs = torch.tensor(sizes)
    got = mt.ragged_dot_reference(lhs, rhs, gs)
    torch.testing.assert_close(got, mt.ragged_dot_loop(lhs, rhs, gs))
    assert torch.all(got[int(gs.sum()):] == 0)


def test_one_graph_for_every_routing():
    assert mt.compiled_graphs_for_routings(5) == 1


def test_moe_weight_bytes_model():
    one = mt.moe_decode_weight_bytes(1, 8, 128, 2048, 768)
    assert one["ratio"] == pytest.approx(1.0) and one["pairs"] == 8
    r = mt.moe_decode_weight_bytes(64, 8, 128, 2048, 768)
    assert r["gathered_bytes"] / 1e9 == pytest.approx(4.83, abs=0.01)
    assert r["grouped_bytes"] / 1e9 == pytest.approx(1.19, abs=0.01)
    assert r["expected_active_experts"] < 128


def test_tensor_parallel_parity_and_divisibility():
    for p in (1, 2, 4, 8):
        assert mt.tensor_parallel_linear_parity(tp_degree=p)["max_abs_diff"] < 1e-9
    with pytest.raises(ValueError):
        mt.tensor_parallel_linear_parity(inter=250, tp_degree=4)
    assert mt.heads_divisible(32, 4) and not mt.heads_divisible(32, 3)


# ---------------------------------------------------------------- diffusers_tp
def test_diffusers_cpu_smoke_and_rules():
    r = _run("diffusers_tp.py", "--cpu-smoke")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "32 heads, TP=3: TP degree 3 does not divide 32" in r.stdout
    assert dt.check_tp_plan(32, 4) == [] and dt.check_tp_plan(24, 5)


def test_diffusers_tp_refuses_without_tpu():
    if dt.tpu_available():
        pytest.skip("a TPU is present")
    with pytest.raises(RuntimeError, match="TPU"):
        dt.build_tp_pipeline("Qwen/Qwen-Image-2.1", "QwenImage21Transformer2DModel")
    assert _run("diffusers_tp.py", "--model", "x/y", "--one-chip").returncode == 1

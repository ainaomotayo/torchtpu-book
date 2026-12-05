"""Tests for code/ch04_execution/modes.py (CPU only)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch04_execution" / "modes.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch04_modes", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


modes = _load()


@pytest.fixture(scope="module")
def model_and_input():
    return modes.build_model(modes.CPU_CONFIG), modes.make_input(modes.CPU_CONFIG)


def test_cpu_smoke_exits_zero_and_reports_identical():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CPU SMOKE" in r.stdout
    assert "DIFFERENT" not in r.stdout
    assert r.stdout.count("identical") == 3
    assert "CPU smoke passed." in r.stdout


def test_without_tpu_says_it_needs_one():
    if modes.tpu_available():
        pytest.skip("a TPU is present")
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2
    assert "needs a TPU" in r.stdout
    assert "--cpu-smoke" in r.stdout


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_gate_rewrite_is_identical_on_both_branches(sign):
    y = sign * (torch.rand(4, 8, 16) + 0.1)
    a, b = modes.gate_with_host_sync(y), modes.gate_sync_free(y)
    assert torch.equal(a, b)
    expected = y * 0.5 if sign > 0 else y
    assert torch.equal(b, expected)


def test_full_step_rewrite_is_identical(model_and_input):
    model, x = model_and_input
    with torch.no_grad():
        for inp in (x, -x, x * 3):
            assert torch.equal(modes.step_with_host_sync(model, inp), modes.step_sync_free(model, inp))


def test_host_sync_splits_the_dynamo_graph(model_and_input):
    model, x = model_and_input
    assert modes.count_graphs(modes.step_sync_free, model, [x]) == 1
    assert modes.count_graphs(modes.step_with_host_sync, model, [x]) > 1
    assert modes.fullgraph_rejects(modes.step_with_host_sync, model, x) is not None
    assert modes.fullgraph_rejects(modes.step_sync_free, model, x) is None


def test_new_shapes_recompile_and_same_shape_does_not(model_and_input):
    model, x = model_and_input
    cfg = modes.CPU_CONFIG
    shapes = [torch.randn(b, cfg.seq, cfg.dim) for b in (1, 2, 3)]
    assert modes.count_graphs(modes.step_sync_free, model, shapes) == 3
    assert modes.count_graphs(modes.step_sync_free, model, [x, x + 1, x * 2]) == 1


def test_mode_table_matches_the_docs():
    m = modes.MODES
    assert m["strict"].env == {} and m["strict"].enum == "DEFER_NEVER" and m["strict"].xla_level == "-O1"
    assert m["defer_and_fuse"].env == {"TORCH_TPU_DEFER_AND_FUSE": "1"}
    assert m["defer_and_fuse"].enum == "DEFER_AND_FUSE" and m["defer_and_fuse"].xla_level == "-O2"
    assert m["debug"].env == {"TORCH_TPU_LAUNCH_BLOCKING": "1"}
    assert m["debug"].enum == "DEFER_NEVER_AND_LAUNCH_BLOCKING"
    assert m["compiled"].compiled and m["compiled"].xla_level == "-O2"
    assert "debug" not in modes.DEFAULT_MODES


def test_mode_env_clears_the_other_variable_and_adds_the_dump(tmp_path):
    base = {"PATH": "/bin", "TORCH_TPU_LAUNCH_BLOCKING": "1", "TORCH_TPU_DEFER_AND_FUSE": "1"}
    strict = modes.mode_env("strict", base)
    assert "TORCH_TPU_LAUNCH_BLOCKING" not in strict and "TORCH_TPU_DEFER_AND_FUSE" not in strict
    fuse = modes.mode_env("defer_and_fuse", base, dump_dir=tmp_path)
    assert fuse["TORCH_TPU_DEFER_AND_FUSE"] == "1" and "TORCH_TPU_LAUNCH_BLOCKING" not in fuse
    assert fuse["XLA_FLAGS"] == f"--xla_dump_hlo_as_text --xla_dump_to={tmp_path}"
    assert fuse["PATH"] == "/bin"
    assert base["TORCH_TPU_LAUNCH_BLOCKING"] == "1"   # caller's dict untouched


def test_count_dumped_modules(tmp_path):
    assert modes.count_dumped_modules(tmp_path / "missing") == 0
    for name in ("module_0001.jit_a.after_optimizations.txt", "module_0002.jit_b.after_optimizations.txt",
                 "module_0001.jit_a.before_optimizations.txt", "module_0001.flagfile"):
        (tmp_path / name).write_text("")
    assert modes.count_dumped_modules(tmp_path) == 2


def test_parity_helpers():
    ref = torch.ones(4, 4)
    assert modes.parity_ok(ref + 1e-3, ref)
    assert not modes.parity_ok(ref + 0.5, ref)
    assert modes.max_abs_diff(ref + 0.25, ref) == pytest.approx(0.25)


def test_timed_on_cpu_returns_last_output():
    calls = []

    def fn():
        calls.append(1)
        return torch.full((2,), float(len(calls)))

    first, steady, out = modes.timed(fn, torch.device("cpu"), warmup=3, steps=5)
    assert len(calls) == 1 + 2 + 5
    assert first >= 0 and steady >= 0
    assert out[0].item() == len(calls)


def test_tpu_reporting_path_with_a_stubbed_runner(tmp_path, monkeypatch, capsys):
    """run_all / parity_report / print_table without a TPU: run_variant is replaced by a stub."""
    def fake_run_variant(mode, variant, out_dir, switch_in_process=False, **_):
        out = torch.ones(2, 3) * (1.0 if mode != "defer_and_fuse" else 1.001)
        torch.save(out, out_dir / f"{mode}_{variant}.pt")
        return {"mode": mode, "variant": variant, "eager_mode": "x", "eager_mode_ok": True,
                "first_ms": 10.0, "steady_ms": 1.0, "dynamo_graphs": 3 if variant == "host_sync" else 1}

    monkeypatch.setattr(modes, "run_variant", fake_run_variant)
    rows = modes.run_all(["strict", "defer_and_fuse", "compiled"], tmp_path, in_process=True)
    assert [(r["mode"], r["variant"]) for r in rows] == [
        (m, v) for m in ("strict", "defer_and_fuse", "compiled") for v in ("host_sync", "sync_free")]
    lines, ok = modes.parity_report(rows, tmp_path)
    assert ok and len(lines) == 6 and "strict_sync_free" in lines[0]
    modes.print_table(rows)
    out = capsys.readouterr().out
    assert "XLA modules" in out and "n/a" in out

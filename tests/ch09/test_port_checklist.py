"""Tests for code/ch09_porting/port_checklist.py (pure Python, no torch needed by the scanner)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch09_porting"


def _load():
    spec = importlib.util.spec_from_file_location("ch09_port_checklist", CODE / "port_checklist.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pc = _load()


def scan(src: str):
    return pc.scan_source(textwrap.dedent(src), "t.py")


def rules(src: str) -> list[str]:
    return [f.rule for f in scan(src)]


def _run(*args):
    return subprocess.run([sys.executable, str(CODE / "port_checklist.py"), *args],
                          capture_output=True, text=True, timeout=120)


# ---------------------------------------------------------------- CLI and fixtures
def test_cpu_smoke_exits_zero_and_hits_every_rule():
    r = _run("--cpu-smoke")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout
    assert "rules hit: 13 of 13" in r.stdout


def test_before_fixture_hits_every_rule_and_after_is_clean():
    before, errs = pc.scan_paths([CODE / "fixtures" / "before_port.py"])
    after, errs2 = pc.scan_paths([CODE / "fixtures" / "after_port.py"])
    assert not errs and not errs2
    assert {f.rule for f in before} == pc.SMOKE_EXPECT["before_port.py"]
    assert pc.summarize(after) == {"error": 0, "warn": 0, "info": 1}


def test_scanner_does_not_import_torch():
    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys, importlib.util\n"
         f"spec = importlib.util.spec_from_file_location('pc', {str(CODE / 'port_checklist.py')!r})\n"
         "m = importlib.util.module_from_spec(spec); sys.modules['pc'] = m\n"
         "spec.loader.exec_module(m)\n"
         f"m.scan_paths([{str(CODE / 'fixtures')!r}])\n"
         "print('torch' in sys.modules)"],
        capture_output=True, text=True, timeout=120)
    assert probe.stdout.strip() == "False", probe.stderr


def test_ch03_port_example_before_has_errors_after_has_none():
    before, _ = pc.scan_paths([ROOT / "code" / "ch03_stack" / "port_example" / "before_cuda.py"])
    after, _ = pc.scan_paths([ROOT / "code" / "ch03_stack" / "port_example" / "after_tpu.py"])
    assert pc.summarize(before)["error"] >= 5
    assert {"torch-cuda-api", "cuda-device", "compile-backend"} <= {f.rule for f in before}
    assert pc.summarize(after)["error"] == 0 and pc.summarize(after)["warn"] == 0


def test_exit_codes_and_json(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import torch\nx = torch.zeros(3).cuda()\n")
    warn_only = tmp_path / "warn.py"
    warn_only.write_text("import torch\nf = torch.compile(lambda x: x)\n")
    broken = tmp_path / "broken.py"
    broken.write_text("def f(:\n")
    assert _run(str(bad)).returncode == 1
    assert _run(str(warn_only)).returncode == 0
    assert _run("--strict", str(warn_only)).returncode == 1
    assert _run(str(broken)).returncode == 2
    r = _run("--json", str(bad))
    data = json.loads(r.stdout)
    assert data["summary"]["error"] == 1
    assert data["findings"][0]["rule"] == "cuda-device" and data["findings"][0]["line"] == 2


def test_directory_scan_and_min_severity(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("import torch\ntorch.set_float32_matmul_precision('highest')\n")
    (tmp_path / "pkg" / "b.py").write_text("x = 1\n")
    r = _run(str(tmp_path))
    assert "matmul-precision" in r.stdout and "6x" in r.stdout
    r2 = _run("--min-severity", "warn", str(tmp_path))
    assert "matmul-precision" not in r2.stdout


# ---------------------------------------------------------------- device and API rules
@pytest.mark.parametrize("src", [
    "x.cuda()",
    "model = model.cuda(0)",
    "torch.device('cuda')",
    "torch.device('cuda:1')",
    "x.to('cuda')",
    "torch.randn(3, device='cuda')",
    "with torch.autocast('cuda', dtype=torch.bfloat16): pass",
    "DeviceMesh('cuda', [0, 1])",
])
def test_cuda_device_flagged(src):
    assert "cuda-device" in rules(src)


@pytest.mark.parametrize("src", [
    "torch.device('tpu')",
    "x.to('cpu')",
    "x.to(device)",
    "name = 'cudarc'",
    "torch.device('cuda_like')",
    "print('cuda')",
    "backend = 'cuda'",
])
def test_cuda_device_not_flagged(src):
    assert "cuda-device" not in rules(src)


def test_device_map_cuda_flagged():
    assert rules("AutoModel.from_pretrained(m, device_map='cuda')") == ["cuda-device"]


@pytest.mark.parametrize("call,fix", [
    ("torch.cuda.synchronize()", "torch.accelerator.synchronize()"),
    ("torch.cuda.device_count()", "torch.accelerator.device_count()"),
    ("torch.cuda.set_device(r)", "torch.accelerator.set_device_index(rank)"),
    ("torch.cuda.manual_seed_all(0)", "torch.tpu.manual_seed_all(seed)"),
    ("torch.cuda.max_memory_allocated()", "torch.accelerator.memory.max_memory_allocated()"),
    ("torch.cuda.get_device_name()", "torch.tpu.get_device_properties().name"),
    ("torch.cuda.Event(enable_timing=True)", "torch.tpu.Event(enable_timing=...)"),
])
def test_torch_cuda_api_fixes(call, fix):
    fs = [f for f in scan(call) if f.rule == "torch-cuda-api"]
    assert len(fs) == 1 and fs[0].fix == fix and fs[0].severity == "error"


def test_unknown_torch_cuda_member_gets_generic_fix():
    fs = [f for f in scan("torch.cuda.nvtx.range_push('x')") if f.rule == "torch-cuda-api"]
    assert fs and "torch.accelerator" in fs[0].fix


def test_nccl_and_env_vars():
    assert rules("dist.init_process_group(backend='nccl')") == ["nccl-backend"]
    assert rules("dist.init_process_group('nccl')") == ["nccl-backend"]
    assert rules("dist.init_process_group(backend='tpu_dist')") == []
    fs = scan("os.environ['CUDA_LAUNCH_BLOCKING'] = '1'")
    assert [f.rule for f in fs] == ["cuda-env"] and "TORCH_TPU_LAUNCH_BLOCKING" in fs[0].fix
    assert rules("os.environ['TPU_VISIBLE_DEVICES'] = '0'") == []


# ---------------------------------------------------------------- compile rules
def test_compile_backend_rules():
    assert rules("torch.compile(m)") == ["compile-backend"]
    assert rules("torch.compile(m, backend='inductor')") == ["compile-backend"]
    assert rules("torch.compile(m, backend='tpu')") == []
    assert rules("model.compile()") == ["compile-backend"]
    assert rules("pipe.transformer.compile(backend='tpu', fullgraph=True, dynamic=False)") == []
    assert rules("re.compile('a+')") == []
    assert rules("pattern = regex.compile('a')") == []


def test_compile_backend_variable_is_not_flagged_as_wrong():
    # backend given as a variable: cannot be checked statically, so no finding
    assert rules("torch.compile(m, backend=counter)") == []


def test_dynamic_true_is_an_error():
    fs = scan("torch.compile(m, backend='tpu', dynamic=True)")
    assert [(f.rule, f.severity) for f in fs] == [("compile-dynamic-true", "error")]
    assert rules("torch.compile(m, backend='tpu', dynamic=None)") == []
    assert rules("torch.compile(m, backend='tpu', dynamic=False)") == []


# ---------------------------------------------------------------- host syncs and branches
def test_host_sync_only_inside_loops():
    assert rules("v = loss.item()") == []
    assert rules("""
        for x in data:
            v = loss.item()
    """) == ["host-sync-in-loop"]
    assert rules("""
        while True:
            a = t.cpu()
            b = t.tolist()
            c = t.numpy()
    """) == ["host-sync-in-loop"] * 3


def test_host_sync_in_comprehension():
    assert rules("vals = [t.item() for t in ts]") == ["host-sync-in-loop"]


def test_periodic_sync_is_info():
    fs = scan("""
        for step in range(100):
            if step % 10 == 0:
                print(loss.item())
            other = loss.item()
    """)
    assert [(f.rule, f.severity) for f in fs] == [("host-sync-in-loop", "info"), ("host-sync-in-loop", "warn")]


def test_numpy_module_calls_not_host_syncs():
    assert rules("""
        for x in xs:
            a = np.numpy()
    """) == []


def test_tensor_branch():
    assert rules("if loss.isnan().any(): pass") == ["tensor-branch"]
    assert rules("while err.max() > tol: pass") == ["tensor-branch"]
    assert rules("assert (x.sum() > 0)") == ["tensor-branch"]
    assert rules("y = a if x.mean() > 0 else b") == ["tensor-branch"]
    assert rules("if any(flags): pass") == []           # builtin any, not a tensor method
    assert rules("if max(a, b) > 3: pass") == []
    assert rules("if np.sum(a) > 3: pass") == []
    # only one finding per test expression
    assert rules("if x.sum() > 0 and y.mean() < 1: pass") == ["tensor-branch"]


# ---------------------------------------------------------------- shapes
def test_data_dependent_shapes():
    assert rules("i = torch.nonzero(x)") == ["data-dependent-shape"]
    assert rules("i = x.nonzero()") == ["data-dependent-shape"]
    assert rules("v = torch.masked_select(x, m)") == ["data-dependent-shape"]
    assert rules("v = x[x > 0]") == ["data-dependent-shape"]
    assert rules("v = np.nonzero(a)") == []
    assert rules("v = x[mask]") == []                    # a mask variable: cannot tell statically
    assert rules("v = x[:, 0]") == []


def test_growing_tensor_in_loop():
    assert rules("""
        for t in range(10):
            kv = torch.cat([kv, new], dim=-2)
    """) == ["growing-tensor-in-loop"]
    assert rules("""
        for t in range(10):
            out = torch.cat([a, b])
    """) == []                                           # not self-referential
    assert rules("kv = torch.cat([kv, new])") == []      # not in a loop


# ---------------------------------------------------------------- data loading, precision, layout
def test_dataloader_workers():
    assert rules("DataLoader(ds, num_workers=4)") == ["dataloader-workers"]
    assert rules("DataLoader(ds, num_workers=0)") == []
    assert rules("DataLoader(ds, num_workers=n)") == []
    assert rules("kwargs = {'num_workers': 1, 'pin_memory': True}") == ["dataloader-workers"]
    assert rules("kwargs = {'num_workers': 0}") == []


def test_matmul_precision_info():
    fs = scan("torch.set_float32_matmul_precision('high')")
    assert [(f.rule, f.severity) for f in fs] == [("matmul-precision", "info")] and "3x" in fs[0].message
    assert rules("torch.set_float32_matmul_precision('medium')") == []


def test_rearrange_info():
    fs = scan("q, k, v = rearrange(qkv, 'B L (K H D) -> K B L H D', K=3, H=8)")
    assert [(f.rule, f.severity) for f in fs] == [("rearrange-qkv", "info")]
    assert "unbind" in fs[0].fix


# ---------------------------------------------------------------- suppression and positions
def test_suppression_comment():
    assert rules("x = x.cuda()  # port: ok") == []
    assert rules("x = x.cuda()  # port: ok, GPU-only benchmark") == []
    assert rules("x = x.cuda()  # port ok") == ["cuda-device"]


def test_positions_and_format():
    fs = scan("import torch\n\nx = torch.zeros(2).cuda()\n")
    f = fs[0]
    assert (f.line, f.rule) == (3, "cuda-device") and f.col >= 1
    assert f.format().startswith("t.py:3:")


def test_syntax_error_reported_not_raised(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("def (:\n")
    findings, errors = pc.scan_paths([p])
    assert findings == [] and len(errors) == 1 and "cannot scan" in errors[0]
    assert pc.exit_code(findings, errors) == 2

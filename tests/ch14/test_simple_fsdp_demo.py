"""Tests for code/ch14_fsdp/simple_fsdp_demo.py (CPU, gloo)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch14_fsdp" / "simple_fsdp_demo.py"


def _load():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("simple_fsdp_demo", SCRIPT)  # importable by name in spawned workers
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


demo = _load()


def test_dims_divide_by_supported_world_sizes():
    for world in (2, 4):
        assert all(d % world == 0 for d in demo.DIMS[1:])
        assert demo.GLOBAL_BATCH % world == 0


def test_world1_sharded_equals_dense():
    a = demo.train(demo.build_sharded(), steps=3)
    b = demo.train(demo.build_dense(), steps=3)
    assert a["losses"] == pytest.approx(b["losses"], abs=1e-6)
    for x, y in zip(a["shards"], b["shards"]):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=0)


def test_uneven_shard_rejected():
    class FakeGroup:  # noqa: D401 - only used through dist.get_world_size / get_rank below
        pass

    w = torch.zeros(6, 4)
    orig_ws, orig_rank = demo.dist.get_world_size, demo.dist.get_rank
    demo.dist.get_world_size = lambda group=None: 4
    demo.dist.get_rank = lambda group=None: 0
    try:
        with pytest.raises(ValueError, match="must divide"):
            demo.ShardedLinear(w, group=FakeGroup())
    finally:
        demo.dist.get_world_size, demo.dist.get_rank = orig_ws, orig_rank


def test_functional_adamw_matches_torch():
    torch.manual_seed(0)
    p = torch.randn(5, 3)
    ref = p.clone().requires_grad_(True)
    opt = torch.optim.AdamW([ref], lr=demo.LR, betas=demo.BETAS, weight_decay=demo.WD, foreach=False)
    params, m, v, step = {"w": p.clone()}, {"w": torch.zeros_like(p)}, {"w": torch.zeros_like(p)}, torch.zeros(())
    for _ in range(4):
        g = torch.randn(5, 3)
        ref.grad = g.clone()
        opt.step()
        params, m, v, step = demo.functional_adamw(params, {"w": g}, m, v, step)
    torch.testing.assert_close(params["w"], ref.detach(), atol=1e-6, rtol=1e-6)


def test_whole_step_trace_matches_eager():
    ws = demo.whole_step_check(steps=3)
    assert ws["traced_losses"] == pytest.approx(ws["eager_losses"], abs=1e-6)
    assert ws["max_weight_diff"] < 1e-6
    assert ws["sqrt"] == ws["n_params"] + 1


@pytest.mark.parametrize("world", [2, 4])
def test_sharded_gloo_parity(world):
    ref = demo.train(demo.build_sharded())
    res = demo.run_sharded_cpu(world)
    assert res[0]["losses"] == pytest.approx(ref["losses"], abs=demo.FP32_ATOL)
    for i in range(len(demo.DIMS) - 1):
        full = torch.cat([r["shards"][i] for r in res])
        torch.testing.assert_close(full, ref["shards"][i], atol=demo.FP32_ATOL, rtol=0)
    layers = len(demo.DIMS) - 1
    assert res[0]["counts"][-1] == {"all_gather": 2 * layers, "reduce_scatter": layers}
    assert all(r["state_bytes"] * world == ref["state_bytes"] for r in res)


def test_cpu_smoke_cli():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True,
                          timeout=300, cwd=ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "cpu-smoke: OK" in proc.stdout
    assert "FAILED" not in proc.stdout
    assert "6 all-gathers and 3 reduce-scatters" in proc.stdout


def test_tpu_path_without_torchtpu_exits_2(capsys):
    if demo._tpu_present():
        pytest.skip("TorchTPU is installed")
    assert demo.main([]) == 2
    assert "--cpu-smoke" in capsys.readouterr().out

"""Tests for code/ch15_rl/grpo_loop.py (CPU; the Ray test runs only if Ray is installed)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch15_rl" / "grpo_loop.py"


def _load():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("grpo_loop", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gl = _load()


def test_reward_rises_on_the_toy_task():
    loop = gl.GrpoLoop(gl.GrpoConfig(iterations=40))
    hist = loop.run()
    first, last = gl.reward_gain(hist)
    assert first == pytest.approx(0.069, abs=0.02)  # a random policy scores about 1/19
    assert last - first >= 0.1
    assert gl.check_versions(hist, loop.syncs, 1) == []
    assert all(h["sync_ok"] for h in hist)
    assert [h["rollout_version"] for h in hist] == list(range(40))


def test_sync_every_bounds_staleness():
    loop = gl.GrpoLoop(gl.GrpoConfig(iterations=12, sync_every=4))
    hist = loop.run()
    assert [h["staleness"] for h in hist] == [0, 1, 2, 3] * 3
    assert [h["rollout_version"] for h in hist] == [0] * 4 + [4] * 4 + [8] * 4
    assert gl.check_versions(hist, loop.syncs, 4) == []
    assert len(loop.syncs) == 4  # version 0, then after updates 4, 8, 12


def test_version_check_catches_a_skipped_sync_and_a_corrupted_copy():
    loop = gl.GrpoLoop(gl.GrpoConfig(iterations=4))
    hist = loop.run()
    hist[2] = dict(hist[2], rollout_version=1, staleness=1)  # the rollout kept old weights
    syncs = [dict(s) for s in loop.syncs]
    syncs[1]["rollout_fp"] = "0" * 16                     # same version number, different bytes
    problems = gl.check_versions(hist, syncs, 1)
    assert any("iter 2" in p for p in problems)
    assert any("fingerprint" in p for p in problems)


def test_fingerprint_sees_one_changed_value():
    p = gl.ToyPolicy(seed=0)
    s = {k: v.clone() for k, v in p.state_dict().items()}
    fp = gl.weights_fingerprint(s)
    assert fp == gl.weights_fingerprint({k: v.clone() for k, v in s.items()})
    s["mlp.2.bias"][0] += 1e-7
    assert gl.weights_fingerprint(s) != fp


def test_loss_is_clipped_like_torchtitan():
    lp = torch.tensor([[0.0, -5.0]])
    old = torch.tensor([[-1.0, 0.0]])
    a = torch.tensor([[1.0, -1.0]])
    m = torch.ones_like(lp)
    # ratio e^1 = 2.72 clipped to 1.2 for a positive advantage; ratio e^-5 = 0.0067 kept for a negative one
    expect = (-(1.2 * 1.0) + -min(torch.exp(torch.tensor(-5.0)).item() * -1.0, 0.8 * -1.0)) / 2
    assert gl.grpo_policy_loss(lp, old, a, m).item() == pytest.approx(expect, rel=1e-6)


def test_time_split_fractions_add_up():
    loop = gl.GrpoLoop(gl.GrpoConfig(iterations=5))
    split = gl.time_split(loop.run())
    assert sum(split[k] for k in ("rollout", "update", "sync", "driver")) == pytest.approx(1.0, abs=1e-6)


def test_cpu_smoke_exits_zero():
    out = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "cpu-smoke: OK" in out.stdout
    assert ("skip: Ray is not installed" in out.stdout) or ("Ray actors" in out.stdout)


def test_tpu_mode_without_ray_or_tpu_exits_2():
    if gl.ray_available() and gl.tpu_available():
        pytest.skip("a TPU and Ray are present")
    out = subprocess.run([sys.executable, str(SCRIPT), "--tpu"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 2


def test_ray_actors_match_in_process_versions():
    ray = pytest.importorskip("ray")
    try:
        loop = gl.GrpoLoop(gl.GrpoConfig(iterations=6), use_ray=True)
        info = loop.worker_info()
        assert info["rollout"]["pid"] != info["trainer"]["pid"]
        hist = loop.run()
        assert gl.check_versions(hist, loop.syncs, 1) == []
    finally:
        ray.shutdown()

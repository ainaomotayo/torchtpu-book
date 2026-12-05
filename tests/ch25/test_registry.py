"""Tests for code/ch25_extending/registry.py (CPU only, no vLLM).

They exercise the contract that vLLM-TorchTPU's "TPU patch mechanism" guide states
(https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/tpu_patch_mechanism/) and
its tests/platforms/test_patch_registry.py checks: order, idempotence,
retry on False, retry after an exception, refresh, re-entry, stage validation, plus the book's
unpatch addition.
"""
from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch25_extending" / "registry.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch25_registry", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load()


@pytest.fixture
def cb(monkeypatch):
    """A callback module the registry can import targets from."""
    mod = types.ModuleType("ch25_test_callbacks")
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    return mod


def _t(name: str) -> str:
    return f"ch25_test_callbacks:{name}"


def test_order_and_idempotence_across_stages(cb):
    seen = []
    cb.first = lambda: seen.append("first")
    cb.second = lambda: seen.append("second")
    cb.worker = lambda: seen.append("worker")
    reg = R.PatchRegistry()
    reg.register(R.Patch(_t("first"), R.ACTIVE))
    reg.register(R.Patch(_t("second"), ("platform_activation", "engine_core")))
    reg.register(R.Patch(_t("worker"), ("worker_init",)))
    reg.apply("platform_activation")
    reg.apply("engine_core")
    reg.apply("worker_init")
    reg.apply("worker_init")
    assert seen == ["first", "second", "worker"]


def test_false_defers_and_none_completes(cb):
    calls = []

    def model_patch(model_config=None):
        calls.append(model_config)
        return False if model_config is None or not model_config.enabled else None

    cb.model_patch = model_patch
    reg = R.PatchRegistry()
    p = reg.register(R.Patch(_t("model_patch"), ("platform_activation", "model_load"), model_config=True))
    assert reg.apply("platform_activation", model_config=None) == []
    assert p.target not in reg.applied
    assert reg.apply("model_load", model_config=types.SimpleNamespace(enabled=False)) == []
    ok = types.SimpleNamespace(enabled=True)
    assert reg.apply("model_load", model_config=ok) == [p.target]
    assert reg.apply("model_load", model_config=ok) == []
    assert len(calls) == 3


def test_completion_is_keyed_by_target_not_model(cb):
    """A callback that returns None for a non-matching model is never retried."""
    cb.wrong = lambda model_config=None: None          # the bug: should return False
    reg = R.PatchRegistry()
    p = reg.register(R.Patch(_t("wrong"), ("platform_activation", "model_load"), model_config=True))
    reg.apply("platform_activation", model_config=None)
    assert p.target in reg.applied
    assert reg.apply("model_load", model_config=object()) == []


def test_exception_keeps_completed_and_retries_failing(cb):
    state = {"n": 0}
    cb.first = lambda: None

    def flaky():
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("unavailable")

    cb.flaky = flaky
    cb.last = lambda: None
    reg = R.PatchRegistry()
    for name in ("first", "flaky", "last"):
        reg.register(R.Patch(_t(name), ("worker_init",)))
    with pytest.raises(RuntimeError, match="unavailable"):
        reg.apply("worker_init")
    assert reg.applied == {_t("first")}
    assert reg.apply("worker_init") == [_t("flaky"), _t("last")]
    assert state["n"] == 2


def test_refresh_runs_on_later_eligible_stages(cb):
    calls = []
    cb.install = lambda: calls.append("install")
    cb.refresh = lambda: calls.append("refresh")
    reg = R.PatchRegistry()
    reg.register(R.Patch(_t("install"), R.ENGINE, refresh=_t("refresh")))
    reg.apply("platform_activation")
    reg.apply("engine_core")
    reg.apply("worker_init")
    assert calls == ["install", "refresh", "refresh"]


def test_reentry_into_same_stage_returns_immediately(cb):
    calls = []
    reg = R.PatchRegistry()

    def outer():
        calls.append("outer")
        assert reg.apply("worker_init") == []          # nested: the outer pass owns the stage

    cb.outer = outer
    cb.inner = lambda: calls.append("inner")
    reg.register(R.Patch(_t("outer"), ("worker_init",)))
    reg.register(R.Patch(_t("inner"), ("worker_init",)))
    reg.apply("worker_init")
    assert calls == ["outer", "inner"]


def test_bare_module_target_imports_for_side_effects(cb):
    reg = R.PatchRegistry()
    reg.register(R.Patch("ch25_test_callbacks", ("import",)))
    assert reg.apply("import") == ["ch25_test_callbacks"]


def test_invalid_stage_and_duplicate_target_are_rejected(cb):
    reg = R.PatchRegistry()
    with pytest.raises(ValueError, match="Unknown TPU patch stage"):
        reg.apply("startup")
    with pytest.raises(ValueError, match="Unknown TPU patch stage"):
        reg.register(R.Patch(_t("x"), ("startup",)))
    reg.register(R.Patch(_t("x"), ("import",)))
    with pytest.raises(ValueError, match="duplicate"):
        reg.register(R.Patch(_t("x"), ("worker_init",)))


def test_completion_log_line(cb, caplog):
    cb.a = lambda: None
    reg = R.PatchRegistry()
    reg.register(R.Patch(_t("a"), ("engine_core",)))
    with caplog.at_level(logging.INFO, logger="ch25.patch_registry"):
        reg.apply("engine_core")
    assert "Completed TPU patch callbacks at engine_core: ch25_test_callbacks:a" in caplog.text


def test_swap_and_unpatch_restore_originals(cb):
    cb.Target = type("Target", (), {"f": lambda self: "upstream"})
    reg = R.PatchRegistry()
    cb.install = lambda: reg.swap("ch25_test_callbacks:Target.f", lambda self: "TPU")
    reg.register(R.Patch(_t("install"), ("worker_init",)))
    reg.apply("worker_init")
    assert cb.Target().f() == "TPU"
    assert reg.unpatch() == 1
    assert cb.Target().f() == "upstream"
    assert reg.applied == frozenset()


def test_demo_lifecycle():
    res = R.run_demo()
    steps = res["steps"]
    assert set(steps[0]["behaviour"].values()) == {"upstream"}
    assert steps[2]["behaviour"]["qwen.rms_norm"] == "upstream"     # stale late binding
    assert steps[3]["behaviour"]["qwen.rms_norm"] == "TPU"          # refreshed at engine_core
    assert steps[5]["behaviour"]["LlamaAttention.forward"] == "TPU"
    assert set(steps[-1]["behaviour"].values()) == {"upstream"}


def test_cpu_smoke_runs():
    proc = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().endswith("cpu-smoke: OK")

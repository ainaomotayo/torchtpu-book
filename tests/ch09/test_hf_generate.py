"""Tests for code/ch09_porting/hf_generate.py. Tests that need `transformers` skip without it;
they build tiny random models from a config, so nothing is downloaded."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch09_porting"

spec = importlib.util.spec_from_file_location("ch09_hf_generate", CODE / "hf_generate.py")
hg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = hg
spec.loader.exec_module(hg)

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
needs_transformers = pytest.mark.skipif(not HAS_TRANSFORMERS, reason="transformers not installed")


def test_cpu_smoke_runs_with_or_without_transformers():
    r = subprocess.run([sys.executable, str(CODE / "hf_generate.py"), "--cpu-smoke"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert ("cpu-smoke: OK" in r.stdout) if HAS_TRANSFORMERS else ("cpu-smoke: SKIPPED" in r.stdout)


def test_hub_kernel_refuses_off_tpu():
    if hg.tpu_available():
        pytest.skip("a TPU is present")
    with pytest.raises(RuntimeError, match="TPU"):
        hg.register_hub_ragged_dot_experts()


def test_model_flag_without_tpu_exits_one():
    if hg.tpu_available():
        pytest.skip("a TPU is present")
    assert hg.main(["--model", "Qwen/Qwen3.5-9B"]) == 1


def test_count_rejects_unknown_cache():
    if not HAS_TRANSFORMERS:
        pytest.skip("transformers not installed")
    with pytest.raises(ValueError):
        hg.count_decode_compilations(hg.tiny_llama(), torch.zeros(1, 4, dtype=torch.long), cache="paged")


@needs_transformers
def test_static_and_dynamic_generate_same_tokens():
    model = hg.tiny_llama()
    ids = torch.randint(0, 128, (2, 8), generator=torch.Generator().manual_seed(1))
    assert torch.equal(model.generate(ids, max_new_tokens=10, do_sample=False),
                       hg.generate_static(model, ids, max_new_tokens=10))


@needs_transformers
def test_compile_counts_static_dynamic_bounded():
    model = hg.tiny_llama()
    ids = torch.randint(0, 128, (1, 8), generator=torch.Generator().manual_seed(0))
    ref = model.generate(ids, max_new_tokens=12, do_sample=False)
    static = hg.count_decode_compilations(model, ids, 12, cache="static", dynamic=False)
    growing = hg.count_decode_compilations(model, ids, 12, cache="dynamic", dynamic=False)
    bounded = hg.count_decode_compilations(model, ids, 12, cache="dynamic", dynamic=None)
    assert static["compilations"] == 1
    assert growing["compilations"] == growing["decode_calls"] == 11
    assert bounded["compilations"] == 2
    for r in (static, growing, bounded):
        assert torch.equal(r["sequence"], ref)


@needs_transformers
def test_logits_parity_detects_a_different_model():
    a, b = hg.tiny_llama(0), hg.tiny_llama(0)
    ids = torch.randint(0, 128, (1, 6))
    assert hg.greedy_logits_parity(a, b, ids)["max_abs_logit_diff"] == 0.0
    with torch.no_grad():
        b.lm_head.weight.mul_(1.5)
    assert hg.greedy_logits_parity(a, b, ids)["max_abs_logit_diff"] > 0.0


@needs_transformers
def test_reference_experts_match_eager_and_load_by_name(tmp_path):
    pytest.importorskip("accelerate")
    name = hg.register_reference_experts()
    model = hg.tiny_qwen3_moe()
    ids = torch.randint(0, 128, (2, 10), generator=torch.Generator().manual_seed(0))
    outs = {}
    for impl in ("eager", name):
        model.set_experts_implementation(impl)
        with torch.no_grad():
            outs[impl] = model(ids).logits
    torch.testing.assert_close(outs[name], outs["eager"], atol=1e-5, rtol=1e-5)
    model.save_pretrained(tmp_path)
    loaded, tok = hg.load_causal_lm(str(tmp_path), dtype=torch.float32, device_map="cpu",
                                    experts_implementation=name, load_tokenizer=False)
    assert tok is None and loaded.config._experts_implementation == name

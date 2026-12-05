"""Tests for code/ch11_optimize (CPU only): parity of every rewrite, and the signatures it removes."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch11_optimize"


def _load(name: str):
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    spec = importlib.util.spec_from_file_location(name, CODE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


naive = _load("naive")
optimized = _load("optimized")
compare = _load("compare")

CFG = naive.ModelConfig(hidden=128, heads=2, depth=2)


def _batches(n, seq=16, batch=2, seed=0):
    return compare.make_batches(CFG, n, batch=batch, seq=seq, device=torch.device("cpu"),
                                dtype=torch.float32, seed=seed)


# ---- the rewrites compute the same thing ---------------------------------------------------------

def test_compact_rope_is_bit_identical_to_reference():
    torch.manual_seed(0)
    q, k = torch.randn(2, 16, 2, 64), torch.randn(2, 16, 2, 64)
    pos = torch.arange(16)
    qr, kr = naive.apply_rope_ref(q, k, naive.rope_table_ref(pos, 64))
    qc, kc = optimized.apply_rope_compact(q, k, optimized.rope_table_compact(pos, 64))
    assert torch.equal(qr, qc) and torch.equal(kr, kc)


def test_compact_table_is_half_the_size():
    pos = torch.arange(32)
    ref, compact = naive.rope_table_ref(pos, 64), optimized.rope_table_compact(pos, 64)
    assert ref.shape == (32, 32, 2, 2) and compact.shape == (32, 32, 2)
    assert ref.numel() == 2 * compact.numel()


def test_zero_copy_split_matches_permute_split():
    torch.manual_seed(0)
    qkv = torch.randn(2, 16, 3 * CFG.hidden)
    a = naive.NaiveBlock(CFG).split_qkv(qkv)
    b = optimized.OptimizedBlock(CFG).split_qkv(qkv)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
        assert x.shape == (2, 16, CFG.heads, CFG.head_dim)


def test_naive_and_optimized_share_parameters():
    assert naive.naive_model(CFG).state_dict().keys() == optimized.optimized_model(CFG).state_dict().keys()


def test_switches_fall_back_to_reference_paths():
    blk = optimized.OptimizedBlock(CFG, zero_copy_qkv=False, compact_rope=False)
    assert blk.rope_table(8, torch.device("cpu")).shape == (8, CFG.head_dim // 2, 2, 2)


def test_model_config_validates():
    with pytest.raises(ValueError):
        naive.ModelConfig(hidden=100, heads=3)
    with pytest.raises(ValueError):
        naive.ModelConfig(hidden=6, heads=2)       # head_dim 3 is odd


# ---- the loops ----------------------------------------------------------------------------------

def _fresh(cls_model, state):
    m = cls_model(CFG)
    m.load_state_dict(state)
    return m, torch.optim.SGD(m.parameters(), lr=1e-2)


@pytest.mark.parametrize("log_every", [1, 3, 10])
def test_optimized_loop_reports_the_same_losses(log_every):
    torch.manual_seed(0)
    state = naive.naive_model(CFG).state_dict()
    batches = _batches(7)
    m1, o1 = _fresh(naive.naive_model, state)
    m2, o2 = _fresh(optimized.optimized_model, state)
    l1 = naive.train(m1, o1, batches)
    l2 = optimized.train(m2, o2, batches, log_every=log_every)
    assert len(l2) == 7
    torch.testing.assert_close(torch.tensor(l2), torch.tensor(l1), rtol=1.3e-6, atol=1e-6)


def test_log_every_must_be_positive():
    m = optimized.optimized_model(CFG)
    with pytest.raises(ValueError):
        optimized.train(m, torch.optim.SGD(m.parameters(), lr=0.1), [], log_every=0)


def test_compile_model_needs_a_backend_off_tpu():
    with pytest.raises(ValueError):
        optimized.compile_model(optimized.optimized_model(CFG), torch.device("cpu"))


# ---- the signatures ------------------------------------------------------------------------------

def _counts(rung):
    torch.manual_seed(0)
    state = naive.naive_model(CFG).state_dict()
    b = compare.build(rung, CFG, state, torch.device("cpu"), torch.float32)
    compare.run_loop(b, _batches(2, seed=3))        # warm-up
    return compare.profile_ops(b, _batches(10, seed=4), torch.float32), b


def test_permute_split_copies_in_backward_and_view_split_does_not():
    base, _ = _counts(compare.Rung("n", "", log_every=10))
    fixed, _ = _counts(compare.Rung("z", "", zero_copy_qkv=True, log_every=10))
    assert base.copies == CFG.depth           # one layout copy per block per step
    assert fixed.copies == 0
    # the copy is the gradient of the whole fused projection: B * L * 3 * hidden floats per block
    assert base.copy_bytes == CFG.depth * 2 * 16 * 3 * CFG.hidden * 4


def test_host_reads_per_step():
    every, _ = _counts(compare.Rung("n", "", log_every=1))
    tenth, _ = _counts(compare.Rung("s", "", log_every=10))
    assert every.host_reads == 1.0 and every.item_calls == 1.0
    assert tenth.host_reads == pytest.approx(0.1) and tenth.item_calls == 0


def test_compiled_rung_compiles_once_with_fixed_shapes():
    _, b = _counts(compare.Rung("c", "", log_every=10, compiled=True))
    assert b.backend.compiles == 1


def test_new_shape_is_a_recompile_under_dynamic_false():
    torch._dynamo.reset()
    backend = compare.CountingBackend()
    m = optimized.optimized_model(CFG)
    fwd = optimized.compile_model(m, torch.device("cpu"), backend=backend)
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    optimized.train(fwd, opt, _batches(2, seq=16) + _batches(2, seq=32), log_every=4)
    assert backend.compiles == 2


def test_parity_detects_a_real_difference():
    torch.manual_seed(0)
    m = naive.naive_model(CFG)
    ref = {k: v.detach().clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        m.blocks[0].proj.weight.add_(1e-2)
    p = compare.parity([1.0, 2.0], ref, [1.0, 2.0], m, rtol=1.3e-6, atol=1e-5)
    assert not p.passed and p.param_max_abs == pytest.approx(1e-2, rel=1e-3)


# ---- static checks -------------------------------------------------------------------------------

def test_alignment_report_flags_unaligned_linears():
    assert compare.alignment_report(naive.naive_model(CFG)) == []
    bad = compare.alignment_report(naive.naive_model(naive.ModelConfig(hidden=192, heads=2, depth=1)))
    assert any("qkv" in b and "[576, 192]" in b for b in bad)


def test_precision_note_reports_passes():
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        ok, msg = compare.precision_note()
        assert not ok and "3 bf16 MXU pass" in msg
        torch.set_float32_matmul_precision("medium")
        assert compare.precision_note()[0]
    finally:
        torch.set_float32_matmul_precision(old)


# ---- the script ----------------------------------------------------------------------------------

def test_cpu_smoke_runs_and_passes(tmp_path):
    out = tmp_path / "res.json"
    r = subprocess.run([sys.executable, str(CODE / "compare.py"), "--cpu-smoke", "--json", str(out)],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout
    assert out.exists()


def test_tpu_path_without_tpu_exits_2():
    if compare.tpu_available():
        pytest.skip("a TPU is present")
    assert compare.main([]) == 2

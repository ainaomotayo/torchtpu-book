"""Tests for code/ch23_correctness/parity.py (CPU only)."""
from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch23_correctness" / "parity.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch23_parity", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


P = _load()


# ---- tolerances come from assert_close itself ----------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_default_tolerances_match_assert_close(dtype):
    rtol, atol = P.default_tolerances(dtype)
    ref = torch.ones(4, dtype=dtype)
    # Just inside and well outside the default bound, judged by assert_close with no explicit tolerance.
    inside = (ref.double() * (1 + 0.5 * rtol)).to(dtype)
    outside = (ref.double() * (1 + 4 * rtol) + 4 * atol).to(dtype)
    torch.testing.assert_close(inside, ref)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(outside, ref)
    assert P.parity_report(ref, inside, dtype)["allclose"]
    assert not P.parity_report(ref, outside, dtype)["allclose"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_allclose_agrees_with_assert_close_on_random_data(dtype):
    g = torch.Generator().manual_seed(1)
    for scale in (1e-7, 1e-5, 1e-3, 1e-2, 1e-1):
        ref = torch.randn(200, generator=g).to(dtype)
        out = (ref.double() + scale * torch.randn(200, generator=g, dtype=torch.float64)).to(dtype)
        try:
            torch.testing.assert_close(out, ref)
            want = True
        except AssertionError:
            want = False
        assert P.parity_report(ref, out, dtype)["allclose"] == want


def test_unknown_dtype_raises():
    with pytest.raises(ValueError):
        P.default_tolerances(torch.int32)


# ---- the report ----------------------------------------------------------------------------------

def test_identical_tensors_pass_with_zero_error():
    x = torch.randn(8, 8)
    rep = P.parity_report(x, x.clone(), torch.float32)
    assert rep["allclose"] and rep["max_abs"] == 0 and rep["mismatches"] == 0 and rep["tol_ratio"] == 0
    assert rep["like_with_like"]


def test_worst_index_mismatch_fraction_and_tol_ratio():
    ref = torch.zeros(4, 5)
    out = ref.clone()
    out[2, 3] = 0.5
    out[0, 0] = 2e-5                                   # over atol 1e-5 as well
    rep = P.parity_report(ref, out, torch.float32)
    assert rep["worst_index"] == (2, 3)
    assert rep["mismatches"] == 2 and rep["mismatch_fraction"] == pytest.approx(2 / 20)
    assert rep["tol_ratio"] == pytest.approx(0.5 / 1e-5)
    assert not rep["allclose"]


def test_tol_ratio_at_most_one_iff_allclose():
    g = torch.Generator().manual_seed(2)
    for scale in (1e-8, 1e-6, 1e-5, 1e-4):
        ref = torch.randn(100, generator=g)
        out = ref + scale * torch.randn(100, generator=g)
        rep = P.parity_report(ref, out, torch.float32)
        assert rep["allclose"] == (rep["tol_ratio"] <= 1)


def test_shape_mismatch_is_reported_not_cropped():
    rep = P.parity_report(torch.zeros(4, 4), torch.zeros(4, 3), torch.float32)
    assert not rep["shape_match"] and not rep["allclose"]


def test_nan_on_one_side_fails_on_both_sides_passes():
    ref = torch.tensor([1.0, 2.0, float("nan")])
    assert P.parity_report(ref, ref.clone(), torch.float32)["allclose"]
    out = torch.tensor([1.0, float("nan"), float("nan")])
    rep = P.parity_report(ref, out, torch.float32)
    assert not rep["allclose"] and rep["nonfinite_mismatch"] == 1


def test_bf16_vs_fp32_matmul_fails_allclose_but_not_peak_rel():
    torch.manual_seed(0)
    x, w = torch.randn(64, 256), torch.randn(256, 256) / 16
    rep = P.parity_report(x @ w.T, (x.bfloat16() @ w.bfloat16().T), torch.bfloat16)
    assert not rep["like_with_like"]
    assert not rep["allclose"]                         # the false alarm
    assert rep["peak_rel"] < P.BF16_VS_FP32_PEAK_TOL   # far under the 5% bound


def test_transposed_weight_fails_every_measure():
    torch.manual_seed(0)
    x, w = torch.randn(32, 64), torch.randn(64, 64) / 8
    rep = P.parity_report(F.linear(x, w), F.linear(x, w.T), torch.float32)
    assert not rep["allclose"] and rep["peak_rel"] > 0.5 and rep["rel_l2"] > 0.5


def test_zeroed_gradient_passes_loose_atol_but_fails_rel_l2():
    g = torch.randn(1000) * 1e-3
    for bad in (torch.zeros_like(g), -g):
        rep = P.parity_report(g, bad, torch.float32, rtol=2e-2, atol=8e-2)
        assert rep["allclose"]                         # the elementwise bound tests.md warns about
        assert rep["rel_l2"] > P.GRAD_REL_L2_DEFAULT


def test_reordered_linear_is_the_same_math():
    torch.manual_seed(0)
    x, w, b = torch.randn(16, 100), torch.randn(30, 100), torch.randn(30)
    rep = P.parity_report(F.linear(x, w, b), P.reordered_linear(x, w, b, chunks=3), torch.float32)
    assert rep["allclose"]
    xd, wd, bd = x.double(), w.double(), b.double()
    assert torch.allclose(F.linear(xd, wd, bd), P.reordered_linear(xd, wd, bd), rtol=1e-12, atol=1e-12)


# ---- first divergent layer and bisection ----------------------------------------------------------

def _acts(n=6, bad=None, delta=1e-2):
    torch.manual_seed(3)
    ref = [torch.randn(4, 8) for _ in range(n)]
    out = [r.clone() for r in ref]
    if bad is not None:
        for i in range(bad, n):
            out[i] = out[i] + delta
    return ref, out


def test_first_divergent_layer_none_and_index():
    ref, out = _acts()
    assert P.first_divergent_layer(ref, out, torch.float32) is None
    ref, out = _acts(bad=3)
    assert P.first_divergent_layer(ref, out, torch.float32) == 3


def test_first_divergent_layer_peak_tol_rule():
    ref, out = _acts(bad=2, delta=1e-2)                # about 0.3% of the peak: under 5%
    assert P.first_divergent_layer(ref, out, torch.bfloat16, peak_tol=0.05) is None
    ref, out = _acts(bad=2, delta=1.0)
    assert P.first_divergent_layer(ref, out, torch.bfloat16, peak_tol=0.05) == 2


def test_first_divergent_layer_missing_layer_and_shape():
    ref, out = _acts()
    assert P.first_divergent_layer(ref, out[:4], torch.float32) == 4
    out[1] = out[1][:, :7]
    assert P.first_divergent_layer(ref, out, torch.float32) == 1


@pytest.mark.parametrize("n", [1, 2, 5, 13, 64])
def test_bisect_finds_first_true_in_log_probes(n):
    for first in list(range(n)) + [None]:
        probes = []
        got = P.bisect_layers(lambda i: first is not None and i >= first, n, probes)
        assert got == first
        assert len(probes) <= math.ceil(math.log2(n)) + 1


# ---- loss curves and greedy tokens --------------------------------------------------------------

def test_loss_curve_parity_bounds_step0_tightly():
    ref = [2.0, 1.5, 1.2]
    assert P.loss_curve_parity(ref, [2.0, 1.5001, 1.2001], step0_rtol=1e-6, rtol=1e-3)["passed"]
    rep = P.loss_curve_parity(ref, [2.001, 1.5, 1.2], step0_rtol=1e-6, rtol=1e-3)
    assert rep["failed_steps"] == [0]
    with pytest.raises(ValueError):
        P.loss_curve_parity(ref, ref[:2], step0_rtol=1e-6, rtol=1e-3)


def test_top1_tie_excused_real_flip_not():
    ref = torch.tensor([[5.0, 4.9995, 0.0], [5.0, 1.0, 0.0]])
    tie = torch.tensor([[4.9995, 5.0, 0.0], [5.0, 1.0, 0.0]])
    rep = P.top1_agreement(ref, tie, tie_gap=1e-3)
    assert rep["ties"] == [0] and rep["real_disagreements"] == [] and rep["passed"]
    real = torch.tensor([[5.0, 4.9995, 0.0], [1.0, 5.0, 0.0]])
    rep = P.top1_agreement(ref, real, tie_gap=1e-3)
    assert rep["real_disagreements"] == [1] and not rep["passed"]


def test_tie_gap_has_floor_and_scales_with_noise():
    x = torch.randn(10, 50)
    assert P.tie_gap_from_noise(x, x) == P.MIN_TIE_GAP
    assert P.tie_gap_from_noise(x, x + 0.1) == pytest.approx(2 * 0.1, rel=1e-6)


# ---- scripts ---------------------------------------------------------------------------------------

def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout


def test_tpu_path_without_tpu_exits_two():
    if P.tpu_available():
        pytest.skip("a TPU is present")
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "--cpu-smoke" in r.stdout

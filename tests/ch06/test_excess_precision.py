"""Tests for code/ch06_precision/excess_precision.py (CPU only)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch06_precision" / "excess_precision.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch06_excess_precision", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ep = _load()


# ---- elementwise x * y - bias: exact values ------------------------------------------------------

def test_operands_are_exact_in_bf16():
    assert ep.to_bf16(ep.X) == 1.0 + 2**-6
    assert ep.to_bf16(ep.Y) == 1.0 + 2**-7
    assert ep.to_bf16(ep.BITS_6_7) == 1.0 + 2**-6 + 2**-7


def test_exact_product_has_bit_13():
    assert ep.X * ep.Y == 1.0 + 2**-6 + 2**-7 + 2**-13 == ep.BITS_6_7_13 == 1.0235595703125


def test_residual_rounded_is_exactly_zero():
    assert ep.elementwise_residual(keep_fp32=False) == 0.0


def test_residual_kept_in_fp32_is_exactly_2_pow_minus_13():
    r = ep.elementwise_residual(keep_fp32=True)
    assert r == 2**-13 == 0.0001220703125


def test_bf16_rounding_drops_bit_13():
    assert ep.to_bf16(ep.BITS_6_7_13) == ep.BITS_6_7


# ---- the documentation's matmul check ------------------------------------------------------------

def test_doc_mul_add_rounded_matches_eager_value():
    assert ep.doc_mul_add(keep_fp32=False) == 1.0234375 == ep.BITS_6_7


def test_doc_mul_add_kept_matches_excess_precision_value():
    assert ep.doc_mul_add(keep_fp32=True) == 1.0235595703125 == ep.BITS_6_7_13


def test_doc_mul_add_fn_on_cpu_is_the_eager_value():
    # The plain function on CPU tensors: bf16 matmul output, then * c in float32.
    out = ep.doc_mul_add_fn(*ep.doc_inputs("cpu"))
    assert out.dtype == torch.float32
    assert out[0, 0].item() == ep.BITS_6_7
    assert out[0, 1].item() == 0.0


def test_elementwise_fn_eager_on_cpu_is_zero():
    assert ep.elementwise_fn(*ep.elementwise_inputs("cpu", n=4)).float().tolist() == [0.0] * 4


# ---- bit patterns --------------------------------------------------------------------------------

def test_bit_layout_widths():
    f = ep.float_bits(1.0, torch.float32)
    b = ep.float_bits(1.0, torch.bfloat16)
    assert (len(f.sign), len(f.exponent), len(f.mantissa)) == (1, 8, 23)
    assert (len(b.sign), len(b.exponent), len(b.mantissa)) == (1, 8, 7)
    assert f.exponent == b.exponent == "01111111"


def test_bf16_is_top_half_of_fp32_for_exact_values():
    for v in (ep.X, ep.Y, ep.BITS_6_7, -2.5, 3.0e38, 1.0e-30):
        if ep.to_bf16(v) != v:
            continue
        f, b = ep.float_bits(v, torch.float32), ep.float_bits(v, torch.bfloat16)
        assert f.sign == b.sign and f.exponent == b.exponent
        assert f.mantissa[:7] == b.mantissa and set(f.mantissa[7:]) <= {"0"}


def test_product_mantissa_bits_6_7_13():
    m = ep.float_bits(ep.BITS_6_7_13, torch.float32).mantissa
    assert [i + 1 for i, c in enumerate(m) if c == "1"] == [6, 7, 13]
    assert ep.float_bits(ep.BITS_6_7_13, torch.bfloat16).mantissa == "0000011"


def test_float_bits_rejects_other_dtypes():
    with pytest.raises(ValueError):
        ep.float_bits(1.0, torch.float16)


def test_machine_epsilon_matches_docs():
    # numerical_precision.md: bf16 machine epsilon 2**-7; float32 has 24 significand bits.
    assert torch.finfo(torch.bfloat16).eps == 2**-7
    assert torch.finfo(torch.float32).eps == 2**-23


# ---- multi-pass emulation ------------------------------------------------------------------------

def test_split_is_exact_for_float32():
    a, _ = ep.random_pair(128, seed=3)
    hi, med, lo = ep.split_bf16(a)
    assert hi.dtype == med.dtype == lo.dtype == torch.bfloat16
    assert torch.equal(hi.double() + med.double() + lo.double(), a.double())


def test_pass_terms_match_doc_table():
    assert len(ep.PASS_TERMS[1]) == 1 and len(ep.PASS_TERMS[3]) == 3 and len(ep.PASS_TERMS[6]) == 6
    computed = set(ep.PASS_TERMS[6])
    # The three lowest-order terms (Med x Low, Low x Med, Low x Low) are never computed.
    assert computed.isdisjoint({(1, 2), (2, 1), (2, 2)})
    assert ep.MODE_PASSES == {"medium": 1, "high": 3, "highest": 6}


def test_one_pass_is_bf16_rounded_inputs():
    a, b = ep.random_pair(64, seed=5)
    want = a.to(torch.bfloat16).float() @ b.to(torch.bfloat16).float()
    assert torch.equal(ep.emulate_matmul(a, b, 1), want)


def test_errors_fall_with_passes():
    e = ep.pass_errors(256, seed=0)
    assert e["1-pass"] > e["3-pass"] > e["6-pass"]
    assert 1e-3 < e["1-pass"] < 1e-2          # bf16 input rounding: about 2e-3 (chapter 3)
    assert e["6-pass"] < 1e-6                 # float32 level


def test_emulate_rejects_undocumented_pass_counts():
    a, b = ep.random_pair(8)
    with pytest.raises(ValueError):
        ep.emulate_matmul(a, b, 2)


# ---- tolerances and parity -----------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_default_tolerances_match_assert_close(dtype):
    rtol, atol = ep.default_tolerances(dtype)
    one = torch.ones(1, dtype=dtype)
    inside = torch.tensor([1.0 + 0.5 * (rtol + atol)], dtype=torch.float64).to(dtype)
    outside = torch.tensor([1.0 + 4 * (rtol + atol)], dtype=torch.float64).to(dtype)
    torch.testing.assert_close(inside, one)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(outside, one)


def test_parity_refuses_mixed_dtypes():
    with pytest.raises(ValueError):
        ep.parity(torch.ones(2, dtype=torch.bfloat16), torch.ones(2))


def test_parity_reports_numbers():
    rep = ep.parity(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.5]))
    assert not rep.passed and rep.max_abs == pytest.approx(0.5) and rep.max_rel == pytest.approx(0.2)
    assert "not close" in rep.message


def test_one_pass_fails_default_tolerances_but_fits_the_bound():
    a, b = ep.random_pair(64, seed=1)
    ref = a @ b
    one = ep.emulate_matmul(a, b, 1)
    assert not ep.parity(one, ref).passed
    assert ep.bound_ratio(one, ref, ep.matmul_error_bound(a, b, ep.BF16_UNIT_ROUNDOFF)) <= 1.0
    # The bf16 bound is far too loose to catch a wrong answer only in the low bits, but it does
    # catch a real bug such as a transposed operand.
    bad = ep.emulate_matmul(a.t().contiguous(), b, 1)
    assert ep.bound_ratio(bad, ref, ep.matmul_error_bound(a, b, ep.BF16_UNIT_ROUNDOFF)) > 1.0


def test_six_pass_fits_the_float32_bound():
    a, b = ep.random_pair(256, seed=2)
    ref = a @ b
    six = ep.emulate_matmul(a, b, 6)
    assert ep.bound_ratio(six, ref, ep.matmul_error_bound(a, b, ep.FP32_UNIT_ROUNDOFF)) <= 1.0
    one = ep.emulate_matmul(a, b, 1)
    assert ep.bound_ratio(one, ref, ep.matmul_error_bound(a, b, ep.FP32_UNIT_ROUNDOFF)) > 1.0


# ---- script --------------------------------------------------------------------------------------

def test_cpu_smoke_exits_zero_and_prints_both_results():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke", "--no-compile"],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "-> 0.0\n" in r.stdout
    assert "-> 0.0001220703125" in r.stdout
    assert "1.0234375" in r.stdout and "1.0235595703125" in r.stdout
    assert "CPU smoke: OK" in r.stdout


def test_tpu_path_without_tpu_exits_2():
    if ep.tpu_available():
        pytest.skip("a TPU is present")
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2
    assert "--cpu-smoke" in r.stdout

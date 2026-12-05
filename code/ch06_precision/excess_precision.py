#!/usr/bin/env python3
"""Excess precision, bf16 rounding and multi-pass float32 matmuls, reproduced on the CPU (chapter 6).

What the TPU does (from the TorchTPU documentation, not from this script):
  * The MXU multiplies bfloat16 inputs (8-bit significand) and accumulates in float32. The VPU runs
    non-contracting ops (elementwise, activations, norms, softmax) in float32.
  * A float32 matmul at torch.set_float32_matmul_precision("medium") / torch.tpu.Precision.DEFAULT
    (the TorchTPU default) rounds its inputs to bfloat16 and takes 1 MXU pass. "high" / HIGH splits
    each input into bf16 parts and computes 3 cross terms (about 3x the MXU cost); "highest" /
    HIGHEST computes 6 (about 6x).
  * torch.tpu.allow_excess_precision (default False) sets XLA's --xla_allow_excess_precision flag.
    False keeps intermediate downcasts to bfloat16 inside fused (compiled) programs, so they match
    eager rounding; True lets XLA keep fused intermediates in float32. The flag locks when the first
    XLA compilation starts; changing it afterwards raises RuntimeError.
  * The docs' bitwise check: with A = I * (1 + 2**-6) and B = I * (1 + 2**-7) as 256 x 256 bf16
    matrices and c = [1.0] in float32, (A @ B * c)[0, 0] is 1 + 2**-6 + 2**-7 = 1.0234375 in eager
    mode and in a compiled graph with the flag False, and 1 + 2**-6 + 2**-7 + 2**-13 =
    1.0235595703125 in a compiled graph with the flag True.

  Sources (https://github.com/google-pytorch/torch_tpu):
    docs/numerical_precision.md, "Manage numerical precision in TorchTPU" (all of the above)
    src/torch_tpu/_internal/device/_device_module.py (allow_excess_precision: default False,
        XLA_FLAGS="--xla_allow_excess_precision=true|false", RuntimeError on change)
    src/torch_tpu/_internal/precision/precision.py (torch.tpu.precision calls
        torch._dynamo.graph_break)

What this script does on the CPU (no TPU needed):
  1. Prints the fp32 and bf16 bit patterns of x = 1 + 2**-6, y = 1 + 2**-7 and their exact product.
  2. Elementwise example: x * y - bias with the product rounded to bf16 (what an op boundary does)
     gives 0.0; with the product kept in float32 (excess precision) it gives 2**-13.
  3. The docs' matmul check emulated: bf16 matmul output rounded before "* c" gives 1.0234375;
     the float32 accumulator kept gives 1.0235595703125.
  4. Emulates 1-, 3- and 6-pass float32 matmuls by splitting inputs into bf16 parts, and prints each
     one's error against a float64 reference next to a plain CPU float32 matmul.
  5. Prints PyTorch's default assert_close tolerances per dtype, shows why they fail for a 1-pass
     matmul, and checks it against a worst-case bound scaled by |A| @ |B| instead.
  6. Best effort: runs the elementwise function through torch.compile on the CPU and prints what this
     PyTorch build returns. Not asserted; it depends on the Inductor version and configuration.

These are emulations of the arithmetic the docs describe. They are not TPU measurements.

Usage:
  python code/ch06_precision/excess_precision.py --cpu-smoke
  python code/ch06_precision/excess_precision.py --cpu-smoke --no-compile    # skip step 6
  # On a TPU VM with TorchTPU installed (the flag must be chosen before any TPU work):
  python code/ch06_precision/excess_precision.py --allow-excess-precision false
  python code/ch06_precision/excess_precision.py --allow-excess-precision true

Only standard PyTorch and APIs listed in torch_tpu/docs/public_apis.md are used.
torch.tpu.Precision, torch.tpu.precision and torch.tpu.allow_excess_precision are Experimental.
"""
from __future__ import annotations

import argparse
import struct
import sys
from dataclasses import dataclass
from typing import Callable

import torch

# The operands of both examples. Both fit exactly in bf16 (7 stored mantissa bits).
X = 1.0 + 2**-6
Y = 1.0 + 2**-7
BITS_6_7 = 1.0 + 2**-6 + 2**-7                 # 1.0234375: x * y rounded to bf16
BITS_6_7_13 = 1.0 + 2**-6 + 2**-7 + 2**-13     # 1.0235595703125: exact x * y
MXU_DIM = 256                                  # the docs wrap the values in 256 x 256 matrices

# Which (input part, input part) products each precision mode computes. Parts are 0 = high,
# 1 = med, 2 = low bf16 pieces of a float32 value. numerical_precision.md, "Multi-pass polynomial
# expansion for float32": High x High (1-pass); + High x Med, Med x High (3-pass); + High x Low,
# Med x Med, Low x High (6-pass). Med x Low, Low x Med, Low x Low underflow and are never computed.
PASS_TERMS: dict[int, tuple[tuple[int, int], ...]] = {
    1: ((0, 0),),
    3: ((0, 0), (0, 1), (1, 0)),
    6: ((0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)),
}
MODE_PASSES = {"medium": 1, "high": 3, "highest": 6}   # numerical_precision.md, "Specify precision modes"

# PyTorch's default torch.testing.assert_close tolerances (rtol, atol), from the PyTorch testing
# docs linked by numerical_precision.md ("Start from standard tolerances"). The docs' sample
# mismatch report shows the bf16 pair: "up to 1e-05 allowed", "up to 0.016 allowed".
DEFAULT_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float32: (1.3e-6, 1e-5),
    torch.bfloat16: (1.6e-2, 1e-5),
    torch.float16: (1e-3, 1e-5),
}


# -------------------------------------------------------------------------------------------------
# Bit patterns
# -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Bits:
    sign: str
    exponent: str
    mantissa: str

    def __str__(self) -> str:
        return f"{self.sign} {self.exponent} {self.mantissa}"


def float_bits(value: float, dtype: torch.dtype) -> Bits:
    """Sign, exponent and stored mantissa bits of `value` after rounding it to `dtype`.

    float32: 1 + 8 + 23 bits. bfloat16: 1 + 8 + 7 bits (the top half of a float32, round to
    nearest even when converting).
    """
    if dtype == torch.float32:
        raw = struct.unpack(">I", struct.pack(">f", value))[0]
        s = format(raw, "032b")
        return Bits(s[0], s[1:9], s[9:])
    if dtype == torch.bfloat16:
        raw = torch.tensor([value], dtype=torch.bfloat16).view(torch.int16).item() & 0xFFFF
        s = format(raw, "016b")
        return Bits(s[0], s[1:9], s[9:])
    raise ValueError(f"dtype {dtype}: only float32 and bfloat16 are supported")


def to_bf16(value: float) -> float:
    """Round a Python float to bfloat16 and back (round to nearest even)."""
    return torch.tensor([value], dtype=torch.float32).to(torch.bfloat16).item()


# -------------------------------------------------------------------------------------------------
# The excess-precision examples
# -------------------------------------------------------------------------------------------------

def elementwise_residual(keep_fp32: bool) -> float:
    """The elementwise example `prod = x * y; return prod - bias` on bf16 tensors, emulated on the CPU.

    keep_fp32=False: the product is rounded to bf16 before the subtraction, as at an eager op
    boundary or a compiled graph that keeps intermediate downcasts. Returns 0.0.
    keep_fp32=True: the product stays in float32 until the subtraction (excess precision).
    Returns 2**-13. The final value is cast back to bf16 in both cases; 2**-13 is exact in bf16.
    """
    x = torch.tensor([X], dtype=torch.bfloat16)
    y = torch.tensor([Y], dtype=torch.bfloat16)
    bias = torch.tensor([BITS_6_7], dtype=torch.bfloat16)
    if keep_fp32:
        out = (x.float() * y.float() - bias.float()).to(torch.bfloat16)
    else:
        prod = x * y                      # bf16 op: computed, then rounded to bf16
        out = prod - bias
    return out.item()


def doc_mul_add(keep_fp32: bool) -> float:
    """The documentation's check `a @ b * c` on 256 x 256 bf16 matrices, emulated on the CPU.

    keep_fp32=False: `a @ b` returns a bf16 tensor (the float32 accumulator rounded to bf16), then
    `* c` with c = [1.0] float32 promotes to float32. Returns 1.0234375 (bit 13 dropped).
    keep_fp32=True: the float32 accumulator feeds `* c` directly, as XLA may do in a fused graph with
    allow_excess_precision=True. Returns 1.0235595703125 (bit 13 kept).
    """
    eye = torch.eye(MXU_DIM, dtype=torch.bfloat16)
    a = eye.clone() * X
    b = eye.clone() * Y
    c = torch.tensor([1.0], dtype=torch.float32)     # 1-element vector, as in the docs
    if keep_fp32:
        acc = a.float() @ b.float()                  # bf16 x bf16 products are exact in float32
        return (acc * c)[0, 0].item()
    return (a @ b * c)[0, 0].item()


def elementwise_fn(x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The elementwise example's body, for running through torch.compile."""
    prod = x * y
    return prod - bias


def elementwise_inputs(device: str | torch.device = "cpu", n: int = 1):
    x = torch.full((n,), X, dtype=torch.bfloat16, device=device)
    y = torch.full((n,), Y, dtype=torch.bfloat16, device=device)
    bias = torch.full((n,), BITS_6_7, dtype=torch.bfloat16, device=device)
    return x, y, bias


def doc_mul_add_fn(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """The documentation's mul_add: `a @ b * c`."""
    return a @ b * c


def doc_inputs(device: str | torch.device = "cpu"):
    eye = torch.eye(MXU_DIM, dtype=torch.bfloat16, device=device)
    return eye.clone() * X, eye.clone() * Y, torch.tensor([1.0], dtype=torch.float32, device=device)


# -------------------------------------------------------------------------------------------------
# Multi-pass float32 matmul, emulated
# -------------------------------------------------------------------------------------------------

def split_bf16(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split float32 `x` into bf16 parts high + med + low (each the bf16 rounding of what is left)."""
    if x.dtype != torch.float32:
        raise ValueError(f"expected float32, got {x.dtype}")
    hi = x.to(torch.bfloat16)
    r1 = x - hi.float()
    med = r1.to(torch.bfloat16)
    r2 = r1 - med.float()
    lo = r2.to(torch.bfloat16)
    return hi, med, lo


def emulate_matmul(a: torch.Tensor, b: torch.Tensor, passes: int) -> torch.Tensor:
    """A float32 matmul computed as `passes` bf16 x bf16 matmuls with float32 accumulation.

    passes=1 matches Precision.DEFAULT's description (inputs rounded to bf16), 3 HIGH, 6 HIGHEST.
    The order the TPU sums the terms in is not documented; this sums the smallest terms first.
    """
    if passes not in PASS_TERMS:
        raise ValueError(f"passes={passes!r}: the docs define 1, 3 and 6")
    pa, pb = split_bf16(a), split_bf16(b)
    out = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float32)
    for i, j in reversed(PASS_TERMS[passes]):
        out = out + pa[i].float() @ pb[j].float()
    return out


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Relative Frobenius error ||out - ref|| / ||ref||, in float64 on the CPU (as in chapter 3)."""
    out = out.detach().to("cpu").double()
    ref = ref.detach().to("cpu").double()
    return float((out - ref).norm() / ref.norm())


def random_pair(n: int = 256, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, n, generator=g, dtype=torch.float32),
            torch.randn(n, n, generator=g, dtype=torch.float32))


def pass_errors(n: int = 256, seed: int = 0) -> dict[str, float]:
    """Error of each emulated mode and of a CPU float32 matmul against a float64 reference."""
    a, b = random_pair(n, seed)
    ref = a.double() @ b.double()
    errs = {f"{p}-pass": rel_err(emulate_matmul(a, b, p), ref) for p in PASS_TERMS}
    errs["CPU float32"] = rel_err(a @ b, ref)
    return errs


# -------------------------------------------------------------------------------------------------
# Parity
# -------------------------------------------------------------------------------------------------

BF16_UNIT_ROUNDOFF = 2**-8     # half of bf16's machine epsilon 2**-7 (numerical_precision.md)
FP32_UNIT_ROUNDOFF = 2**-24    # half of float32's machine epsilon 2**-23


def matmul_error_bound(a: torch.Tensor, b: torch.Tensor, input_unit: float) -> torch.Tensor:
    """Worst-case elementwise error bound for a @ b computed from rounded inputs.

    Each input rounded with relative error at most `input_unit` (2**-8 for bf16, 0 for exact
    float32 inputs) and K products summed in float32:
        |out - exact| <= (2 * input_unit + K * 2**-24) * (|a| @ |b|)    (first-order terms)
    The scale is |a| @ |b|, not |a @ b|: an output near zero after cancellation still carries the
    rounding error of every product that went into it, which is why a plain rtol fails for matmuls.
    """
    k = a.shape[-1]
    scale = a.detach().cpu().double().abs() @ b.detach().cpu().double().abs()
    return (2 * input_unit + k * FP32_UNIT_ROUNDOFF) * scale


def bound_ratio(out: torch.Tensor, ref: torch.Tensor, bound: torch.Tensor) -> float:
    """max |out - ref| / bound over all elements. At most 1.0 means every element is inside."""
    diff = (out.detach().cpu().double() - ref.detach().cpu().double()).abs()
    return float((diff / bound.clamp_min(1e-300)).max())


@dataclass
class Parity:
    passed: bool
    dtype: torch.dtype
    rtol: float
    atol: float
    max_abs: float
    max_rel: float
    message: str = ""


def default_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    """PyTorch's default (rtol, atol) for assert_close at this dtype."""
    if dtype not in DEFAULT_TOLERANCES:
        raise ValueError(f"no default tolerance recorded for {dtype}")
    return DEFAULT_TOLERANCES[dtype]


def parity(actual: torch.Tensor, expected: torch.Tensor, rtol: float | None = None,
           atol: float | None = None) -> Parity:
    """assert_close on the CPU, returning the numbers instead of raising.

    Both tensors must have the same dtype: compare bf16 with bf16 and float32 with float32
    (numerical_precision.md, "Best practices for parity").
    """
    actual = actual.detach().to("cpu")
    expected = expected.detach().to("cpu")
    if actual.dtype != expected.dtype:
        raise ValueError(f"dtype mismatch: {actual.dtype} vs {expected.dtype}; comparing different "
                         "dtypes measures quantization, not hardware drift")
    d_rtol, d_atol = default_tolerances(expected.dtype)
    rtol = d_rtol if rtol is None else rtol
    atol = d_atol if atol is None else atol
    diff = (actual.double() - expected.double()).abs()
    max_abs = float(diff.max())
    max_rel = float((diff / expected.double().abs().clamp_min(1e-30)).max())
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        return Parity(True, expected.dtype, rtol, atol, max_abs, max_rel)
    except AssertionError as e:
        return Parity(False, expected.dtype, rtol, atol, max_abs, max_rel, str(e))


# -------------------------------------------------------------------------------------------------
# CPU smoke
# -------------------------------------------------------------------------------------------------

def _section(title: str) -> None:
    print(f"\n{title}")


def try_cpu_compile(fn: Callable, *args) -> str:
    """Run `fn` through torch.compile on the CPU; return its printed result or why it was skipped."""
    try:
        import torch._dynamo

        torch._dynamo.reset()
        out = torch.compile(fn)(*args)
        return repr(out.float().tolist())
    except Exception as e:  # missing C++ toolchain, unsupported platform, ...
        return f"skipped ({type(e).__name__}: {str(e).splitlines()[0][:80]})"


def cpu_smoke(compile_check: bool = True) -> int:
    ok = True
    _section("1. Bit patterns (sign | exponent | stored mantissa)")
    rows = [("x = 1 + 2^-6", X), ("y = 1 + 2^-7", Y), ("x * y exact", BITS_6_7_13)]
    for name, v in rows:
        print(f"   {name:14s} fp32 {float_bits(v, torch.float32)}")
        print(f"   {'':14s} bf16 {float_bits(v, torch.bfloat16)}   = {to_bf16(v)!r}")
    print("   bit 13 of the product is beyond bf16's 7 stored mantissa bits, so rounding drops it")

    _section("2. Elementwise example: prod = x * y; prod - bias   (bias = 1 + 2^-6 + 2^-7)")
    r_round = elementwise_residual(keep_fp32=False)
    r_keep = elementwise_residual(keep_fp32=True)
    print(f"   product rounded to bf16 (op boundary)      -> {r_round!r}")
    print(f"   product kept in float32 (excess precision) -> {r_keep!r}   (2^-13 = {2**-13!r})")
    ok &= r_round == 0.0 and r_keep == 2**-13

    _section("3. Documented matmul check: (A @ B * c)[0, 0], A = I(1 + 2^-6), B = I(1 + 2^-7), 256 x 256")
    m_round = doc_mul_add(keep_fp32=False)
    m_keep = doc_mul_add(keep_fp32=True)
    print(f"   A @ B rounded to bf16, then * c            -> {m_round!r}   (docs: eager, and compiled "
          "with allow_excess_precision=False)")
    print(f"   float32 accumulator kept, then * c         -> {m_keep!r}   (docs: compiled with "
          "allow_excess_precision=True)")
    ok &= m_round == BITS_6_7 and m_keep == BITS_6_7_13

    _section("4. float32 matmul as bf16 passes, emulated (256 x 256, relative error vs float64)")
    errs = pass_errors()
    names = {"1-pass": '"medium" / DEFAULT', "3-pass": '"high" / HIGH', "6-pass": '"highest" / HIGHEST',
             "CPU float32": "plain float32 matmul"}
    for k, v in errs.items():
        print(f"   {k:12s} {names[k]:22s} {v:.2e}")
    ok &= errs["1-pass"] > errs["3-pass"] > errs["6-pass"]
    print("   emulation of the documented decomposition on the CPU; not a TPU measurement")

    _section("5. Default assert_close tolerances and a parity check")
    for dt, (rt, at) in DEFAULT_TOLERANCES.items():
        print(f"   {str(dt):16s} rtol {rt:<8g} atol {at:g}")
    a, b = random_pair(64, seed=1)
    ref = a @ b
    one = emulate_matmul(a, b, 1)
    rep1 = parity(one, ref)
    rep1_bf16 = parity(one, ref, *default_tolerances(torch.bfloat16))
    ratio1 = bound_ratio(one, ref, matmul_error_bound(a, b, BF16_UNIT_ROUNDOFF))
    ratio6 = bound_ratio(emulate_matmul(a, b, 6), ref, matmul_error_bound(a, b, FP32_UNIT_ROUNDOFF))
    print(f"   1-pass vs CPU float32 (64 x 64 @ 64 x 64), max abs diff {rep1.max_abs:.2e}")
    print(f"     float32 default tolerances:  passed={rep1.passed}")
    print(f"     bfloat16 default tolerances: passed={rep1_bf16.passed}   (the error scales with |A| @ |B|, not with the output)")
    print(f"     bound (2 * 2^-8 + K * 2^-24) * (|A| @ |B|): worst element at {ratio1:.3f} of the bound")
    print(f"   6-pass vs CPU float32, bound (2 * 2^-24 + K * 2^-24) * (|A| @ |B|): {ratio6:.3f} of the bound")
    ok &= (not rep1.passed) and ratio1 <= 1.0 and ratio6 <= 1.0

    if compile_check:
        _section("6. The elementwise function through torch.compile on this CPU (observed, not asserted)")
        print(f"   eager:    {elementwise_fn(*elementwise_inputs()).float().tolist()!r}")
        print(f"   compiled: {try_cpu_compile(elementwise_fn, *elementwise_inputs())}")
        print("   A compiler that fuses the two ops may keep the product in float32 on any device.")

    print("\nCPU smoke:", "OK" if ok else "FAILED")
    return 0 if ok else 1


# -------------------------------------------------------------------------------------------------
# TPU path
# -------------------------------------------------------------------------------------------------

def tpu_available() -> bool:
    try:
        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu"


def tpu_main(allow_excess: bool | None) -> int:
    # The flag must be set before any TPU work: XLA locks it when the first compilation starts.
    if allow_excess is not None:
        torch.tpu.allow_excess_precision = allow_excess
    flag = torch.tpu.allow_excess_precision
    device = torch.device("tpu")
    print(f"torch.tpu.allow_excess_precision = {flag}")
    print(f"torch.get_float32_matmul_precision() = {torch.get_float32_matmul_precision()!r}")

    _section("1. Documented bitwise check: (A @ B * c)[0, 0]")
    args = doc_inputs(device)
    eager = doc_mul_add_fn(*args)[0, 0].item()
    torch.compiler.reset()
    compiled = torch.compile(doc_mul_add_fn, backend="tpu")(*args)[0, 0].item()
    want_compiled = BITS_6_7_13 if flag else BITS_6_7
    print(f"   eager    {eager!r}   docs expect {BITS_6_7!r}")
    print(f"   compiled {compiled!r}   docs expect {want_compiled!r}")
    ok = eager == BITS_6_7 and compiled == want_compiled

    _section("2. Elementwise example (the docs do not state a TPU result; printed only)")
    gx = elementwise_inputs(device)
    print(f"   eager    {elementwise_fn(*gx).float().item()!r}")
    torch.compiler.reset()
    print(f"   compiled {torch.compile(elementwise_fn, backend='tpu')(*gx).float().item()!r}")
    print(f"   CPU emulation: rounded {elementwise_residual(False)!r}, kept in float32 {elementwise_residual(True)!r}")

    _section("3. float32 matmul per precision mode vs a CPU float32 reference (relative error)")
    a, b = random_pair(512, seed=0)
    ref = a @ b
    at, bt = a.to(device), b.to(device)
    P = torch.tpu.Precision
    errs = {}
    for name, mode in (("DEFAULT", P.DEFAULT), ("HIGH", P.HIGH), ("HIGHEST", P.HIGHEST)):
        with torch.tpu.precision(mode):
            errs[name] = rel_err((at @ bt).cpu(), ref)
    emu = {name: rel_err(emulate_matmul(a, b, p), ref) for name, p in
           (("DEFAULT", 1), ("HIGH", 3), ("HIGHEST", 6))}
    for name in errs:
        print(f"   {name:8s} TPU {errs[name]:.2e}   CPU emulation {emu[name]:.2e}")
    ok &= errs["DEFAULT"] > errs["HIGHEST"]
    with torch.tpu.precision(P.DEFAULT):
        r_def = bound_ratio((at @ bt).cpu(), ref, matmul_error_bound(a, b, BF16_UNIT_ROUNDOFF))
    with torch.tpu.precision(P.HIGHEST):
        r_hi = bound_ratio((at @ bt).cpu(), ref, matmul_error_bound(a, b, FP32_UNIT_ROUNDOFF))
    print(f"   DEFAULT worst element at {r_def:.3f} of the bf16-input bound (must be <= 1)")
    print(f"   HIGHEST worst element at {r_hi:.3f} of the float32 bound (expect <= 1)")
    ok &= r_def <= 1.0

    _section("4. Parity of a bf16 Linear layer (bf16 on TPU vs bf16 on CPU, default tolerances)")
    torch.manual_seed(0)
    lin_cpu = torch.nn.Linear(256, 256).to(torch.bfloat16)
    lin_tpu = torch.nn.Linear(256, 256).to(device).to(torch.bfloat16)
    lin_tpu.load_state_dict(lin_cpu.state_dict())
    xin = torch.randn(32, 256, dtype=torch.bfloat16)
    rep = parity(lin_tpu(xin.to(device)), lin_cpu(xin))
    print(f"   passed={rep.passed}  max_abs={rep.max_abs:.3e}  max_rel={rep.max_rel:.3e}  "
          f"(rtol {rep.rtol:g}, atol {rep.atol:g})")
    if not rep.passed:
        print("   " + "\n   ".join(rep.message.splitlines()[:4]))
    print("\nTPU checks:", "match the docs" if ok else "DIFFER from the docs (see above)")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the CPU emulation; no TPU needed")
    ap.add_argument("--no-compile", action="store_true", help="skip the CPU torch.compile observation")
    ap.add_argument("--allow-excess-precision", choices=("unset", "false", "true"), default="unset",
                    help="TPU path: value for torch.tpu.allow_excess_precision, set before any TPU work")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke(compile_check=not args.no_compile)
    if not tpu_available():
        print("This path needs a TPU with TorchTPU installed. On a laptop, run with --cpu-smoke.")
        return 2
    flag = {"unset": None, "false": False, "true": True}[args.allow_excess_precision]
    return tpu_main(flag)


if __name__ == "__main__":
    sys.exit(main())

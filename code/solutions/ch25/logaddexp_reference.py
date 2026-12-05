#!/usr/bin/env python3
"""Chapter 25, design exercise and problem 6: the parity test for `aten::logaddexp.out`, written first.

torch_tpu lists `logaddexp.out` among the ops it does not register yet
(tests/native_functions_data.py, UNREGISTERED_OPS), and SGLang-TorchTPU carries a Python
stopgap for it (sglang_tpu/patches.py, `_register_aten_fallbacks`) because its ring-attention
log-sum-exp merges call it. Before anyone writes the C++ lowering, this file pins down two things
on a laptop:

  1. The formulation, step by step, in ops that each have a StableHLO builder used elsewhere in
     torch_tpu's csrc/ops (the builder name is in the comment on each line):

         peak = max(a, b)                                  mlir::stablehlo::Max
         same = (a == b)                                   mlir::stablehlo::Compare (EQ)
         gap  = select(same, 0, -abs(a - b))               Subtract, Abs, Neg, Select
         out  = peak + log1p(exp(gap))                     Exp, Log1p, Add

     The `same` guard is the one SGLang's stopgap documents: with equal infinite inputs,
     a - b is inf - inf = NaN, so the gap is forced to 0 and the result is max + log(2), which
     stays -inf or +inf. `log1p(exp(gap))` with gap <= 0 never overflows, which is why the
     formulation does not compute log(exp(a) + exp(b)).

  2. The parity test the lowering must pass: values and special cases (+-inf, NaN, equal inputs,
     large gaps, broadcasting) against `torch.logaddexp` on the CPU, in float32 and bfloat16 at
     `torch.testing.assert_close`'s default tolerances, with two negative controls that the test
     must reject: the naive log(exp(a) + exp(b)), and the formulation without the equality guard.

On a TPU host the same `check_parity` runs the real op (`torch.logaddexp` on "tpu" tensors) against
the CPU; until the lowering lands it raises NotImplementedError, which `--tpu` reports.

Usage:
  python code/solutions/ch25/logaddexp_reference.py --cpu-smoke
  python code/solutions/ch25/logaddexp_reference.py --tpu        # on a TPU VM with torch_tpu
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from typing import Callable

import torch

Fn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

SPECIAL = [-math.inf, -1e4, -100.0, -3.0, -1e-3, 0.0, 1e-3, 3.0, 100.0, 1e4, math.inf, math.nan]


def logaddexp_lowering_plan(a: torch.Tensor, b: torch.Tensor, upcast: bool = True) -> torch.Tensor:
    """The StableHLO-shaped formulation, one torch op per builder call.

    With `upcast`, 16-bit inputs are computed in float32 and rounded once at the end (Convert in,
    Convert out). Without it, every intermediate is rounded to the input dtype, and the parity test
    shows that bfloat16 then misses assert_close's default tolerance.
    """
    out_dtype = torch.result_type(a, b)
    if upcast and out_dtype in (torch.bfloat16, torch.float16):
        a, b = a.float(), b.float()                    # Convert
    a, b = torch.broadcast_tensors(a, b)               # the lowering's ApplyBroadcastIfNeeded
    peak = torch.maximum(a, b)                         # Max
    same = a == b                                      # Compare EQ
    gap = torch.where(same, torch.zeros_like(peak), -(a - b).abs())   # Select(Neg(Abs(Subtract)))
    return (peak + torch.log1p(torch.exp(gap))).to(out_dtype)          # Add, Log1p, Exp, Convert


def no_upcast_plan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Design alternative: compute in the input dtype (rounds after every op)."""
    return logaddexp_lowering_plan(a, b, upcast=False)


def naive_logaddexp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Negative control 1: overflows once exp(a) does."""
    return torch.log(torch.exp(a) + torch.exp(b))


def unguarded_logaddexp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Negative control 2: no equality guard, so equal infinities give NaN."""
    a, b = torch.broadcast_tensors(a, b)
    return torch.maximum(a, b) + torch.log1p(torch.exp(-(a - b).abs()))


def cases(dtype: torch.dtype, n: int = 4096, seed: int = 0) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    pairs = list(itertools.product(SPECIAL, SPECIAL))
    sa = torch.tensor([p[0] for p in pairs], dtype=torch.float32)
    sb = torch.tensor([p[1] for p in pairs], dtype=torch.float32)
    return [
        ("random N(0, 1)", torch.randn(n, generator=g), torch.randn(n, generator=g)),
        ("random N(0, 50)", 50 * torch.randn(n, generator=g), 50 * torch.randn(n, generator=g)),
        ("equal inputs", (t := 30 * torch.randn(n, generator=g)), t.clone()),
        ("special pairs", sa, sb),
        ("broadcast (64,1) x (1,64)", torch.randn(64, 1, generator=g), torch.randn(1, 64, generator=g)),
    ] if dtype is None else [
        (name, x.to(dtype), y.to(dtype)) for name, x, y in cases(None, n, seed)  # type: ignore[arg-type]
    ]


def check_parity(fn: Fn, dtype: torch.dtype, device: str = "cpu") -> list[tuple[str, bool, str]]:
    """Compare fn(a, b) on `device` with torch.logaddexp on the CPU, case by case."""
    results = []
    for name, a, b in cases(dtype):
        ref = torch.logaddexp(a, b)
        try:
            out = fn(a.to(device), b.to(device)).cpu()
            torch.testing.assert_close(out, ref, equal_nan=True)
            results.append((name, True, ""))
        except AssertionError as exc:
            results.append((name, False, str(exc).splitlines()[0]))
        except (NotImplementedError, RuntimeError) as exc:
            results.append((name, False, f"{type(exc).__name__}: {str(exc).splitlines()[0]}"))
    return results


def _print(label: str, results: list[tuple[str, bool, str]]) -> bool:
    ok = all(r[1] for r in results)
    print(f"{label}: {'PASS' if ok else 'FAIL'}")
    for name, passed, why in results:
        print(f"    {'ok  ' if passed else 'FAIL'} {name}{'  (' + why + ')' if why else ''}")
    return ok


def max_error_ulps(fn: Fn, dtype: torch.dtype) -> float:
    """Largest |fn - ref| over the finite random cases, in units of the reference's rtol."""
    rtol = {torch.float32: 1.3e-6, torch.bfloat16: 1.6e-2}[dtype]   # assert_close defaults
    worst = 0.0
    for name, a, b in cases(dtype):
        if name == "special pairs":
            continue
        ref = torch.logaddexp(a, b).double()
        out = fn(a, b).double()
        worst = max(worst, ((out - ref).abs() / (1e-5 + rtol * ref.abs())).max().item())
    return worst


def cpu_smoke() -> int:
    for dtype in (torch.float32, torch.bfloat16):
        assert _print(f"lowering plan (float32 compute), {dtype}",
                      check_parity(logaddexp_lowering_plan, dtype)), dtype
    in_dtype = check_parity(no_upcast_plan, torch.bfloat16)
    assert not _print("design alternative: compute in bfloat16", in_dtype)
    print(f"    worst error / assert_close bound: float32-compute "
          f"{max_error_ulps(logaddexp_lowering_plan, torch.bfloat16):.2f}, bfloat16-compute "
          f"{max_error_ulps(no_upcast_plan, torch.bfloat16):.2f}")
    naive = check_parity(naive_logaddexp, torch.float32)
    unguarded = check_parity(unguarded_logaddexp, torch.float32)
    assert not _print("negative control: naive log(exp(a) + exp(b)), float32", naive)
    assert not _print("negative control: no equality guard, float32", unguarded)
    assert dict((n, p) for n, p, _ in naive)["random N(0, 50)"] is False      # overflow
    assert dict((n, p) for n, p, _ in unguarded)["random N(0, 1)"] is True    # only infinities break it
    assert dict((n, p) for n, p, _ in unguarded)["special pairs"] is False
    print("cpu-smoke: OK")
    return 0


def tpu_run() -> int:
    if not hasattr(torch, "tpu") or not torch.accelerator.is_available():
        print("No TPU found: run this on a TPU VM with torch_tpu installed.", file=sys.stderr)
        return 2
    ok = True
    for dtype in (torch.float32, torch.bfloat16):
        ok &= _print(f"torch.logaddexp on tpu, {dtype}", check_parity(torch.logaddexp, dtype, device="tpu"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parity test for aten::logaddexp, written before the lowering.")
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--tpu", action="store_true", help="check the real op on a TPU against the CPU")
    args = ap.parse_args(argv)
    if args.tpu:
        return tpu_run()
    if args.cpu_smoke:
        return cpu_smoke()
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

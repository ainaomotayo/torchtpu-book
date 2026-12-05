#!/usr/bin/env python3
"""Parity reports, first-divergent-layer search, loss-curve parity and greedy-token parity (chapter 23).

The pieces, and where each rule comes from:

  parity_report(ref, out, dtype)
      Elementwise allclose at PyTorch's assert_close default tolerance for `dtype`, plus the
      numbers you need to read a failure: max abs, max rel, the worst index, the fraction of
      mismatched elements, a peak-relative error and a relative L2 error.
        * Default tolerances: PyTorch's torch.testing.assert_close (float32 rtol 1.3e-6, atol 1e-5;
          bfloat16 rtol 1.6e-2, atol 1e-5; float16 rtol 1e-3, atol 1e-5), which TorchTPU's
          "Manage numerical precision" guide ("Best practices for parity") names as the baseline:
          https://github.com/google-pytorch/torch_tpu/blob/main/docs/numerical_precision.md
          tests/ch23 checks them against assert_close itself.
        * Reading mismatches ("many small differences" vs "a few large ones"): the same guide,
          "Interpret detailed mismatches".
        * peak_rel = max|out - ref| / max|ref|: the per-tensor metric of the TPU Agent Suite's
          compare_parity.py, which calls it max_rel
          (https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/scripts/tpu-model-onboarding/compare_parity.py).
          Its default bound is 5% for a bf16 candidate against an fp32 CPU
          reference, calibrated on real hardware: device noise alone reached 2.92% at one layer and
          3.09% on the logits of mamba-130m, and a deliberate 10% error read 10.85%.
        * rel_l2 = ||out - ref|| / ||ref||: TorchTitan's TPU onboarding skill bounds every gradient
          tensor this way, because an absolute tolerance that fits large gradients accepts a zeroed
          or sign-flipped small one (the skill's references/tests.md:
          https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/.claude/skills/tpu_model_onboarding/references/tests.md).
        * Shape mismatches are reported, never cropped (compare_parity.py's rule).

  first_divergent_layer(ref_acts, out_acts, dtype)
      Walks per-layer activations in execution order and returns the index of the first one that
      fails. Read rows in execution order and open the first breach: downstream rows inherit the
      error and may read larger (see "TPU Agent Suite: Onboard, Profile and Tune PyTorch on Cloud
      TPU", https://dev.to/gde/tpu-agent-suite-onboard-profile-and-tune-pytorch-on-cloud-tpu-49ih).

  bisect_layers(diverged, n)
      Binary search for the first diverged layer when each probe costs a capture run. Valid when
      divergence persists downstream once it starts, which holds for a free-running forward.

  loss_curve_parity(ref_losses, out_losses, step0_rtol, rtol)
      Bounds step 0 tightly and later steps loosely, as tests.md describes for multi-step
      CPU-vs-device tests: optimizer steps amplify bf16 rounding.

  top1_agreement(ref_logits, out_logits, tie_gap) and tie_gap_from_noise(ref_logits, out_logits)
      Greedy-token parity on teacher-forced logits. A top-1 flip counts as rounding only where the
      reference's own top-1 minus top-2 margin is under the tie gap, 2 x the RMS logit difference
      with a floor of 1e-3 (compare_parity.py; the same rule drives verify_cpu_vs_tpu_serving_parity
      in https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_02_vllm_sglang_agentic_serving_and_raiden.py).

Usage:
  python code/ch23_correctness/parity.py --cpu-smoke     # laptop: every check, with an injected bug
  python code/ch23_correctness/parity.py                 # TPU VM: CPU vs TPU parity of a small block
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

# PyTorch's torch.testing.assert_close defaults, (rtol, atol) per dtype.
DEFAULT_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float32: (1.3e-6, 1e-5),
    torch.bfloat16: (1.6e-2, 1e-5),
    torch.float16: (1e-3, 1e-5),
    torch.float64: (1e-7, 1e-7),
}

# compare_parity.py DEFAULT_REL_TOLERANCE: peak-relative bound for a bf16 candidate vs an fp32 reference.
BF16_VS_FP32_PEAK_TOL = 0.05
# compare_parity.py TIE_GAP_SLACK and DEFAULT_MIN_TIE_GAP.
TIE_GAP_SLACK = 2.0
MIN_TIE_GAP = 1e-3
# tests.md: per-tensor gradient bound by relative L2, at "highest" and at default matmul precision.
GRAD_REL_L2_HIGHEST = 1e-4
GRAD_REL_L2_DEFAULT = 2e-2


def default_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    """PyTorch's default (rtol, atol) for assert_close at this dtype."""
    if dtype not in DEFAULT_TOLERANCES:
        raise ValueError(f"no default tolerance recorded for {dtype}")
    return DEFAULT_TOLERANCES[dtype]


def parity_report(ref: torch.Tensor, out: torch.Tensor, dtype: torch.dtype, *,
                  rtol: float | None = None, atol: float | None = None) -> dict:
    """Compare `out` with the reference `ref` at the tolerance of `dtype`.

    `dtype` is the precision the comparison is judged at: the dtype both sides ran in when you
    compare like with like, or the lower-precision side when you deliberately compare a bf16
    candidate with an fp32 reference (then read `peak_rel`, not `allclose`).

    Returns a dict with: dtype, rtol, atol, shape_match, numel, max_abs, max_rel, worst_index,
    mismatches, mismatch_fraction, tol_ratio, peak_rel, rel_l2, nonfinite_mismatch, like_with_like,
    allclose. tol_ratio is max |out - ref| / (atol + rtol |ref|): allclose holds when it is <= 1, and
    it says by how much a layer passes or fails on one scale for every layer.
    The arithmetic is done in float64, as assert_close does for floating inputs.
    """
    d_rtol, d_atol = default_tolerances(dtype)
    rtol = d_rtol if rtol is None else rtol
    atol = d_atol if atol is None else atol
    ref = ref.detach().to("cpu")
    out = out.detach().to("cpu")
    rep = {"dtype": str(dtype).removeprefix("torch."), "rtol": rtol, "atol": atol,
           "like_with_like": ref.dtype == out.dtype, "shape_match": tuple(ref.shape) == tuple(out.shape)}
    if not rep["shape_match"]:
        nan = float("nan")
        rep.update(numel=0, max_abs=nan, max_rel=nan, worst_index=None, mismatches=None,
                   mismatch_fraction=1.0, tol_ratio=nan, peak_rel=nan, rel_l2=nan, nonfinite_mismatch=0, allclose=False)
        return rep
    r, o = ref.double(), out.double()
    close = torch.isclose(o, r, rtol=rtol, atol=atol, equal_nan=True)
    finite = torch.isfinite(r) & torch.isfinite(o)
    diff = torch.where(finite, (o - r).abs(), torch.zeros_like(r))
    numel = r.numel()
    mismatches = int((~close).sum())
    if numel:
        flat = int(diff.reshape(-1).argmax())
        worst = tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), r.shape)) if r.dim() else ()
        max_abs = float(diff.max())
        nz = finite & (r != 0)
        max_rel = float((diff[nz] / r[nz].abs()).max()) if bool(nz.any()) else (0.0 if max_abs == 0 else math.inf)
        peak = float(r[finite].abs().max()) if bool(finite.any()) else 0.0
        peak_rel = max_abs / max(peak, 1e-6)                 # compare_parity.py REL_DENOM_FLOOR = 1e-6
        ref_norm = float(r[finite].norm()) if bool(finite.any()) else 0.0
        rel_l2 = float(diff.norm()) / max(ref_norm, 1e-12)
        tol_ratio = float((diff / (atol + rtol * r.abs().nan_to_num(posinf=0.0, neginf=0.0))).max())
    else:
        worst, max_abs, max_rel, peak_rel, rel_l2, tol_ratio = None, 0.0, 0.0, 0.0, 0.0, 0.0
    rep.update(numel=numel, max_abs=max_abs, max_rel=max_rel, worst_index=worst, mismatches=mismatches,
               mismatch_fraction=mismatches / numel if numel else 0.0, tol_ratio=tol_ratio,
               peak_rel=peak_rel, rel_l2=rel_l2,
               nonfinite_mismatch=int((torch.isfinite(r) != torch.isfinite(o)).sum()),
               allclose=mismatches == 0)
    return rep


def layer_failed(rep: dict, peak_tol: float | None = None) -> bool:
    """The failure rule first_divergent_layer applies to one report."""
    if not rep["shape_match"] or rep["nonfinite_mismatch"]:
        return True
    if peak_tol is None:
        return not rep["allclose"]
    return rep["peak_rel"] > peak_tol


def first_divergent_layer(ref_acts: Sequence[torch.Tensor], out_acts: Sequence[torch.Tensor],
                          dtype: torch.dtype, *, peak_tol: float | None = None,
                          rtol: float | None = None, atol: float | None = None) -> int | None:
    """Index of the first activation (in execution order) that fails, or None if all pass.

    Default rule: elementwise allclose at `dtype`'s assert_close tolerance, for like-with-like
    comparisons (`rtol` and `atol` override the defaults). With `peak_tol`, a layer fails when its peak-relative error exceeds it; use
    BF16_VS_FP32_PEAK_TOL (0.05) for a bf16 candidate against an fp32 reference. A shape mismatch
    or a NaN/inf that appears on one side only always fails. A missing layer is a divergence too.
    """
    for i, (r, o) in enumerate(zip(ref_acts, out_acts)):
        if layer_failed(parity_report(r, o, dtype, rtol=rtol, atol=atol), peak_tol):
            return i
    if len(ref_acts) != len(out_acts):
        return min(len(ref_acts), len(out_acts))
    return None


def bisect_layers(diverged: Callable[[int], bool], n: int,
                  probes: list[int] | None = None) -> int | None:
    """First i in [0, n) with diverged(i) True, assuming once True it stays True downstream.

    Each call to `diverged` may cost a capture run, so this takes ceil(log2(n)) + 1 probes at most
    instead of n. Probed indices are appended to `probes` if given.
    """
    lo, hi = 0, n - 1
    found = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if probes is not None:
            probes.append(mid)
        if diverged(mid):
            found, hi = mid, mid - 1
        else:
            lo = mid + 1
    return found


def loss_curve_parity(ref_losses: Sequence[float], out_losses: Sequence[float], *,
                      step0_rtol: float, rtol: float) -> dict:
    """Relative loss difference per step: step 0 against `step0_rtol`, later steps against `rtol`.

    Each step is checked independently, so a failed step does not hide the others. Step 0 has no
    optimizer state, so a gap there is a bug; later steps drift because the optimizer amplifies
    round-off, so take `rtol` from a measured clean run, not from step 0. For long bf16 runs the
    TorchTitan TPU onboarding skill judges trajectories on post-warmup medians instead of any
    per-step bound (SKILL.md, "The bar for it trains").
    """
    if len(ref_losses) != len(out_losses):
        raise ValueError(f"step count mismatch: {len(ref_losses)} vs {len(out_losses)}")
    rel = [abs(o - r) / max(abs(r), 1e-12) for r, o in zip(ref_losses, out_losses)]
    bounds = [step0_rtol] + [rtol] * (len(rel) - 1)
    failed = [i for i, (e, b) in enumerate(zip(rel, bounds)) if not e <= b]
    return {"rel_diff": rel, "bounds": bounds, "failed_steps": failed, "passed": not failed}


def tie_gap_from_noise(ref_logits: torch.Tensor, out_logits: torch.Tensor) -> float:
    """max(MIN_TIE_GAP, TIE_GAP_SLACK x RMS logit difference): compare_parity.py's tie threshold."""
    d = ref_logits.detach().double().cpu() - out_logits.detach().double().cpu()
    return max(MIN_TIE_GAP, TIE_GAP_SLACK * float(d.pow(2).mean().sqrt()))


def top1_agreement(ref_logits: torch.Tensor, out_logits: torch.Tensor, tie_gap: float) -> dict:
    """Greedy-token parity on teacher-forced logits of shape [..., vocab].

    A position where the argmax differs is a tie (explained by rounding) when the reference's top-1
    minus top-2 margin is at or under `tie_gap`; otherwise it is a real disagreement.
    """
    r = ref_logits.detach().float().cpu().reshape(-1, ref_logits.shape[-1])
    o = out_logits.detach().float().cpu().reshape(-1, out_logits.shape[-1])
    top2 = r.topk(2, dim=-1)
    margins = top2.values[:, 0] - top2.values[:, 1]
    flips = (top2.indices[:, 0] != o.argmax(-1)).nonzero(as_tuple=True)[0].tolist()
    ties = [i for i in flips if float(margins[i]) <= tie_gap]
    real = [i for i in flips if float(margins[i]) > tie_gap]
    return {"positions": r.shape[0], "agree": r.shape[0] - len(flips), "ties": ties,
            "real_disagreements": real, "tie_gap": tie_gap, "passed": not real}


def format_report(rep: dict) -> str:
    if not rep["shape_match"]:
        return "shape mismatch"
    return (f"allclose={rep['allclose']!s:5}  mismatched {rep['mismatches']}/{rep['numel']} "
            f"({rep['mismatch_fraction']:.1%})  max_abs={rep['max_abs']:.2e}  max_rel={rep['max_rel']:.2e}  "
            f"tol_ratio={rep['tol_ratio']:.2g}  peak_rel={rep['peak_rel']:.2e}  rel_l2={rep['rel_l2']:.2e}  "
            f"(rtol {rep['rtol']:g}, atol {rep['atol']:g})")


# -------------------------------------------------------------------------------------------------
# A different summation order: the stand-in for "same math, another backend" on a laptop
# -------------------------------------------------------------------------------------------------

def reordered_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                     chunks: int = 4) -> torch.Tensor:
    """x @ weight.T + bias, summed over the contracting dimension in `chunks` pieces, last chunk first.

    Mathematically identical to F.linear; in floating point the different order changes the last
    bits. A compiler that fuses or tiles a matmul differently does the same thing.
    """
    k = x.shape[-1]
    edges = [round(i * k / chunks) for i in range(chunks + 1)]
    acc = None
    for lo, hi in reversed(list(zip(edges[:-1], edges[1:]))):
        part = x[..., lo:hi] @ weight[:, lo:hi].T
        acc = part if acc is None else acc + part
    return acc if bias is None else acc + bias


# -------------------------------------------------------------------------------------------------
# CPU smoke
# -------------------------------------------------------------------------------------------------

def _section(title: str) -> None:
    print(f"\n{title}")


def _tiny_train(steps: int, *, reorder: bool, warmup: int, seed: int = 0) -> list[float]:
    """A 2-layer MLP regression trained with AdamW and a linear warmup; returns the loss per step."""
    g = torch.Generator().manual_seed(seed)
    w1 = (torch.randn(64, 32, generator=g) / 32 ** 0.5).requires_grad_()
    w2 = (torch.randn(1, 64, generator=g) / 8).requires_grad_()
    x = torch.randn(256, 32, generator=g)
    y = torch.randn(256, 1, generator=g)
    opt = torch.optim.AdamW([w1, w2], lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    lin = reordered_linear if reorder else F.linear
    losses = []
    for _ in range(steps):
        loss = F.mse_loss(lin(F.gelu(lin(x, w1, None)), w2, None), y)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return losses


def cpu_smoke() -> int:
    ok = True
    torch.manual_seed(0)
    x = torch.randn(64, 256)
    w = torch.randn(256, 256) / 16
    b = torch.randn(256) / 16
    ref = F.linear(x, w, b)

    _section("1. Like with like: float32 vs float32, summation order changed (expect PASS)")
    rep = parity_report(ref, reordered_linear(x, w, b), torch.float32)
    print("   " + format_report(rep))
    ok &= rep["allclose"] and rep["max_abs"] > 0

    _section("2. bf16 candidate vs float32 reference at bf16 tolerance (a false alarm)")
    out_bf16 = F.linear(x.bfloat16(), w.bfloat16(), b.bfloat16())
    rep = parity_report(ref, out_bf16, torch.bfloat16)
    print("   " + format_report(rep))
    print(f"   allclose fails on near-zero outputs, but peak_rel {rep['peak_rel']:.2%} is far under "
          f"the {BF16_VS_FP32_PEAK_TOL:.0%} bf16-vs-fp32 bound: quantization, not a bug")
    ok &= (not rep["allclose"]) and rep["peak_rel"] < BF16_VS_FP32_PEAK_TOL

    _section("3. A real bug: the weight used transposed (expect FAIL on every measure)")
    rep = parity_report(ref, F.linear(x, w.T, b), torch.float32)
    print("   " + format_report(rep))
    ok &= (not rep["allclose"]) and rep["peak_rel"] > BF16_VS_FP32_PEAK_TOL

    _section("4. Gradients by relative L2 (tests.md): a zeroed small gradient passes atol, fails rel_l2")
    g_ref = torch.randn(1000) * 1e-3
    rep_zero = parity_report(g_ref, torch.zeros_like(g_ref), torch.float32, atol=8e-2, rtol=2e-2)
    print(f"   zeroed gradient: allclose at atol 8e-2 = {rep_zero['allclose']},  "
          f"rel_l2 = {rep_zero['rel_l2']:.2f} (bound {GRAD_REL_L2_DEFAULT:g})")
    ok &= rep_zero["allclose"] and rep_zero["rel_l2"] > GRAD_REL_L2_DEFAULT

    _section("5. Loss-curve parity over 6 AdamW steps (step 0 tight, later steps looser)")
    base = _tiny_train(6, reorder=False, warmup=2)
    same_math = _tiny_train(6, reorder=True, warmup=2)
    control = _tiny_train(6, reorder=False, warmup=3)
    r1 = loss_curve_parity(base, same_math, step0_rtol=1e-6, rtol=1e-4)
    r2 = loss_curve_parity(base, control, step0_rtol=1e-6, rtol=1e-4)
    print("   reordered sums: rel diff " + " ".join(f"{e:.1e}" for e in r1["rel_diff"]) + f"  -> {r1['passed']}")
    print("   warmup 3 not 2: rel diff " + " ".join(f"{e:.1e}" for e in r2["rel_diff"])
          + f"  -> {r2['passed']} (steps {r2['failed_steps']})")
    ok &= r1["passed"] and not r2["passed"]

    _section("6. Greedy-token parity on teacher-forced logits (tie rule from compare_parity.py)")
    h = torch.randn(48, 64)
    head = torch.randn(512, 64) / 8
    lg_ref = h @ head.T
    lg_bf16 = (h.bfloat16() @ head.bfloat16().T).float()
    gap = tie_gap_from_noise(lg_ref, lg_bf16)
    t_ok = top1_agreement(lg_ref, lg_bf16, gap)
    bad_head = head.clone()
    bad_head[:, :8] *= -1                                  # a sign error in 8 of 64 hidden channels
    t_bad = top1_agreement(lg_ref, (h @ bad_head.T), gap)
    print(f"   bf16 head: {t_ok['agree']}/{t_ok['positions']} agree, ties {len(t_ok['ties'])}, "
          f"real {len(t_ok['real_disagreements'])}, tie gap {gap:.4f} -> {t_ok['passed']}")
    print(f"   sign bug:  {t_bad['agree']}/{t_bad['positions']} agree, real disagreements "
          f"{len(t_bad['real_disagreements'])} -> {t_bad['passed']}")
    ok &= t_ok["passed"] and not t_bad["passed"]

    print("\ncpu-smoke:", "OK" if ok else "FAILED")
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


def tpu_main() -> int:
    """CPU vs TPU parity of a small residual MLP block, forward and parameter gradients.

    float32 under "highest" against CPU float32, and bf16 against CPU bf16, as numerical_precision.md
    prescribes. Prints the reports; the numbers are yours to record, none are asserted beyond the
    documented expectation that both pass at their dtype's tolerance or fail only by many small
    mismatches.
    """
    device = torch.device("tpu")
    torch.manual_seed(0)
    block = torch.nn.Sequential(torch.nn.LayerNorm(256), torch.nn.Linear(256, 1024), torch.nn.GELU(),
                                torch.nn.Linear(1024, 256))
    x = torch.randn(32, 256)
    for dtype, mode in ((torch.float32, "highest"), (torch.bfloat16, None)):
        prev = torch.get_float32_matmul_precision()
        if mode:
            torch.set_float32_matmul_precision(mode)
        sides = []
        for dev in (torch.device("cpu"), device):
            m = copy.deepcopy(block).to(dev, dtype)
            out = m(x.to(dev, dtype))
            out.float().square().mean().backward()
            sides.append([out] + [p.grad for p in m.parameters()])
        torch.set_float32_matmul_precision(prev)
        print(f"\n{dtype} ({'matmul precision ' + mode if mode else 'bf16 on both sides'})")
        rep = parity_report(sides[0][0], sides[1][0], dtype)
        print("   output: " + format_report(rep))
        bound = GRAD_REL_L2_HIGHEST if dtype == torch.float32 else GRAD_REL_L2_DEFAULT
        for i, (gr, go) in enumerate(zip(sides[0][1:], sides[1][1:])):
            g = parity_report(gr, go, dtype)
            print(f"   grad {i}: rel_l2 {g['rel_l2']:.2e} (bound {bound:g})  max_abs {g['max_abs']:.2e}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run every check on the CPU; no TPU needed")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    if not tpu_available():
        print("This path needs a TPU with TorchTPU installed. On a laptop, run with --cpu-smoke.")
        return 2
    return tpu_main()


if __name__ == "__main__":
    sys.exit(main())

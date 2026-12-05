#!/usr/bin/env python3
"""Steady-state statistics for benchmark timings, and a fair comparison of two configurations
(book chapter 24).

Every performance number in the book's earlier chapters came from a loop that timed steps. This
module holds the arithmetic that turns those timings into a number you can defend:

* ``steady_state(times, warmup)`` drops the first ``warmup`` steps and returns n, mean, std
  (sample), p50, p90, p99, min, max and the coefficient of variation of the rest. Percentiles are
  nearest-rank, the rule of chapter 18's client and chapter 21's ``slo_check.py`` (reused here, not
  copied). It raises ``ValueError`` if ``warmup >= len(times)``: a window with no steps is not a
  measurement.
* ``warmup_steps(compile_counts)`` is TorchTPU perflab's rule for where warm-up ends: the first
  step whose cumulative compile count equals the previous step's, counted as warm-up itself, no
  earlier than ``min_warmup`` (perflab/measure.py, ``_warmup_run``; perflab's
  defaults are ``min_warmup_steps`` 10 and ``max_warmup_steps`` 20;
  https://github.com/google-pytorch/torch_tpu/blob/main/perflab/measure.py).
* ``warmup_overhead(times, n_warmup)`` is perflab's ``warmup_overhead_seconds``: the time the
  warm-up steps took beyond ``n_warmup`` warm steps, with the last warm-up step as the warm step.
* ``slow_prefix(times, factor)`` is this book's fallback when no compile counts were logged: the
  number of leading steps slower than ``factor`` times the median of the second half.
* ``naive_throughput`` and ``steady_throughput`` show what including compilation does to a
  tokens-per-second figure.
* ``compare(baseline, candidate, tolerance)`` decides whether a change is a speedup, a slowdown or
  within noise. Its threshold is ``max(tolerance, 1.645 * combined relative standard error)``: the
  one-sided 95% form of vLLM-TorchTPU's accuracy gate (``check_regression.py --mode eval`` in the
  Benchmarking & Evaluation Guide,
  https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/benchmarking/), applied here to repeated performance runs. vLLM-TorchTPU's own
  performance gate uses the flat 5% tolerance, which is the default here. With one run per side
  there is no standard error and the verdict says the variance is unknown.
* ``goodput(records, ...)`` counts completed requests per second whose TTFT and TPOT both met
  their SLOs.

Usage:
  python code/ch24_evidence/bench.py --cpu-smoke   # published timings + a CPU timing loop
  python code/ch24_evidence/bench.py               # on a TPU VM with TorchTPU: times a compiled
                                                   # bf16 matmul per step, finds the warm-up from
                                                   # the slow steps, compares with chapter 2's roofline
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

CODE = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Chapter 21's nearest-rank percentile (the same rule as chapter 18's client).
slo_check = _load("ch21_slo_check", CODE / "ch21_operating" / "slo_check.py")
percentile = slo_check.percentile

# ---------------------------------------------------------------------------------------------
# Published timings used by the smoke run, the tests and the chapter's chart.
# ---------------------------------------------------------------------------------------------

# https://github.com/google-pytorch/torch_tpu/blob/main/examples/muse_glimmer_30b/pure_pytorch_fsdp_trainloop/README.md, the job log:
# "Run 0: 51.387 seconds, 797.09 TPS (per rank)" ... "Run 4: 17.073 seconds, 2399.05 TPS (per rank)".
# Run 0 compiles. Each rank processes 8 x 5,120 = 40,960 tokens per step (chapter 16).
GLIMMER_TRAIN_STEP_S = [51.387, 17.040, 17.202, 17.101, 17.073]
GLIMMER_TRAIN_TPS_PER_RANK = [797.09, 2403.78, 2381.06, 2395.16, 2399.05]
GLIMMER_TRAIN_TOKENS_PER_RANK = 40_960

# https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_muse_glimmer_30b_inference.md, section 7, StaticCache
# (dynamic=False) column: decode steps 1 to 20 in ms, one token per step, batch 1, cold cache.
# Step 1 compiles; the case study averages steps 2 to 20 (23.58 ms).
GLIMMER_DECODE_PREFILL_MS = 21024.81
GLIMMER_DECODE_STATIC_MS = [19756.86, 24.66, 24.29, 23.69, 23.59, 23.58, 23.56, 23.43, 23.38, 23.42,
                            23.48, 23.52, 23.53, 23.41, 23.43, 23.42, 23.42, 23.42, 23.34, 23.41]

# https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_flux.md, "Results at a glance": mean step time of one
# DoubleStreamBlock on one v6e chip, 3 warm-up steps then 10 timed steps, one synchronize at the end.
FLUX_MEAN_STEP_MS = {"baseline (eager)": 178.61, "zero-copy views only (eager)": 178.30,
                     "all four optimizations": 122.51}

PERFLAB_MIN_WARMUP = 10    # perflab/measure.py, flag min_warmup_steps
PERFLAB_MAX_WARMUP = 20    # same file, flag max_warmup_steps
DEFAULT_TOLERANCE = 0.05   # vLLM-TorchTPU check_regression.py --mode perf: 5% tolerance
Z_ONE_SIDED_95 = 1.645     # the eval gate's one-sided 95% factor


# ---------------------------------------------------------------------------------------------
# Steady state
# ---------------------------------------------------------------------------------------------

def steady_state(times: list[float], warmup: int) -> dict:
    """Statistics of ``times[warmup:]``: n, mean, std, p50, p90, p99, min, max, cv.

    ``times`` are per-step durations in any unit; the results are in the same unit. ``std`` is the
    sample standard deviation (0.0 for a single step) and ``cv`` is std / mean. Percentiles are
    nearest-rank. Raises ``ValueError`` if ``warmup`` is negative or leaves no steps.
    """
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if warmup >= len(times):
        raise ValueError(f"warmup={warmup} leaves no steady-state steps out of {len(times)}")
    xs = [float(t) for t in times[warmup:]]
    if any(not math.isfinite(x) or x < 0 for x in xs):
        raise ValueError("times must be finite and non-negative")
    mean = statistics.fmean(xs)
    std = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": mean, "std": std,
            "p50": percentile(xs, 50), "p90": percentile(xs, 90), "p99": percentile(xs, 99),
            "min": min(xs), "max": max(xs), "cv": std / mean if mean > 0 else 0.0}


def warmup_steps(compile_counts: Sequence[int], min_warmup: int = 1,
                 max_warmup: int | None = None) -> int:
    """perflab's warm-up length from cumulative compile counts read after each step.

    Warm-up ends at the first step ``k > 0`` with ``k >= min_warmup - 1`` whose count equals step
    ``k - 1``'s, and that step is part of the warm-up, so the result is ``k + 1``. The default
    ``min_warmup=1`` suits short logs; perflab's own default is ``PERFLAB_MIN_WARMUP`` (10), so a log
    shorter than 10 steps never leaves perflab's warm-up. Raises
    ``ValueError`` if the counts never settle within ``max_warmup`` steps (perflab raises
    "compilations have not stabilized").
    """
    limit = len(compile_counts) if max_warmup is None else min(max_warmup, len(compile_counts))
    for k in range(1, limit):
        if k >= min_warmup - 1 and compile_counts[k] == compile_counts[k - 1]:
            return k + 1
    raise ValueError(f"warm-up not finished within the {limit} steps given (counts never settled "
                     f"at or after step {min_warmup})")


def warmup_overhead(times: Sequence[float], n_warmup: int) -> float:
    """perflab's warm-up overhead: sum of the warm-up steps minus ``n_warmup`` warm steps.

    The last warm-up step stands in for a warm step. perflab's docstring example: times
    [15, 10, 10, 2] give (15 + 10 + 10 + 2) - 2 * 4 = 29.
    """
    if not 1 <= n_warmup <= len(times):
        raise ValueError("n_warmup must be between 1 and len(times)")
    return float(sum(times[:n_warmup]) - times[n_warmup - 1] * n_warmup)


def slow_prefix(times: Sequence[float], factor: float = 2.0) -> int:
    """Leading steps slower than ``factor`` x the median of the second half (a fallback rule).

    Use compile counts (``warmup_steps``) when you have them: a compile inside a backend can be
    short, and a slow first step can also be a cold allocator or a cold page cache.
    """
    if len(times) < 2:
        raise ValueError("need at least two steps")
    ref = statistics.median(times[len(times) // 2:])
    k = 0
    while k < len(times) and times[k] > factor * ref:
        k += 1
    return k


def naive_throughput(times: Sequence[float], units_per_step: float) -> float:
    """Units per time unit over every step, compiling ones included: what a stopwatch reports."""
    return units_per_step * len(times) / float(sum(times))


def steady_throughput(times: list[float], warmup: int, units_per_step: float) -> float:
    """Units per time unit over the steady window: total work divided by total time (the mean)."""
    return units_per_step / steady_state(times, warmup)["mean"]


# ---------------------------------------------------------------------------------------------
# Comparing two configurations
# ---------------------------------------------------------------------------------------------

def compare(baseline: Sequence[float], candidate: Sequence[float], *,
            tolerance: float = DEFAULT_TOLERANCE, lower_is_better: bool = True) -> dict:
    """Is ``candidate`` better than ``baseline`` beyond noise?

    Each sequence holds one summary number per independent run (for example each run's p50 step
    time), so that the spread is run-to-run, not step-to-step. Returns the ratio of means
    (candidate / baseline), the relative change in the "better" direction, the combined relative
    standard error, the threshold ``max(tolerance, 1.645 * se)`` and a verdict: "better", "worse"
    or "within noise". ``variance_known`` is False when either side has a single run.
    """
    if not baseline or not candidate:
        raise ValueError("need at least one run on each side")
    mb, mc = statistics.fmean(baseline), statistics.fmean(candidate)
    if mb <= 0 or mc <= 0:
        raise ValueError("summary values must be positive")
    known = len(baseline) > 1 and len(candidate) > 1

    def rel_se(xs: Sequence[float], m: float) -> float:
        return statistics.stdev(xs) / math.sqrt(len(xs)) / m if len(xs) > 1 else 0.0

    se = math.hypot(rel_se(baseline, mb), rel_se(candidate, mc))
    threshold = max(tolerance, Z_ONE_SIDED_95 * se)
    ratio = mc / mb
    gain = (1 - ratio) if lower_is_better else (ratio - 1)
    verdict = "better" if gain > threshold else "worse" if gain < -threshold else "within noise"
    return {"ratio": ratio, "gain": gain, "rel_se": se, "threshold": threshold,
            "verdict": verdict, "variance_known": known,
            "n_baseline": len(baseline), "n_candidate": len(candidate)}


# ---------------------------------------------------------------------------------------------
# Serving: goodput
# ---------------------------------------------------------------------------------------------

def goodput(records: Iterable[dict], duration_s: float, ttft_slo_ms: float, tpot_slo_ms: float) -> dict:
    """Requests per second that met both SLOs, and the fraction that did.

    ``records`` carry ``ttft_ms`` and ``tpot_ms`` (chapter 19 and 21's per-request format). A
    request with fewer than two output tokens has no TPOT and is judged on TTFT alone.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    n = ok = 0
    for r in records:
        n += 1
        tpot = r.get("tpot_ms") or 0.0
        tokens = r.get("completion_tokens", r.get("tokens"))
        has_tpot = tpot > 0 and (tokens is None or tokens >= 2)
        if r["ttft_ms"] <= ttft_slo_ms and (not has_tpot or tpot <= tpot_slo_ms):
            ok += 1
    if n == 0:
        raise ValueError("no records")
    return {"requests": n, "within_slo": ok, "fraction": ok / n,
            "throughput_rps": n / duration_s, "goodput_rps": ok / duration_s}


# ---------------------------------------------------------------------------------------------
# Timing a step function
# ---------------------------------------------------------------------------------------------

def time_steps(step: Callable[[], object], steps: int, sync: Callable[[], None]) -> list[float]:
    """Per-step wall time in seconds, with ``sync`` after every step.

    TPU execution is asynchronous: without ``sync`` (``torch.accelerator.synchronize``) the host
    times only the dispatch. Syncing every step gives a distribution but stops the host from
    running ahead; chapter 24 explains when to time back-to-back steps with one sync instead.
    """
    out = []
    for _ in range(steps):
        t0 = time.perf_counter()
        step()
        sync()
        out.append(time.perf_counter() - t0)
    return out


def _fmt(d: dict, unit: str, scale: float = 1.0) -> str:
    return (f"n={d['n']}  p50 {d['p50'] * scale:.2f}  p90 {d['p90'] * scale:.2f}  "
            f"p99 {d['p99'] * scale:.2f}  mean {d['mean'] * scale:.2f}  std {d['std'] * scale:.3f} {unit}"
            f"  (cv {d['cv']:.2%})")


def cpu_smoke() -> int:
    ok = True
    print("1. Muse Glimmer 30B training, README job log (5 steps, per rank, 40,960 tokens per step)")
    naive = naive_throughput(GLIMMER_TRAIN_STEP_S, GLIMMER_TRAIN_TOKENS_PER_RANK)
    st = steady_state(GLIMMER_TRAIN_STEP_S, warmup=1)
    steady = steady_throughput(GLIMMER_TRAIN_STEP_S, 1, GLIMMER_TRAIN_TOKENS_PER_RANK)
    print(f"   steady (drop run 0): {_fmt(st, 's')}")
    print(f"   throughput: naive {naive:,.0f} tok/s/rank (all 5 steps), steady {steady:,.0f} "
          f"tok/s/rank -> naive is {naive / steady - 1:+.1%}")
    print(f"   slow_prefix finds {slow_prefix(GLIMMER_TRAIN_STEP_S)} warm-up step(s); perflab's defaults "
          f"(min_warmup_steps 10) would still be warming up after all 5 steps; with min_warmup_steps 1 "
          f"and only run 0 compiling: warm-up 2 steps, overhead {warmup_overhead(GLIMMER_TRAIN_STEP_S, 2):.1f} s")
    ok &= st["n"] == 4 and abs(steady - 2395) < 2 and slow_prefix(GLIMMER_TRAIN_STEP_S) == 1

    print("\n2. Muse Glimmer 30B decode, StaticCache, 20 steps (ms per token, batch 1)")
    d = GLIMMER_DECODE_STATIC_MS
    for w in (1, 3):
        print(f"   warmup={w}: {_fmt(steady_state(d, w), 'ms')}")
    cold = len(d) / ((GLIMMER_DECODE_PREFILL_MS + sum(d)) / 1000.0)
    print(f"   tokens/s: 20 tokens over prefill + 20 steps {cold:.2f}, steady {steady_throughput(d, 1, 1000.0):.1f}")
    ok &= round(steady_state(d, 1)["mean"], 2) == 23.58

    print("\n3. perflab's warm-up rule on cumulative compile counts (min_warmup 1, then perflab's 10)")
    for counts in ([1, 2, 2, 2, 2], [100, 120, 130, 130]):
        print(f"   counts {counts} -> warm-up {warmup_steps(counts)} steps")
    try:
        warmup_steps([1, 2, 2, 2, 2], min_warmup=PERFLAB_MIN_WARMUP)
        ok = False
    except ValueError as e:
        print(f"   counts [1, 2, 2, 2, 2] with min_warmup={PERFLAB_MIN_WARMUP}: {e}")
    ok &= warmup_steps([1, 2, 2, 2, 2]) == 3 and warmup_overhead([15, 10, 10, 2], 4) == 29

    print("\n4. Comparing configurations (FLUX DoubleStreamBlock means, one run each)")
    base = FLUX_MEAN_STEP_MS["baseline (eager)"]
    for name in ("zero-copy views only (eager)", "all four optimizations"):
        c = compare([base], [FLUX_MEAN_STEP_MS[name]])
        print(f"   {name:30s} ratio {c['ratio']:.3f}  gain {c['gain']:+.1%}  threshold "
              f"{c['threshold']:.1%}  -> {c['verdict']}{'' if c['variance_known'] else ' (variance unknown)'}")
    ok &= compare([base], [178.30])["verdict"] == "within noise"
    ok &= compare([base], [122.51])["verdict"] == "better"

    print("\n5. A CPU timing loop (8 x 512 @ 512 x 512 in float32), every step synchronized")
    import torch

    a, b = torch.randn(8, 512), torch.randn(512, 512)
    times = time_steps(lambda: a @ b, 30, lambda: None)
    st = steady_state(times, warmup=5)
    print(f"   {_fmt(st, 'us', 1e6)}")
    print("   (laptop numbers vary run to run; this checks the plumbing, not a TPU)")
    ok &= st["n"] == 25 and st["p50"] <= st["p90"] <= st["p99"]
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return 0 if ok else 1


def tpu_run(m: int, k: int, n: int, steps: int) -> int:
    """Time a compiled bf16 matmul per step on the TPU and judge it against chapter 2's roofline."""
    import torch

    capture = _load("ch10_capture", CODE / "ch10_profiling" / "capture.py")
    if not capture.tpu_available():
        print("no TPU found: run with --cpu-smoke, or on a TPU VM with TorchTPU installed")
        return 2
    roofline = _load("ch02_roofline", CODE / "ch02_rooflines" / "roofline.py")
    dev = torch.device("tpu")
    a = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
    b = torch.randn(k, n, dtype=torch.bfloat16, device=dev)
    mm = torch.compile(lambda x, y: x @ y, backend="tpu", dynamic=False)
    times = time_steps(lambda: mm(a, b), steps, lambda: capture.synchronize(dev))
    w = max(1, slow_prefix(times))
    st = steady_state(times, w)
    props = torch.tpu.get_device_properties(0)
    key = roofline.DEVICE_NAMES.get(props.name)
    print(f"{props.name}: bf16 [{m}, {k}] @ [{k}, {n}], {steps} steps, warm-up {w} "
          f"(first step {times[0] * 1e3:.1f} ms)")
    print(f"  steady: {_fmt(st, 'ms', 1e3)}")
    if key:
        chip = roofline.CHIPS[key]
        e = roofline.estimate(roofline.matmul_flops(m, k, n), roofline.matmul_bytes(m, k, n),
                              chip.bf16_flops_per_device, chip.hbm_bw_per_device)
        print(f"  roofline lower bound {e.lower * 1e3:.3f} ms ({e.bound}-bound): p50 is "
              f"{st['p50'] / e.lower:.2f}x it")
        if st["p50"] < e.lower:
            print("  below the bound: a chip figure is wrong (per chip vs per device?)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="published timings and a CPU loop")
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args(argv)
    if a.cpu_smoke:
        return cpu_smoke()
    return tpu_run(a.m, a.k, a.n, a.steps)


if __name__ == "__main__":
    sys.exit(main())

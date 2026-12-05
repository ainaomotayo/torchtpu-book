#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture a profile of a small training loop and read it in the chapter's order (chapter 10).

Capture (both paths use the same structure):
  * warm-up steps run *outside* the profiler, so compilation and first-call costs stay out of the
    trace;
  * the steady-state steps run inside torch.profiler.profile, each one wrapped in
    torch.profiler.record_function("train_step#<i>"), with a synchronize before prof.step() as in
    the TorchTPU guide's capture loop;
  * on_trace_ready=torch.profiler.tensorboard_trace_handler(log_dir) writes a Chrome-format
    *.pt.trace.json file.

  TPU path: activities CPU and TPU, plus experimental_config=TpuProfilerConfig(host_tracer_level=2,
  device_tracer_level=1, python_tracer_level=0, run_dir=log_dir[, worker_rank, experimental_options])
  from torch_tpu/docs/performance_profiling_with_xprof.md. The TPU trace lands as .xplane.pb under
  log_dir; open it with `xprof --logdir=<log_dir> --port=6006` (or TensorBoard's Profile tab).
  The script prints the device-time table (key_averages sorted by self_device_time_total) and
  checks that an .xplane.pb file was written. Needs PyTorch 2.12 or newer.

  CPU smoke (--cpu-smoke): activity CPU only. The Chrome trace is then the whole story, so the
  script reads it and walks the chapter's reading workflow:
    1. step time   how many steps the trace holds (must equal what you asked for), their median,
                   outliers above 2x the median (a compile or warm-up captured by mistake), and
                   the median against an unprofiled wall-clock run of the same loop;
    2. idle time   per step, the share of the step that no op covers (on a TPU this is the gap
                   you look for on the device rows; on a CPU it is host time outside any op);
    3. top ops     self time per op name across the captured steps;
    4. bound type  for the largest matmul, its arithmetic intensity (2MKN FLOPs over the bytes of
                   both inputs and the output, chapter 2) and, in bf16, whether it would sit above
                   or below the v6e and v7x ridge points chapter 2 derives.
  It then shows the three things the chapter's "Verifying the result" section asks for: a trace with the
  expected number of steps, a steady-state step time that matches the wall clock, and findings
  that change after a fix (a host-side input stall that is removed), plus the failure mode of
  capturing warm-up (a compiled model whose first step is in the trace).

Only standard torch.profiler APIs and torch.tpu.profiler.TpuProfilerConfig (the one public
torch.tpu.profiler API in torch_tpu/docs/api_reference.md) are used.

Usage:
  python code/ch10_profiling/capture.py --cpu-smoke             # any machine, a few seconds
  python code/ch10_profiling/capture.py                         # TPU VM with TorchTPU
  python code/ch10_profiling/capture.py --log-dir /tmp/profiler_output --steps 10 --compiled
  python code/ch10_profiling/capture.py --v7x-counters          # Ironwood: TensorCore counters

Exit codes: 0 when every check passes, 1 when a check fails, 2 when the TPU path finds no TPU.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

STEP_PREFIX = "train_step#"
# Book chapter 2 (ch02-rooflines.md, key takeaways): bf16 ridge points per chip, FLOPs per byte.
RIDGE_BF16 = {"v6e": 560.0, "v7x": 313.0}
# torch_tpu/docs/performance_profiling_with_xprof.md, section 7: Ironwood TensorCore counters.
V7X_COUNTER_OPTIONS = {
    "tpu_enable_periodic_counter_sampling": True,
    "tpu_tc_perf_counter_sampling_options": (
        "interval_us:1 scaling:0 counter_size_bits:1 indices:10"
        " indices:11 indices:56 indices:57 indices:58"
    ),
}
_DTYPE_BYTES = {"float": 4, "double": 8, "c10::BFloat16": 2, "c10::Half": 2, "BFloat16": 2,
                "Half": 2, "int": 4, "long int": 8}


# --------------------------------------------------------------------------------------------- #
# Device                                                                                         #
# --------------------------------------------------------------------------------------------- #

def tpu_available() -> bool:
    """True when TorchTPU is installed and a TPU is the current accelerator."""
    try:
        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu" and hasattr(torch, "tpu")


def synchronize(device: torch.device) -> None:
    """Waits for queued device work (no-op on the CPU)."""
    if device.type != "cpu":
        torch.accelerator.synchronize()


# --------------------------------------------------------------------------------------------- #
# The workload                                                                                   #
# --------------------------------------------------------------------------------------------- #

def make_model(hidden: int, depth: int) -> nn.Module:
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers += [nn.Linear(hidden, hidden), nn.GELU()]
    layers.append(nn.Linear(hidden, hidden))
    return nn.Sequential(*layers)


@dataclass
class Workload:
    step: Callable[[], None]
    device: torch.device


def make_workload(device: torch.device, *, hidden: int = 512, batch: int = 256, depth: int = 4,
                  host_stall_ms: float = 0.0, compiled: bool = False, seed: int = 0) -> Workload:
    """One training step: forward, MSE loss, backward, SGD step.

    host_stall_ms > 0 adds a host-side wait at the start of every step that no op covers. It stands
    for synchronous input preparation (the "data loading, Python overhead" row of the TorchTPU
    guide's red-flag table); the fix the guide names is to prefetch, which here means stall 0.
    """
    torch.manual_seed(seed)
    on_tpu = device.type == "tpu"
    dtype = torch.bfloat16 if on_tpu else torch.float32
    model = make_model(hidden, depth).to(device).to(dtype)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(batch, hidden, device=device, dtype=dtype)
    y = torch.randn(batch, hidden, device=device, dtype=dtype)
    fwd: Callable[[torch.Tensor], torch.Tensor] = model
    if compiled:
        fwd = torch.compile(model, backend="tpu" if on_tpu else "eager", dynamic=False)

    def step() -> None:
        if host_stall_ms > 0:
            time.sleep(host_stall_ms / 1000.0)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(fwd(x), y)
        loss.backward()
        opt.step()

    return Workload(step=step, device=device)


# --------------------------------------------------------------------------------------------- #
# Capture                                                                                        #
# --------------------------------------------------------------------------------------------- #

@dataclass
class Capture:
    log_dir: str
    steps_requested: int
    files: list[str]
    table: str
    wall_s: float


def tpu_profiler_config(log_dir: Path, worker_rank: str | None = None,
                        v7x_counters: bool = False) -> Any:
    """The TorchTPU guide's configuration. Imported lazily: it exists only with TorchTPU."""
    from torch.tpu.profiler import TpuProfilerConfig

    return TpuProfilerConfig(
        host_tracer_level=2,       # 0 off, 1 user TraceMe events, 2 adds XLA events (default)
        device_tracer_level=1,     # 0 off, 1 TPU hardware activity (default)
        python_tracer_level=0,     # 1 traces Python calls, with overhead (default 0)
        run_dir=log_dir,           # where the .xplane.pb files go
        worker_rank=worker_rank,   # suffix for <hostname>_<rank>.xplane.pb on multi-host runs
        experimental_options=dict(V7X_COUNTER_OPTIONS) if v7x_counters else None,
    )


def capture(log_dir: str | Path, work: Workload, *, steps: int = 5, warmup: int = 2,
            include_warmup: bool = False, record_shapes: bool = True,
            worker_rank: str | None = None, v7x_counters: bool = False) -> Capture:
    """Profiles `steps` steady-state steps. With include_warmup=True the warm-up steps are inside
    the profiler too: the mistake the chapter warns about, kept here so you can see it."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    device = work.device
    activities = [torch.profiler.ProfilerActivity.CPU]
    kwargs: dict[str, Any] = {}
    if device.type == "tpu":
        activities.append(torch.profiler.ProfilerActivity.TPU)
        kwargs["experimental_config"] = tpu_profiler_config(log_dir, worker_rank, v7x_counters)

    if not include_warmup:
        for _ in range(warmup):
            work.step()
        synchronize(device)
    n = steps + (warmup if include_warmup else 0)

    t0 = time.perf_counter()
    with torch.profiler.profile(
        activities=activities,
        record_shapes=record_shapes,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(log_dir)),
        **kwargs,
    ) as prof:
        for i in range(n):
            with torch.profiler.record_function(f"{STEP_PREFIX}{i}"):
                work.step()
                synchronize(device)
            prof.step()
    wall = time.perf_counter() - t0

    sort_key = "self_device_time_total" if device.type == "tpu" else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=sort_key, row_limit=10)
    files = sorted(str(p.relative_to(log_dir)) for p in log_dir.rglob("*") if p.is_file())
    return Capture(str(log_dir), n, files, table, wall)


def wall_clock_steps(work: Workload, steps: int = 5, warmup: int = 2) -> list[float]:
    """The same loop with no profiler: per-step wall time in ms, synchronized per step."""
    for _ in range(warmup):
        work.step()
    synchronize(work.device)
    out = []
    for _ in range(steps):
        t0 = time.perf_counter()
        work.step()
        synchronize(work.device)
        out.append((time.perf_counter() - t0) * 1e3)
    return out


# --------------------------------------------------------------------------------------------- #
# Reading a Chrome-format trace                                                                  #
# --------------------------------------------------------------------------------------------- #

def find_chrome_traces(log_dir: str | Path) -> list[Path]:
    root = Path(log_dir)
    return sorted([*root.rglob("*.pt.trace.json"), *root.rglob("*.pt.trace.json.gz")])


def find_xplanes(log_dir: str | Path) -> list[Path]:
    return sorted(Path(log_dir).rglob("*.xplane.pb"))


def load_events(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    events = data["traceEvents"] if isinstance(data, dict) else data
    return [e for e in events if e.get("ph") == "X" and "dur" in e]


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def self_times(ops: list[dict[str, Any]]) -> dict[int, float]:
    """Self time (us) of each op event: its duration minus its direct children on the same thread."""
    out: dict[int, float] = {}
    by_tid: dict[Any, list[int]] = {}
    for i, e in enumerate(ops):
        by_tid.setdefault((e.get("pid"), e.get("tid")), []).append(i)
    for idx in by_tid.values():
        idx.sort(key=lambda i: (ops[i]["ts"], -ops[i]["dur"]))
        stack: list[int] = []
        for i in idx:
            s = ops[i]["ts"]
            while stack and ops[stack[-1]]["ts"] + ops[stack[-1]]["dur"] <= s:
                stack.pop()
            out[i] = float(ops[i]["dur"])
            if stack:
                out[stack[-1]] -= ops[i]["dur"]
            stack.append(i)
    return {i: max(v, 0.0) for i, v in out.items()}


def matmul_shape(e: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """(M, K, N, bytes per element) of an aten::mm / aten::addmm event recorded with shapes."""
    args = e.get("args") or {}
    dims, types = args.get("Input Dims"), args.get("Input type")
    if not dims or not types:
        return None
    if e["name"] == "aten::mm" and len(dims) >= 2:
        a, b, t = dims[0], dims[1], types[0]
    elif e["name"] == "aten::addmm" and len(dims) >= 3:
        a, b, t = dims[1], dims[2], types[1]
    else:
        return None
    if len(a) != 2 or len(b) != 2 or a[1] != b[0]:
        return None
    return a[0], a[1], b[1], _DTYPE_BYTES.get(t, 4)


def matmul_intensity(m: int, k: int, n: int, bytes_per_elt: int) -> float:
    """FLOPs per byte of C[M,N] = A[M,K] @ B[K,N]: 2MKN over the bytes of A, B and C (chapter 2)."""
    return 2.0 * m * k * n / (bytes_per_elt * (m * k + k * n + m * n))


@dataclass
class StepStat:
    name: str
    ms: float
    busy_ms: float
    idle_frac: float
    n_ops: int


@dataclass
class TraceSummary:
    path: str
    steps: list[StepStat]
    median_ms: float
    outliers: list[str]
    idle_frac: float
    top_ops: list[tuple[str, float, float]]          # (name, self ms, share of busy time)
    top_matmul: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)


def summarize_events(events: list[dict[str, Any]], path: str = "", *, outlier_factor: float = 2.0,
                     top_k: int = 8) -> TraceSummary:
    steps_ev = sorted((e for e in events if e.get("cat") == "user_annotation"
                       and str(e.get("name", "")).startswith(STEP_PREFIX)), key=lambda e: e["ts"])
    ops = [e for e in events if e.get("cat") == "cpu_op"]
    selfs = self_times(ops)
    stats: list[StepStat] = []
    self_by_name: dict[str, float] = {}
    best_mm: tuple[float, dict[str, Any]] | None = None
    for st in steps_ev:
        s, e = st["ts"], st["ts"] + st["dur"]
        inside = [i for i, o in enumerate(ops) if o["ts"] >= s and o["ts"] + o["dur"] <= e]
        busy = _union_length([(ops[i]["ts"], ops[i]["ts"] + ops[i]["dur"]) for i in inside])
        stats.append(StepStat(st["name"], st["dur"] / 1e3, busy / 1e3,
                              1.0 - busy / st["dur"] if st["dur"] else 0.0, len(inside)))
        for i in inside:
            o = ops[i]
            self_by_name[o["name"]] = self_by_name.get(o["name"], 0.0) + selfs[i]
            if o["name"] in ("aten::mm", "aten::addmm") and matmul_shape(o):
                if best_mm is None or o["dur"] > best_mm[0]:
                    best_mm = (o["dur"], o)
    if not stats:
        return TraceSummary(path, [], 0.0, [], 0.0, [],
                            notes=[f"no '{STEP_PREFIX}' ranges found: label each step"])
    med = statistics.median(s.ms for s in stats)
    outliers = [s.name for s in stats if s.ms > outlier_factor * med]
    total_busy = sum(self_by_name.values()) or 1.0
    top = sorted(self_by_name.items(), key=lambda kv: -kv[1])[:top_k]
    steady = [s for s in stats if s.name not in outliers] or stats
    idle = sum(s.ms - s.busy_ms for s in steady) / sum(s.ms for s in steady)
    summary = TraceSummary(path, stats, med, outliers, idle,
                           [(n, t / 1e3, t / total_busy) for n, t in top])
    if best_mm is not None:
        m, k, n, b = matmul_shape(best_mm[1])
        summary.top_matmul = {
            "op": best_mm[1]["name"], "M": m, "K": k, "N": n, "bytes_per_elt": b,
            "ms": best_mm[0] / 1e3,
            "intensity_recorded_dtype": matmul_intensity(m, k, n, b),
            "intensity_bf16": matmul_intensity(m, k, n, 2),
        }
    return summary


def summarize_trace(path: str | Path, **kw: Any) -> TraceSummary:
    return summarize_events(load_events(path), str(path), **kw)


def bound_type(intensity: float, ridge: float) -> str:
    return "compute-bound" if intensity >= ridge else "memory-bound"


# --------------------------------------------------------------------------------------------- #
# Report                                                                                         #
# --------------------------------------------------------------------------------------------- #

def print_summary(title: str, s: TraceSummary, wall_ms: float | None = None) -> None:
    print(f"\n== {title}")
    print(f"trace: {Path(s.path).name}")
    for note in s.notes:
        print(f"note: {note}")
    if not s.steps:
        return
    print(f"1. step time   {len(s.steps)} steps; median {s.median_ms:.2f} ms; per step: "
          + ", ".join(f"{x.ms:.2f}" for x in s.steps))
    if s.outliers:
        print(f"               outliers (> 2x median): {', '.join(s.outliers)}: "
              "compile or warm-up inside the capture")
    if wall_ms is not None:
        print(f"               unprofiled wall clock median {wall_ms:.2f} ms "
              f"(trace / wall = {s.median_ms / wall_ms:.2f})")
    print(f"2. idle time   {100 * s.idle_frac:.1f}% of each steady-state step has no op running")
    print("3. top ops     " + "; ".join(f"{n} {ms:.1f} ms ({100 * sh:.0f}%)" for n, ms, sh in s.top_ops[:5]))
    mm = s.top_matmul
    if mm:
        verdicts = ", ".join(f"{bound_type(mm['intensity_bf16'], r)} on {g} (ridge {r:.0f})"
                             for g, r in RIDGE_BF16.items())
        print(f"4. bound type  largest matmul {mm['op']} [{mm['M']}x{mm['K']}] @ [{mm['K']}x{mm['N']}]: "
              f"{mm['intensity_recorded_dtype']:.0f} FLOPs/byte as recorded, "
              f"{mm['intensity_bf16']:.0f} in bf16: {verdicts}")


def _check(ok: bool, msg: str, failures: list[str]) -> None:
    print(f"   [{'ok' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)


def run_cpu_smoke(log_root: str | Path | None = None, *, steps: int = 5, warmup: int = 2,
                  stall_ms: float = 5.0, hidden: int = 512, batch: int = 512, depth: int = 3,
                  wall_tolerance: float = 0.30) -> dict[str, Any]:
    root = Path(log_root or tempfile.mkdtemp(prefix="ch10_profile_"))
    cpu = torch.device("cpu")
    failures: list[str] = []
    sizes = dict(hidden=hidden, batch=batch, depth=depth)

    # A. Before the fix: a host-side input stall in every step.
    before_w = make_workload(cpu, host_stall_ms=stall_ms, **sizes)
    before = capture(root / "before", before_w, steps=steps, warmup=warmup)
    before_s = summarize_trace(find_chrome_traces(before.log_dir)[-1])
    before_wall = statistics.median(wall_clock_steps(before_w, steps, warmup))
    print_summary("before: input prepared synchronously in the step", before_s, before_wall)

    # B. After the fix: the input is ready (prefetched), no stall.
    after_w = make_workload(cpu, host_stall_ms=0.0, **sizes)
    after = capture(root / "after", after_w, steps=steps, warmup=warmup)
    after_s = summarize_trace(find_chrome_traces(after.log_dir)[-1])
    after_wall = statistics.median(wall_clock_steps(after_w, steps, warmup))
    print_summary("after: input prefetched", after_s, after_wall)

    # C. The mistake: warm-up (here, the first call of a compiled model) inside the capture.
    warm_w = make_workload(cpu, compiled=True, **sizes)
    warm = capture(root / "with_warmup", warm_w, steps=steps, warmup=1, include_warmup=True)
    warm_s = summarize_trace(find_chrome_traces(warm.log_dir)[-1])
    print_summary("mistake: compiled model, warm-up step captured", warm_s)

    print("\n== checks")
    _check(len(before_s.steps) == steps and len(after_s.steps) == steps,
           f"each steady-state trace holds the {steps} steps requested", failures)
    _check(not before_s.outliers and not after_s.outliers,
           "no step in the steady-state traces is above 2x the median", failures)
    for name, s, w in (("before", before_s, before_wall), ("after", after_s, after_wall)):
        _check(abs(s.median_ms / w - 1.0) <= wall_tolerance,
               f"{name}: trace median {s.median_ms:.2f} ms within {wall_tolerance:.0%} of "
               f"wall clock {w:.2f} ms", failures)
    _check(after_s.idle_frac < before_s.idle_frac,
           f"idle share falls after the fix ({100 * before_s.idle_frac:.0f}% -> "
           f"{100 * after_s.idle_frac:.0f}%)", failures)
    _check(after_s.median_ms < before_s.median_ms,
           f"step time falls after the fix ({before_s.median_ms:.1f} -> {after_s.median_ms:.1f} ms)",
           failures)
    _check(len(warm_s.steps) == steps + 1 and f"{STEP_PREFIX}0" in warm_s.outliers,
           "with warm-up captured, the first step is flagged as an outlier", failures)
    print("\ncpu-smoke: OK" if not failures else f"\ncpu-smoke: FAILED ({len(failures)})")
    return {"root": str(root), "failures": failures,
            "before": asdict(before_s), "after": asdict(after_s), "with_warmup": asdict(warm_s),
            "wall_ms": {"before": before_wall, "after": after_wall}}


def run_tpu(log_dir: str | Path | None, *, steps: int, warmup: int, compiled: bool,
            host_stall_ms: float, worker_rank: str | None, v7x_counters: bool) -> dict[str, Any]:
    device = torch.device("tpu")
    log_dir = Path(log_dir or tempfile.mkdtemp(prefix="ch10_xprof_"))
    work = make_workload(device, compiled=compiled, host_stall_ms=host_stall_ms)
    cap = capture(log_dir, work, steps=steps, warmup=warmup, worker_rank=worker_rank,
                  v7x_counters=v7x_counters)
    failures: list[str] = []
    print(f"trace dir: {cap.log_dir}")
    for f in cap.files[:10]:
        print("  ", f)
    print(cap.table)
    xplanes = find_xplanes(log_dir)
    _check(bool(xplanes), "an .xplane.pb file was written (open it with xprof --logdir)", failures)
    summary = None
    traces = find_chrome_traces(log_dir)
    if traces:
        summary = summarize_trace(traces[-1])
        wall = statistics.median(wall_clock_steps(work, steps, warmup))
        print_summary("host-side view of the same capture", summary, wall)
        _check(len(summary.steps) == steps, f"the trace holds the {steps} steps requested", failures)
    print(f"\nNext: xprof --logdir={log_dir} --port=6006, then read Trace Viewer and Op Profile.")
    return {"log_dir": str(log_dir), "xplanes": [str(p) for p in xplanes], "failures": failures,
            "summary": asdict(summary) if summary else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run on the CPU with torch.profiler only")
    ap.add_argument("--log-dir", default=None, help="trace directory (default: a new temp dir)")
    ap.add_argument("--steps", type=int, default=5, help="steady-state steps to capture")
    ap.add_argument("--warmup", type=int, default=2, help="warm-up steps run before the profiler")
    ap.add_argument("--compiled", action="store_true", help="TPU path: torch.compile(backend='tpu')")
    ap.add_argument("--host-stall-ms", type=float, default=0.0,
                    help="TPU path: add a host-side stall per step to see the gap in XProf")
    ap.add_argument("--worker-rank", default=None, help="TpuProfilerConfig worker_rank (a string)")
    ap.add_argument("--v7x-counters", action="store_true",
                    help="Ironwood (v7x) and later: TensorCore performance counter sampling")
    ap.add_argument("--json", default=None, help="write the results to this JSON file")
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        res = run_cpu_smoke(args.log_dir, steps=args.steps, warmup=args.warmup)
    else:
        if not tpu_available():
            print("No TPU found. Run with --cpu-smoke on a machine without TorchTPU.", file=sys.stderr)
            return 2
        res = run_tpu(args.log_dir, steps=args.steps, warmup=args.warmup, compiled=args.compiled,
                      host_stall_ms=args.host_stall_ms, worker_rank=args.worker_rank,
                      v7x_counters=args.v7x_counters)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str))
    return 0 if not res["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())

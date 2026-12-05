#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Run chapter 11's optimization ladder: one change per rung, each checked for parity and measured.

The ladder applies the playbook's order to the model in naive.py, one change at a time:

  0 baseline         naive model, eager, loss read with .item() every step
  1 sync every 10    the loss stays on the device and is read every 10 steps
  2 compile          torch.compile(model, backend="tpu", dynamic=False); on the CPU a counting
                     backend that runs the captured graph eagerly and counts compiles
  3 zero-copy QKV    .view() + torch.unbind(dim=2) instead of view + permute + unbind
  4 compact RoPE     [cos, sin] pairs and elementwise rotation instead of 2x2 matrices

Every rung starts from the same weights and the same batches as the baseline, so its loss curve and
final weights must match the baseline's: that is the parity check, run before any timing is
believed. Then each rung is measured:

  CPU smoke (--cpu-smoke): torch.profiler with the CPU activity counts, per training step, the aten
    ops dispatched, the materializing copies (aten::clone, which is what view-to-copy fallbacks such
    as reshape of a permuted tensor and .contiguous() call) and the bytes they copy, and the host
    reads of the loss (the record_function label HOST_READ). A counting backend checks that the
    compiled rungs compile once and never again. Wall-clock step times are printed, but a CPU says
    little about a TPU's step time; the counts are what carry over: a copy that the CPU makes in
    backward is a `copy` op in XProf on a TPU.
  TPU (no --cpu-smoke): bf16 weights on torch.device("tpu"); each rung's mean step time is taken
    the FLUX case study's way: warm-up steps, then timed steps dispatched back to back and one
    torch.accelerator.synchronize() after the last, with the profiler off. --profile-dir also
    captures a short trace per rung (TpuProfilerConfig, chapter 10) to open in XProf and confirm
    that the targeted signature is gone.

Also checked: the matmul dimensions against the MXU tile (multiples of 128; 256 is the TorchTitan
guide's safe choice across generations), and the global float32 matmul precision (the TorchTPU
default "medium" is 1 bf16 pass; "high" and "highest" are 3 and 6, book chapter 6).

Usage:
  python code/ch11_optimize/compare.py --cpu-smoke              # any machine, under a minute
  python code/ch11_optimize/compare.py                          # TPU VM with TorchTPU
  python code/ch11_optimize/compare.py --profile-dir /tmp/ch11_traces --hidden 1024 --seq 1024

Exit codes: 0 when every check passes, 1 when a check fails, 2 when the TPU path finds no TPU.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import naive  # noqa: E402
import optimized  # noqa: E402
from naive import HOST_READ, Model, ModelConfig  # noqa: E402

# A layout copy: aten::clone called by an op that falls back from a view to a copy.
COPY_OPS = ("aten::clone",)
COPY_PARENTS = ("aten::reshape", "aten::contiguous")
_DTYPE_BYTES = {torch.float32: 4, torch.bfloat16: 2, torch.float16: 2, torch.float64: 8}


@dataclass(frozen=True)
class Rung:
    name: str
    change: str
    zero_copy_qkv: bool = False
    compact_rope: bool = False
    log_every: int = 1
    compiled: bool = False


LADDER: tuple[Rung, ...] = (
    Rung("baseline", "naive, eager, .item() every step"),
    Rung("sync every 10", "read the loss every 10 steps", log_every=10),
    Rung("compile", "torch.compile(dynamic=False)", log_every=10, compiled=True),
    Rung("zero-copy QKV", "view + unbind(dim=2)", zero_copy_qkv=True, log_every=10, compiled=True),
    Rung("compact RoPE", "[cos, sin] elementwise rotation", zero_copy_qkv=True, compact_rope=True,
         log_every=10, compiled=True),
)


# ----------------------------------------------------------------------------------------------- #
# Device helpers (same pattern as chapter 10's capture.py)                                         #
# ----------------------------------------------------------------------------------------------- #

def tpu_available() -> bool:
    try:
        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu" and hasattr(torch, "tpu")


def synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize()


# ----------------------------------------------------------------------------------------------- #
# Building a rung                                                                                  #
# ----------------------------------------------------------------------------------------------- #

class CountingBackend:
    """A torch.compile backend that counts compiles and runs the captured graph as is (CPU only)."""

    def __init__(self) -> None:
        self.compiles = 0

    def __call__(self, gm: torch.fx.GraphModule, example_inputs: list[Any]) -> Callable[..., Any]:
        self.compiles += 1
        return gm.forward


@dataclass
class Built:
    rung: Rung
    model: Model
    fwd: Callable[[torch.Tensor], torch.Tensor]
    opt: torch.optim.Optimizer
    backend: CountingBackend | None = None


def build(rung: Rung, cfg: ModelConfig, state: dict[str, torch.Tensor], device: torch.device,
          dtype: torch.dtype, lr: float = 1e-2) -> Built:
    if rung.zero_copy_qkv or rung.compact_rope:
        model = optimized.optimized_model(cfg, zero_copy_qkv=rung.zero_copy_qkv,
                                          compact_rope=rung.compact_rope)
    else:
        model = naive.naive_model(cfg)
    model.load_state_dict(state)
    model = model.to(device=device, dtype=dtype)
    fwd: Callable[[torch.Tensor], torch.Tensor] = model
    backend = None
    if rung.compiled:
        torch._dynamo.reset()
        if device.type == "tpu":
            fwd = optimized.compile_model(model, device)
        else:
            backend = CountingBackend()
            fwd = optimized.compile_model(model, device, backend=backend)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    return Built(rung, model, fwd, opt, backend)


def make_batches(cfg: ModelConfig, n: int, *, batch: int, seq: int, device: torch.device,
                 dtype: torch.dtype, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randn(batch, seq, cfg.hidden, generator=g)
        y = torch.randn(batch, seq, cfg.hidden, generator=g)
        out.append((x.to(device=device, dtype=dtype), y.to(device=device, dtype=dtype)))
    return out


def run_loop(b: Built, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> list[float]:
    if b.rung.log_every == 1:
        return naive.train(b.fwd, b.opt, batches)
    return optimized.train(b.fwd, b.opt, batches, log_every=b.rung.log_every)


# ----------------------------------------------------------------------------------------------- #
# Parity                                                                                           #
# ----------------------------------------------------------------------------------------------- #

@dataclass
class Parity:
    loss_max_abs: float
    param_max_abs: float
    passed: bool
    message: str = ""


def parity(ref_losses: list[float], ref_params: dict[str, torch.Tensor], losses: list[float],
           model: torch.nn.Module, *, rtol: float, atol: float) -> Parity:
    """The rung's loss curve and final weights against the baseline's, with assert_close."""
    params = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    lr, lb = torch.tensor(ref_losses), torch.tensor(losses)
    loss_diff = (lr - lb).abs().max().item() if len(lr) == len(lb) else float("inf")
    pdiff = max((ref_params[k] - params[k]).abs().max().item() for k in ref_params)
    try:
        torch.testing.assert_close(lb, lr, rtol=rtol, atol=atol)
        for k in ref_params:
            torch.testing.assert_close(params[k], ref_params[k], rtol=rtol, atol=atol)
    except AssertionError as e:
        return Parity(loss_diff, pdiff, False, str(e).splitlines()[0])
    return Parity(loss_diff, pdiff, True)


# ----------------------------------------------------------------------------------------------- #
# Profiling on the CPU: op counts, copies, host reads                                              #
# ----------------------------------------------------------------------------------------------- #

@dataclass
class OpCounts:
    steps: int
    aten_ops: float                  # aten ops dispatched per step (all levels)
    copies: float                    # layout copies per step (aten::clone under reshape/contiguous)
    copy_bytes: float                # bytes those copies write, per step
    host_reads: float                # HOST_READ ranges per step
    item_calls: float                # aten::item per step
    top_copy_shapes: list[str] = field(default_factory=list)


def _shape_bytes(shapes: list[Any], dtype_bytes: int) -> int:
    if not shapes or not shapes[0]:
        return 0
    n = 1
    for s in shapes[0]:
        n *= int(s)
    return n * dtype_bytes


def profile_ops(b: Built, batches: list[tuple[torch.Tensor, torch.Tensor]], dtype: torch.dtype
                ) -> OpCounts:
    """Profiles len(batches) steps of the rung's own loop (its logging included) on the CPU."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True) as prof:
        run_loop(b, batches)
    n = len(batches)
    aten = copies = items = reads = 0
    copy_bytes = 0
    shapes: dict[str, int] = {}
    for e in prof.events():
        name = e.name
        if name.startswith("aten::"):
            aten += 1
        parent = e.cpu_parent.name if e.cpu_parent is not None else ""
        if name in COPY_OPS and parent in COPY_PARENTS:
            copies += 1
            nbytes = _shape_bytes(e.input_shapes, _DTYPE_BYTES.get(dtype, 4))
            copy_bytes += nbytes
            key = "x".join(str(s) for s in (e.input_shapes[0] if e.input_shapes else []))
            shapes[key] = shapes.get(key, 0) + 1
        if name == "aten::item":
            items += 1
        if name == HOST_READ:
            reads += 1
    top = [f"[{k}] x{v // n}" for k, v in sorted(shapes.items(), key=lambda kv: -kv[1])]
    return OpCounts(n, aten / n, copies / n, copy_bytes / n, reads / n, items / n, top[:3])


def wall_clock_ms(b: Built, batches: list[tuple[torch.Tensor, torch.Tensor]],
                  device: torch.device, warmup: int) -> float:
    """Mean step time, the FLUX case study's method: warm up, dispatch the timed steps back to
    back, synchronize once after the last, divide by the number of steps. Profiler off."""
    run_loop(b, batches[:warmup])
    synchronize(device)
    t0 = time.perf_counter()
    run_loop(b, batches[warmup:])
    synchronize(device)
    return (time.perf_counter() - t0) * 1e3 / max(1, len(batches) - warmup)


# ----------------------------------------------------------------------------------------------- #
# Static checks: MXU alignment and matmul precision                                                #
# ----------------------------------------------------------------------------------------------- #

def alignment_report(model: torch.nn.Module, multiple: int = 128) -> list[str]:
    """Linear layers whose weight dims are not multiples of `multiple` (padding on the MXU)."""
    bad = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            out_f, in_f = mod.weight.shape
            if out_f % multiple or in_f % multiple:
                bad.append(f"{name}: [{out_f}, {in_f}]")
    return bad


def precision_note() -> tuple[bool, str]:
    p = torch.get_float32_matmul_precision()
    passes = {"medium": 1, "high": 3, "highest": 6}.get(p, 0)
    return p == "medium", (f'float32 matmul precision "{p}": {passes} bf16 MXU pass(es) per float32 '
                           f'matmul on a TPU (TorchTPU\'s default is "medium", 1 pass)')


# ----------------------------------------------------------------------------------------------- #
# Runs                                                                                             #
# ----------------------------------------------------------------------------------------------- #

@dataclass
class RungResult:
    name: str
    change: str
    parity: Parity
    step_ms: float
    compiles: int | None = None
    ops: OpCounts | None = None
    rope_table_bytes: int = 0


def _check(ok: bool, msg: str, failures: list[str]) -> None:
    print(f"   [{'ok' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)


def run_ladder(device: torch.device, dtype: torch.dtype, cfg: ModelConfig, *, batch: int, seq: int,
               steps: int, warmup: int, profile_steps: int, rtol: float, atol: float,
               ladder: tuple[Rung, ...] = LADDER, profile_dir: Path | None = None
               ) -> list[RungResult]:
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in naive.naive_model(cfg).state_dict().items()}
    train_batches = make_batches(cfg, steps, batch=batch, seq=seq, device=device, dtype=dtype)
    time_batches = make_batches(cfg, warmup + steps, batch=batch, seq=seq, device=device,
                                dtype=dtype, seed=1)
    prof_batches = make_batches(cfg, profile_steps, batch=batch, seq=seq, device=device,
                                dtype=dtype, seed=2)

    results: list[RungResult] = []
    ref_losses: list[float] = []
    ref_params: dict[str, torch.Tensor] = {}
    for rung in ladder:
        # 1. Parity first: same weights, same batches, same number of steps as the baseline.
        b = build(rung, cfg, state, device, dtype)
        losses = run_loop(b, train_batches)
        synchronize(device)
        if not ref_losses:
            ref_losses = losses
            ref_params = {k: v.detach().float().cpu() for k, v in b.model.state_dict().items()}
        par = parity(ref_losses, ref_params, losses, b.model, rtol=rtol, atol=atol)
        compiles = b.backend.compiles if b.backend else None

        # 2. Then speed, on a fresh copy with the profiler off.
        b = build(rung, cfg, state, device, dtype)
        step_ms = wall_clock_ms(b, time_batches, device, warmup)

        # 3. Then the signature: on the CPU, counts from torch.profiler; on a TPU, a trace to read.
        ops = None
        if device.type == "cpu":
            ops = profile_ops(b, prof_batches, dtype)
        elif profile_dir is not None:
            capture_tpu_trace(b, prof_batches, profile_dir / rung.name.replace(" ", "_"))
        table = b.model.blocks[0].rope_table(seq, device)
        table_bytes = table.numel() * table.element_size()
        results.append(RungResult(rung.name, rung.change, par, step_ms, compiles, ops, table_bytes))
    return results


def capture_tpu_trace(b: Built, batches: list[tuple[torch.Tensor, torch.Tensor]], log_dir: Path
                      ) -> None:
    """A short XProf capture of one rung (chapter 10's pattern). Imported lazily: TPU only."""
    from torch.tpu.profiler import TpuProfilerConfig

    log_dir.mkdir(parents=True, exist_ok=True)
    run_loop(b, batches[:1])                      # warm-up stays out of the trace
    torch.accelerator.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.TPU],
        experimental_config=TpuProfilerConfig(run_dir=log_dir),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(log_dir)),
    ) as prof:
        for i, xy in enumerate(batches[1:]):
            with torch.profiler.record_function(f"train_step#{i}"):
                run_loop(b, [xy])
                torch.accelerator.synchronize()
            prof.step()
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=8))
    print(f"   trace: xprof --logdir={log_dir} --port=6006")


def print_table(results: list[RungResult], device: torch.device) -> None:
    base = results[0].step_ms
    print(f"\n{'rung':<16} {'change':<34} {'parity':<8} {'step ms':>8} {'vs base':>8}", end="")
    if results[0].ops is not None:
        print(f" {'aten ops':>9} {'copies':>7} {'copy KiB':>9} {'reads':>6} {'compiles':>9}"
              f" {'RoPE KiB':>9}")
    else:
        print()
    for r in results:
        ok = "ok" if r.parity.passed else "FAIL"
        line = f"{r.name:<16} {r.change:<34} {ok:<8} {r.step_ms:>8.2f} {base / r.step_ms:>7.2f}x"
        if r.ops is not None:
            c = "-" if r.compiles is None else str(r.compiles)
            line += (f" {r.ops.aten_ops:>9.0f} {r.ops.copies:>7.1f} {r.ops.copy_bytes / 1024:>9.0f}"
                     f" {r.ops.host_reads:>6.1f} {c:>9} {r.rope_table_bytes / 1024:>9.0f}")
        print(line)
    print("(counts are per training step; reads = host reads of the loss)")
    if device.type == "cpu":
        print("CPU step times say little about a TPU; the op, copy and read counts carry over.")


def run_cpu_smoke(cfg: ModelConfig, *, batch: int, seq: int, steps: int) -> dict[str, Any]:
    device, dtype = torch.device("cpu"), torch.float32
    print(f"== chapter 11 ladder on the CPU: depth {cfg.depth}, hidden {cfg.hidden}, "
          f"heads {cfg.heads} x {cfg.head_dim}, batch {batch}, seq {seq}, {steps} steps")
    results = run_ladder(device, dtype, cfg, batch=batch, seq=seq, steps=steps, warmup=2,
                         profile_steps=10, rtol=1.3e-6, atol=1e-5)
    print_table(results, device)
    by = {r.name: r for r in results}
    failures: list[str] = []
    print("\n== checks")
    _check(all(r.parity.passed for r in results),
           "every rung matches the baseline's loss curve and final weights (float32 assert_close)",
           failures)
    worst = max(max(r.parity.loss_max_abs, r.parity.param_max_abs) for r in results)
    print(f"        largest difference from the baseline: {worst:.2e}")
    b, s, c, z, o = (by[r.name] for r in LADDER)
    _check(b.ops.host_reads == 1.0 and s.ops.host_reads <= 0.1,
           f"host reads per step fall from {b.ops.host_reads:.1f} to {s.ops.host_reads:.1f} "
           f"after 'sync every 10'", failures)
    _check(all(r.compiles == 1 for r in (c, z, o)),
           "each compiled rung compiled exactly once over all its steps (no recompiles)", failures)
    _check(c.ops.copies > z.ops.copies,
           f"zero-copy QKV removes copies: {c.ops.copies:.1f} -> {z.ops.copies:.1f} per step "
           f"({c.ops.copy_bytes / 1024:.0f} -> {z.ops.copy_bytes / 1024:.0f} KiB)", failures)
    _check(2 * o.rope_table_bytes == z.rope_table_bytes,
           f"compact RoPE halves the rotary table: {z.rope_table_bytes / 1024:.0f} -> "
           f"{o.rope_table_bytes / 1024:.0f} KiB", failures)
    _check(o.ops.copies <= z.ops.copies, "compact RoPE adds no copies", failures)
    print(f"   [note] eager aten ops per step: {z.ops.aten_ops:.0f} -> {o.ops.aten_ops:.0f}; the "
          "elementwise rotation pays off when it is compiled and fused, not in eager op counts")
    ok_prec, msg = precision_note()
    print(f"   [{'ok' if ok_prec else 'note'}] {msg}")
    bad = alignment_report(naive.naive_model(cfg))
    _check(not bad, "every Linear dimension is a multiple of 128" +
           (f" (not: {', '.join(bad)})" if bad else ""), failures)
    print("\ncpu-smoke: " + ("OK" if not failures else f"FAILED ({len(failures)})"))
    return {"device": "cpu", "results": [asdict(r) for r in results], "failures": failures}


def run_tpu(cfg: ModelConfig, *, batch: int, seq: int, steps: int, warmup: int,
            profile_dir: Path | None) -> dict[str, Any]:
    device, dtype = torch.device("tpu"), torch.bfloat16
    print(f"== chapter 11 ladder on {device}: bf16, depth {cfg.depth}, hidden {cfg.hidden}, "
          f"heads {cfg.heads} x {cfg.head_dim}, batch {batch}, seq {seq}")
    # bf16 parity: eager and compiled programs may round in a different order (chapter 6), so the
    # tolerance is bf16's default rtol and a loose atol for the loss scale.
    results = run_ladder(device, dtype, cfg, batch=batch, seq=seq, steps=steps, warmup=warmup,
                         profile_steps=4, rtol=1.6e-2, atol=1e-3, profile_dir=profile_dir)
    print_table(results, device)
    failures: list[str] = []
    print("\n== checks")
    _check(all(r.parity.passed for r in results),
           "every rung matches the baseline within bf16 tolerances", failures)
    _check(results[-1].step_ms < results[0].step_ms,
           f"the optimized step is faster: {results[0].step_ms:.2f} -> {results[-1].step_ms:.2f} ms",
           failures)
    ok_prec, msg = precision_note()
    print(f"   [{'ok' if ok_prec else 'note'}] {msg}")
    bad = alignment_report(naive.naive_model(cfg))
    _check(not bad, "every Linear dimension is a multiple of 128" +
           (f" (not: {', '.join(bad)})" if bad else ""), failures)
    if profile_dir is not None:
        print(f"\nOpen the per-rung traces: xprof --logdir={profile_dir} --port=6006")
    return {"device": "tpu", "results": [asdict(r) for r in results], "failures": failures}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the ladder on the CPU")
    ap.add_argument("--hidden", type=int, default=None, help="model width (CPU 256, TPU 1024)")
    ap.add_argument("--heads", type=int, default=None, help="attention heads (CPU 2, TPU 8)")
    ap.add_argument("--depth", type=int, default=2, help="number of blocks")
    ap.add_argument("--batch", type=int, default=None, help="batch size (CPU 2, TPU 8)")
    ap.add_argument("--seq", type=int, default=None, help="sequence length (CPU 128, TPU 1024)")
    ap.add_argument("--steps", type=int, default=None, help="steps per rung (CPU 10, TPU 20)")
    ap.add_argument("--warmup", type=int, default=3, help="TPU: warm-up steps before timing")
    ap.add_argument("--profile-dir", default=None, help="TPU: capture one XProf trace per rung")
    ap.add_argument("--json", default=None, help="write the results to this JSON file")
    args = ap.parse_args(argv)

    tpu = not args.cpu_smoke
    cfg = ModelConfig(hidden=args.hidden or (1024 if tpu else 256),
                      heads=args.heads or (8 if tpu else 2), depth=args.depth)
    batch = args.batch or (8 if tpu else 2)
    seq = args.seq or (1024 if tpu else 128)
    steps = args.steps or (20 if tpu else 10)
    if args.cpu_smoke:
        res = run_cpu_smoke(cfg, batch=batch, seq=seq, steps=steps)
    else:
        if not tpu_available():
            print("No TPU found. Run with --cpu-smoke on a machine without TorchTPU.", file=sys.stderr)
            return 2
        pdir = Path(args.profile_dir) if args.profile_dir else None
        res = run_tpu(cfg, batch=batch, seq=seq, steps=steps, warmup=args.warmup, profile_dir=pdir)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str))
    return 0 if not res["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())

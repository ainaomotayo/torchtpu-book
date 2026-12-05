#!/usr/bin/env python3
"""Run one small model under each TorchTPU execution mode and compare them (chapter 4).

The modes (torch_tpu/docs/torchtpu_execution_model.md, torch_tpu/docs/api_reference.md):
  strict          EagerMode.DEFER_NEVER, the default. One op per executable, compiled at -O1.
  defer_and_fuse  EagerMode.DEFER_AND_FUSE, TORCH_TPU_DEFER_AND_FUSE=1. Ops stay deferred until a
                  materialization point or a detected loop, then compile together at -O2.
  debug           EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING, TORCH_TPU_LAUNCH_BLOCKING=1. Strict, but
                  the host waits for every op. For debugging only.
  compiled        torch.compile(..., backend="tpu"). One trace, one -O2 program per graph.

For each mode the script times two versions of the same step: one with Python control flow on a
device value (`if y.mean() > 0:`, a host sync) and one with the decision kept on the device
(`torch.where`). Both compute the same result.

Usage:
  python code/ch04_execution/modes.py --cpu-smoke    # runs anywhere, no TPU needed: runs the model
                                                     # eagerly on CPU, shows the host-sync rewrite
                                                     # gives identical results, and counts Dynamo
                                                     # graphs (graph break) and recompiles on CPU
  python code/ch04_execution/modes.py                # on a TPU VM with TorchTPU: one subprocess per
                                                     # mode and step version (mode selected by
                                                     # environment variable), prints
                                                     # first-call and steady-state times, XLA module
                                                     # counts, Dynamo graph counts and parity
  python code/ch04_execution/modes.py --in-process   # same, but switches modes inside one process
                                                     # with torch.tpu.set_eager_mode(...)

The same anti-pattern, its torch.where rewrite and a counting Dynamo backend appear in the sample
code at https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_01_torchtpu_execution_xprof_and_pallas.py
(step_with_host_sync, step_sync_free, CompileCounter).

Only APIs listed in torch_tpu/docs/public_apis.md or standard PyTorch are used. torch.tpu.EagerMode,
torch.tpu.eager_mode and torch.tpu.set_eager_mode are Experimental.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve()


# ------------------------------------------------------------------------------------------------
# The modes and how each one is selected
# ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Mode:
    name: str
    env: dict          # environment variables that select it at process start
    enum: str | None   # torch.tpu.EagerMode member that should be active (None: torch.compile)
    xla_level: str     # optimization level from torchtpu_execution_model.md
    compiled: bool = False


MODES = {
    "strict": Mode("strict", {}, "DEFER_NEVER", "-O1"),
    "defer_and_fuse": Mode("defer_and_fuse", {"TORCH_TPU_DEFER_AND_FUSE": "1"}, "DEFER_AND_FUSE", "-O2"),
    "debug": Mode("debug", {"TORCH_TPU_LAUNCH_BLOCKING": "1"}, "DEFER_NEVER_AND_LAUNCH_BLOCKING", "-O1"),
    # Eager glue around the compiled graph runs in the default (strict) mode.
    "compiled": Mode("compiled", {}, "DEFER_NEVER", "-O2", compiled=True),
}
DEFAULT_MODES = ("strict", "defer_and_fuse", "compiled")   # debug is slow on purpose; opt in
MODE_VARS = ("TORCH_TPU_DEFER_AND_FUSE", "TORCH_TPU_LAUNCH_BLOCKING")


def mode_env(mode: str, base: dict | None = None, dump_dir: str | Path | None = None) -> dict:
    """The environment for a child process that runs `mode`.

    TorchTPU reads these variables once, when the backend initializes during `import torch`, so they
    must be set before the process starts (torch_tpu/docs/api_reference.md, "Environment Variables").
    TORCH_TPU_LAUNCH_BLOCKING wins over TORCH_TPU_DEFER_AND_FUSE if both are set
    (csrc/eager/eager_mode.cc), so both are cleared first. `dump_dir` adds an XLA_FLAGS HLO dump,
    used to count the modules XLA compiles.
    """
    env = dict(os.environ if base is None else base)
    for var in MODE_VARS:
        env.pop(var, None)
    env.update(MODES[mode].env)
    if dump_dir is not None:
        env["XLA_FLAGS"] = f"--xla_dump_hlo_as_text --xla_dump_to={dump_dir}"
    return env


def count_dumped_modules(dump_dir: str | Path) -> int:
    """Number of `*after_optimizations.txt` files in an XLA dump directory: one per compiled module."""
    d = Path(dump_dir)
    return len(list(d.glob("*after_optimizations.txt"))) if d.is_dir() else 0


# ------------------------------------------------------------------------------------------------
# The model and the two step functions
# ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    batch: int = 8
    seq: int = 256
    dim: int = 1024
    hidden: int = 4096
    layers: int = 4


TPU_CONFIG = Config()
CPU_CONFIG = Config(batch=2, seq=16, dim=64, hidden=128, layers=2)


def build_model(cfg: Config):
    """A stack of identical pre-norm MLP blocks: repeated ops, as in a transformer."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(cfg.dim, eps=1e-6)
            self.up = nn.Linear(cfg.dim, cfg.hidden)
            self.down = nn.Linear(cfg.hidden, cfg.dim)

        def forward(self, x):
            return x + self.down(torch.nn.functional.gelu(self.up(self.norm(x)), approximate="tanh"))

    torch.manual_seed(0)
    return nn.Sequential(*[Block() for _ in range(cfg.layers)]).eval()


def make_input(cfg: Config):
    import torch

    g = torch.Generator().manual_seed(1)
    return torch.randn(cfg.batch, cfg.seq, cfg.dim, generator=g)


def gate_with_host_sync(y):
    """ANTI-PATTERN: Python control flow on a device value.

    `if y.mean() > 0:` needs a host bool, so the stream drains and one value is copied to the host.
    Under DeferAndFuse or torch.compile it also cuts the graph at this line.
    """
    if y.mean() > 0:
        y = y * 0.5
    return y


def gate_sync_free(y):
    """FIX: the same decision with torch.where, so it stays on the device and in the graph."""
    import torch

    return torch.where(y.mean() > 0, y * 0.5, y)


def step_with_host_sync(model, x):
    return gate_with_host_sync(model(x))


def step_sync_free(model, x):
    return gate_sync_free(model(x))


STEPS = {"host_sync": step_with_host_sync, "sync_free": step_sync_free}


class CompileCounter:
    """A torch.compile backend that counts the FX graphs Dynamo hands it, then delegates.

    One call per graph: a first trace, a piece of a function split by a graph break, or a recompile
    after a guard failure. Wraps "tpu" on a TPU and "eager" elsewhere.
    """

    def __init__(self, backend: str):
        self.backend = backend
        self.graphs = 0

    def __call__(self, gm, example_inputs):
        import torch

        self.graphs += 1
        return torch._dynamo.lookup_backend(self.backend)(gm, example_inputs)


def count_graphs(step, model, inputs, backend: str = "eager") -> int:
    """Compile `step` with dynamic=False, call it on each input, return how many graphs Dynamo built."""
    import torch

    torch._dynamo.reset()
    counter = CompileCounter(backend)
    fn = torch.compile(step, backend=counter, dynamic=False)
    with torch.no_grad():
        for x in inputs:
            fn(model, x)
    return counter.graphs


def fullgraph_rejects(step, model, x) -> str | None:
    """Return Dynamo's error type if `step` cannot be captured as one graph (fullgraph=True), else None."""
    import torch

    torch._dynamo.reset()
    try:
        with torch.no_grad():
            torch.compile(step, backend="eager", dynamic=False, fullgraph=True)(model, x)
    except Exception as e:   # torch._dynamo.exc.Unsupported on a data-dependent branch
        return type(e).__name__
    return None


# ------------------------------------------------------------------------------------------------
# Timing and parity
# ------------------------------------------------------------------------------------------------

def synchronize(device) -> None:
    import torch

    if device.type != "cpu":
        torch.accelerator.synchronize()


def timed(fn, device, warmup: int, steps: int):
    """(first_call_ms, steady_step_ms, last_output).

    The first call includes compilation on a cache miss. Steady state: dispatch `steps` calls back to
    back, then synchronize once, so device time is included without a sync inside the loop.
    """
    t0 = time.perf_counter()
    out = fn()
    synchronize(device)
    first = (time.perf_counter() - t0) * 1e3
    for _ in range(max(0, warmup - 1)):
        fn()
    synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        out = fn()
    synchronize(device)
    return first, (time.perf_counter() - t0) * 1e3 / steps, out


def max_abs_diff(a, b) -> float:
    return float((a.detach().to("cpu").double() - b.detach().to("cpu").double()).abs().max())


PARITY_RTOL = 1e-2   # between modes: same MXU precision, different fusion and optimization level
PARITY_ATOL = 1e-2


def parity_ok(out, ref) -> bool:
    import torch

    return bool(torch.allclose(out.detach().to("cpu").float(), ref.detach().to("cpu").float(),
                               rtol=PARITY_RTOL, atol=PARITY_ATOL))


# ------------------------------------------------------------------------------------------------
# TPU path
# ------------------------------------------------------------------------------------------------

def tpu_available() -> bool:
    try:
        import torch

        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu"


def eager_mode_ctx(mode: str):
    """torch.tpu.set_eager_mode(...) for an eager mode; a null context for compiled."""
    import torch

    m = MODES[mode]
    if m.compiled:
        return contextlib.nullcontext()
    return torch.tpu.set_eager_mode(getattr(torch.tpu.EagerMode, m.enum))


def run_variant(mode: str, variant: str, out_dir: Path, cfg: Config = TPU_CONFIG, warmup: int = 3,
                steps: int = 20, switch_in_process: bool = False) -> dict:
    """Run one step version under `mode` on the TPU; save its output; return timings and counts."""
    import torch

    m = MODES[mode]
    device = torch.device("tpu")
    model = build_model(cfg).to(device)
    x = make_input(cfg).to(device)
    ctx = eager_mode_ctx(mode) if switch_in_process else contextlib.nullcontext()
    row: dict = {"mode": mode, "variant": variant}
    with ctx:
        active = torch.tpu.eager_mode
        row["eager_mode"] = str(active)
        row["eager_mode_ok"] = active == getattr(torch.tpu.EagerMode, m.enum)
        counter = None
        fn = STEPS[variant]
        if m.compiled:
            torch._dynamo.reset()
            counter = CompileCounter("tpu")
            fn = torch.compile(fn, backend=counter, dynamic=False)

        def call():
            with torch.no_grad():
                return fn(model, x)

        first, steady, out = timed(call, device, warmup, steps)
        row["first_ms"] = first
        row["steady_ms"] = steady
        row["dynamo_graphs"] = counter.graphs if counter else None
        torch.save(out.detach().to("cpu"), out_dir / f"{mode}_{variant}.pt")
    return row


def child_main(mode: str, variant: str, out_dir: Path) -> int:
    if not tpu_available():
        print("child: no TPU", file=sys.stderr)
        return 2
    row = run_variant(mode, variant, out_dir)
    (out_dir / f"{mode}_{variant}.json").write_text(json.dumps(row))
    return 0


def run_all(modes, out_dir: Path, in_process: bool) -> list[dict]:
    """One row per (mode, variant). By default each pair runs in its own process, so the XLA dump
    and the tier-1 compilation cache start empty and the module count belongs to that pair alone."""
    rows = []
    for mode in modes:
        for variant in STEPS:
            if in_process:
                row = run_variant(mode, variant, out_dir, switch_in_process=True)
                row["xla_modules"] = None   # one process, one cache: counts are not separable
            else:
                dump = out_dir / f"hlo_{mode}_{variant}"
                cmd = [sys.executable, str(HERE), "--child", mode, "--variant", variant, "--out-dir", str(out_dir)]
                r = subprocess.run(cmd, env=mode_env(mode, dump_dir=dump), capture_output=True, text=True)
                if r.returncode != 0:
                    print(r.stdout + r.stderr)
                    raise SystemExit(f"mode {mode} ({variant}) failed")
                row = json.loads((out_dir / f"{mode}_{variant}.json").read_text())
                row["xla_modules"] = count_dumped_modules(dump)
            rows.append(row)
    return rows


def parity_report(rows, out_dir: Path) -> tuple[list[str], bool]:
    """Compare every output with Strict's sync-free output (or the first row's, if Strict was not run)."""
    import torch

    ref_name = "strict_sync_free" if any(r["mode"] == "strict" and r["variant"] == "sync_free" for r in rows) \
        else f"{rows[0]['mode']}_{rows[0]['variant']}"
    ref = torch.load(out_dir / f"{ref_name}.pt")
    lines, ok = [], True
    for row in rows:
        out = torch.load(out_dir / f"{row['mode']}_{row['variant']}.pt")
        good = parity_ok(out, ref)
        ok &= good
        lines.append(f"  {row['mode']:15s} {row['variant']:10s} max|diff| vs {ref_name} = "
                     f"{max_abs_diff(out, ref):.2e}  {'OK' if good else 'MISMATCH'}")
    return lines, ok


def print_table(rows) -> None:
    def fmt(v, spec):
        return "n/a" if v is None else format(v, spec)

    print(f"{'mode':15s} {'variant':10s} {'first call':>11s} {'steady':>9s} {'Dynamo graphs':>14s} "
          f"{'XLA modules':>12s}")
    for r in rows:
        print(f"{r['mode']:15s} {r['variant']:10s} {fmt(r['first_ms'], '9.1f')}ms "
              f"{fmt(r['steady_ms'], '7.2f')}ms {fmt(r['dynamo_graphs'], 'd'):>14s} "
              f"{fmt(r['xla_modules'], 'd'):>12s}")


def tpu_main(modes, out_dir: Path | None, in_process: bool) -> int:
    if not tpu_available():
        print("modes.py needs a TPU with TorchTPU installed ('tpu' must be the current accelerator).")
        print("On a laptop, run: python code/ch04_execution/modes.py --cpu-smoke")
        return 2
    out_dir = Path(out_dir or tempfile.mkdtemp(prefix="ch04_modes_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = run_all(modes, out_dir, in_process)
    bad = sorted({r["mode"] for r in rows if not r["eager_mode_ok"]})
    print_table(rows)
    print("\nXLA modules: *after_optimizations.txt files in that run's XLA_FLAGS dump (one per compiled module).")
    print("Parity (allclose rtol=%g atol=%g):" % (PARITY_RTOL, PARITY_ATOL))
    lines, ok = parity_report(rows, out_dir)
    print("\n".join(lines))
    if bad:
        print(f"WRONG EAGER MODE ACTIVE in: {bad} (were the variables set before import torch?)")
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\nresults in {out_dir}")
    return 0 if ok and not bad else 1


# ------------------------------------------------------------------------------------------------
# CPU smoke path
# ------------------------------------------------------------------------------------------------

def cpu_smoke() -> int:
    import torch

    print("CPU SMOKE: checks logic only. Execution modes, XLA modules and TPU timings need a TPU.\n")
    print(f"{'mode':15s} {'select with':42s} {'EagerMode':32s} XLA")
    for m in MODES.values():
        how = 'torch.compile(fn, backend="tpu")' if m.compiled else (
            " ".join(f"{k}={v}" for k, v in m.env.items()) or "nothing (default)")
        print(f"{m.name:15s} {how:42s} {(m.enum if not m.compiled else 'n/a (eager glue: ' + m.enum + ')'):32s} {m.xla_level}")

    cfg = CPU_CONFIG
    model = build_model(cfg)
    x = make_input(cfg)
    with torch.no_grad():
        y = model(x)
    print(f"\n1. Model runs eagerly on CPU: {cfg.layers} blocks, input {tuple(x.shape)} -> output {tuple(y.shape)}")

    same = []
    for sign, label in ((1.0, "mean > 0, halves"), (-1.0, "mean <= 0, passes through")):
        t = sign * (y.abs() + 0.1)
        a, b = gate_with_host_sync(t), gate_sync_free(t)
        same.append(torch.equal(a, b))
        print(f"2. host-sync if vs torch.where, branch '{label}': {'identical' if same[-1] else 'DIFFERENT'}")
    with torch.no_grad():
        full = torch.equal(step_with_host_sync(model, x), step_sync_free(model, x))
    print(f"   full step, host-sync vs torch.where: {'identical' if full else 'DIFFERENT'}")

    g_sync = count_graphs(step_with_host_sync, model, [x])
    g_free = count_graphs(step_sync_free, model, [x])
    err = fullgraph_rejects(step_with_host_sync, model, x)
    print(f"3. Dynamo graphs, one call: host-sync step = {g_sync} (graph break at the if), "
          f"torch.where step = {g_free}")
    print(f"   fullgraph=True on the host-sync step: {'rejected (' + err + ')' if err else 'accepted'}")

    sizes = [2, 4, 6]
    shapes = [torch.randn(b, cfg.seq, cfg.dim) for b in sizes]
    g_shapes = count_graphs(step_sync_free, model, shapes)
    g_same = count_graphs(step_sync_free, model, [x, x.clone(), x * 2])
    print(f"4. Recompiles with dynamic=False: batch sizes {sizes} -> {g_shapes} graphs; "
          f"same shape three times -> {g_same} graph (chapter 7)")

    ok = all(same) and full and g_sync > g_free == 1 and err is not None and g_shapes == len(sizes) and g_same == 1
    print("\nCPU smoke " + ("passed." if ok else "FAILED."))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the CPU checks (no TPU needed)")
    ap.add_argument("--modes", default=",".join(DEFAULT_MODES),
                    help=f"comma-separated subset of {','.join(MODES)} (default: {','.join(DEFAULT_MODES)})")
    ap.add_argument("--in-process", action="store_true",
                    help="switch modes with torch.tpu.set_eager_mode in one process instead of one process per mode")
    ap.add_argument("--out-dir", default=None, help="where outputs, dumps and summary.json go")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--variant", default="sync_free", choices=list(STEPS), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        return cpu_smoke()
    if args.child:
        return child_main(args.child, args.variant, Path(args.out_dir))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        ap.error(f"unknown modes: {unknown}")
    return tpu_main(modes, args.out_dir, args.in_process)


if __name__ == "__main__":
    sys.exit(main())

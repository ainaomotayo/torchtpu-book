#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Port a small custom PyTorch model to TorchTPU and prove the port (chapter 9).

The model is a pre-norm transformer block (RMSNorm, attention through
F.scaled_dot_product_attention, a GELU MLP) trained with AdamW: the shape of most models people
port. The script applies the chapter's checklist and then runs the three checks that decide
whether a port worked:

  1. parity   the ported model's forward outputs and gradients match a CPU float32 reference.
              Like with like: float32 on the TPU under Precision.HIGHEST against float32 on the CPU
              (torch_tpu/docs/numerical_precision.md, book chapter 6). The gate is also run on a
              deliberately broken port (a 1% error in one weight) to show that it fails.
  2. compiles after warm-up, the compiled step compiles nothing new: a counting backend sees no
              new graphs, and the steps run under torch.compiler.set_stance("fail_on_recompile"),
              which turns any recompile into an error (book chapter 7).
  3. step time  the compiled step's warm time against a baseline: by default the same step in the
              TPU's default eager mode, or a number you pass with --baseline-ms (for example the
              step time of the GPU version you are replacing).

Only standard PyTorch and torch.accelerator / torch.tpu APIs from torch_tpu/docs/api_reference.md
are used.

Parts of this module derive from code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py
(Apache 2.0; see NOTICE).

Usage:
  python code/ch09_porting/port_model.py --cpu-smoke      # any machine: runs every check on the
                                                         # CPU (the "device" side is the CPU too,
                                                         # backend "eager"), so it checks the logic
                                                         # and the gates, not TPU numerics or speed
  python code/ch09_porting/port_model.py                  # TPU VM: parity on tpu, compile count,
                                                         # eager vs compiled step time
  python code/ch09_porting/port_model.py --baseline-ms 4.2 --json report.json

Exit codes: 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import statistics
import sys
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch import nn


# --------------------------------------------------------------------------------------------- #
# Device: the only lines a port strictly needs                                                   #
# --------------------------------------------------------------------------------------------- #

def tpu_available() -> bool:
    """True when TorchTPU is installed and a TPU is the current accelerator."""
    try:
        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu" and hasattr(torch, "tpu")


def pick_device(force_cpu: bool = False) -> torch.device:
    return torch.device("tpu") if tpu_available() and not force_cpu else torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Waits for queued device work (no-op on the CPU). Use it before reading a clock."""
    if device.type != "cpu":
        torch.accelerator.synchronize()


# --------------------------------------------------------------------------------------------- #
# The model being ported                                                                         #
# --------------------------------------------------------------------------------------------- #

class TinyBlock(nn.Module):
    """Pre-norm attention + MLP block. Already TPU-friendly: no .cuda(), no host syncs, a
    zero-copy view + unbind QKV split, static shapes."""

    def __init__(self, hidden: int = 128, num_heads: int = 4, mlp_ratio: int = 4):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, hidden // num_heads
        self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.norm2 = nn.RMSNorm(hidden, eps=1e-6)
        self.fc1 = nn.Linear(hidden, mlp_ratio * hidden)
        self.fc2 = nn.Linear(mlp_ratio * hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, _ = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, length, 3, self.num_heads, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in torch.unbind(qkv, dim=2))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, length, -1))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


def make_batches(n: int, batch: int, seq: int, hidden: int, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Fixed-shape synthetic batches, generated on the CPU from a seed (identical on every run)."""
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(batch, seq, hidden, generator=g), torch.randn(batch, seq, hidden, generator=g))
            for _ in range(n)]


# --------------------------------------------------------------------------------------------- #
# Check 1: parity against a CPU reference                                                        #
# --------------------------------------------------------------------------------------------- #

@dataclasses.dataclass
class ParityReport:
    passed: bool
    device: str
    tensors_compared: int
    max_abs_diff: float
    max_rel_diff: float
    message: str = ""


def _clone_to(obj: Any, device: torch.device, requires_grad: bool) -> Any:
    def move(t):
        if not isinstance(t, torch.Tensor):
            return t
        out = t.detach().to(device).clone()
        if out.is_floating_point():
            out.requires_grad_(requires_grad)
        return out
    return pytree.tree_map(move, obj)


def parity(model: nn.Module, inputs: tuple, device: torch.device, *, atol: float = 1e-5,
           rtol: float = 1.3e-6, check_grads: bool = True,
           candidate: nn.Module | None = None) -> ParityReport:
    """Runs `model` on the CPU and `candidate` (default: a copy of `model`) on `device`; compares
    outputs and, with check_grads, input and parameter gradients of sum(outputs).

    float32 on a TPU runs under torch.tpu.precision(Precision.HIGHEST), so the comparison is like
    with like. For a bf16 port, compare against a bf16 CPU run with bf16 tolerances instead.
    """
    candidate = candidate if candidate is not None else model
    sides = []
    for dev, mod in ((torch.device("cpu"), model), (device, candidate)):
        m = copy.deepcopy(mod).to(dev)
        args = _clone_to(inputs, dev, check_grads)
        ctx = (torch.tpu.precision(torch.tpu.Precision.HIGHEST)
               if dev.type == "tpu" else _nullcontext())
        with ctx:
            out = m(*args)
            if check_grads:
                out.float().sum().backward()
        grads = [a.grad for a in args if isinstance(a, torch.Tensor) and a.grad is not None]
        grads += [p.grad for p in m.parameters() if p.grad is not None] if check_grads else []
        synchronize(dev)
        sides.append([out] + grads)
    cpu_side, dev_side = sides
    max_abs = max_rel = 0.0
    messages = []
    for a, b in zip(cpu_side, dev_side):
        a, b = a.detach(), b.detach().cpu()
        diff = (a.double() - b.double()).abs()
        max_abs = max(max_abs, diff.max().item())
        max_rel = max(max_rel, (diff / (a.double().abs() + 1e-12)).max().item())
        try:
            torch.testing.assert_close(b, a, atol=atol, rtol=rtol)
        except AssertionError as e:
            messages.append(str(e).strip().splitlines()[0])
    return ParityReport(not messages and len(cpu_side) == len(dev_side), str(device), len(cpu_side),
                        max_abs, max_rel, "; ".join(messages[:2]))


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def broken_copy(model: nn.Module, scale: float = 1.01) -> nn.Module:
    """A copy of `model` with one weight off by `scale`: the kind of bug a port can introduce
    (a wrong dtype cast, a dropped scale factor). The parity gate must reject it."""
    bad = copy.deepcopy(model)
    with torch.no_grad():
        bad.fc2.weight.mul_(scale)
    return bad


# --------------------------------------------------------------------------------------------- #
# Check 2: no recompiles after warm-up                                                           #
# --------------------------------------------------------------------------------------------- #

class CompileCounter:
    """torch.compile backend that counts the graphs Dynamo hands it, then delegates.

    Wraps "tpu" on a TPU and "eager" elsewhere. It sees Dynamo captures only, not compiles the
    TorchTPU backend does inside a graph (per bucket, or for a new on-device layout), so on a TPU
    read it together with the per-step times.
    """

    def __init__(self, backend: str):
        self.backend = backend
        self.count = 0

    def __call__(self, gm: torch.fx.GraphModule, example_inputs: list[Any]):
        self.count += 1
        return torch._dynamo.lookup_backend(self.backend)(gm, example_inputs)


def make_train_step(model: nn.Module, opt: torch.optim.Optimizer,
                    forward: Callable[[torch.Tensor], torch.Tensor]) -> Callable:
    """One training step with no host sync inside: the loss stays on the device."""
    def step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = F.mse_loss(forward(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss.detach()
    return step


@dataclasses.dataclass
class RunReport:
    label: str
    first_step_ms: float
    warm_step_ms: float            # median of the steps after warm-up
    compiles_at_warmup: int | None
    compiles_after_warmup: int | None
    recompile_error: str = ""


def run_steps(device: torch.device, batches: list, *, compiled: bool, warmup: int = 3,
              hidden: int = 128, seed: int = 0, fail_on_recompile: bool = True) -> RunReport:
    """Trains a fresh TinyBlock on `batches`; times each step with a synchronize before the clock.

    compiled=True wraps the forward in torch.compile with a counting backend ("tpu" on a TPU,
    "eager" on the CPU) and, after `warmup` steps, runs under fail_on_recompile.
    """
    torch.manual_seed(seed)
    model = TinyBlock(hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    counter = None
    forward: Callable = model
    if compiled:
        torch._dynamo.reset()
        counter = CompileCounter("tpu" if device.type == "tpu" else "eager")
        forward = torch.compile(model, backend=counter, dynamic=False)
    step = make_train_step(model, opt, forward)
    times, at_warmup, err = [], None, ""
    for i, (x, y) in enumerate(batches):
        x, y = x.to(device), y.to(device)
        if i == warmup and counter is not None:
            at_warmup = counter.count
        stance = (torch.compiler.set_stance("fail_on_recompile")
                  if compiled and fail_on_recompile and i >= warmup else _nullcontext())
        synchronize(device)
        t0 = time.perf_counter()
        try:
            with stance:
                step(x, y)
        except RuntimeError as e:          # a recompile after warm-up
            err = str(e).splitlines()[0]
            break
        synchronize(device)
        times.append((time.perf_counter() - t0) * 1e3)
    warm = times[warmup:] or times[-1:]
    return RunReport("compiled" if compiled else "eager", times[0] if times else math.nan,
                     statistics.median(warm) if warm else math.nan, at_warmup,
                     None if counter is None else counter.count, err)


# --------------------------------------------------------------------------------------------- #
# Driver                                                                                         #
# --------------------------------------------------------------------------------------------- #

def run_all(device: torch.device, *, batch: int = 4, seq: int = 64, hidden: int = 128, steps: int = 12,
            warmup: int = 3, baseline_ms: float | None = None, slack: float = 0.05) -> dict[str, Any]:
    on_tpu = device.type == "tpu"
    torch.manual_seed(0)
    ref = TinyBlock(hidden)
    x = make_batches(1, batch, seq, hidden, seed=1)[0][0]
    good = parity(ref, (x,), device)
    bad = parity(ref, (x,), device, candidate=broken_copy(ref))

    batches = make_batches(steps, batch, seq, hidden)
    eager = run_steps(device, batches, compiled=False, warmup=warmup, hidden=hidden)
    comp = run_steps(device, batches, compiled=True, warmup=warmup, hidden=hidden)
    base = baseline_ms if baseline_ms is not None else eager.warm_step_ms
    checks = {
        "parity": good.passed,
        "parity_rejects_bug": not bad.passed,
        "no_recompiles_after_warmup": (not comp.recompile_error
                                       and comp.compiles_after_warmup == comp.compiles_at_warmup),
        # On the CPU the "compiled" side runs Dynamo + the eager backend, so its time says nothing
        # about a TPU; the step-time check is only enforced on a TPU.
        "step_time": (comp.warm_step_ms <= base * (1 + slack)) if on_tpu else None,
    }
    return {"device": str(device), "parity": dataclasses.asdict(good),
            "parity_broken_port": dataclasses.asdict(bad), "eager": dataclasses.asdict(eager),
            "compiled": dataclasses.asdict(comp), "baseline_ms": base,
            "baseline_source": "--baseline-ms" if baseline_ms is not None else "eager on the same device",
            "checks": checks, "passed": all(v for v in checks.values() if v is not None)}


def print_report(r: dict[str, Any]) -> None:
    on_cpu = r["device"] == "cpu"
    print(f"device: {r['device']}" + ("  (CPU FALLBACK: checks logic and gates only, not TPU numerics"
                                       " or speed)" if on_cpu else ""))
    p, b = r["parity"], r["parity_broken_port"]
    print(f"1. parity vs CPU float32 ({p['tensors_compared']} tensors: output + gradients):"
          f" {'PASS' if p['passed'] else 'FAIL'}  max|diff| {p['max_abs_diff']:.2e}")
    print(f"   same gate, port with a 1% weight bug:  {'FAIL (caught)' if not b['passed'] else 'PASS (missed!)'}"
          f"  max|diff| {b['max_abs_diff']:.2e}")
    c = r["compiled"]
    print(f"2. compiles: {c['compiles_at_warmup']} during warm-up, {c['compiles_after_warmup']} after"
          f" {'(no recompiles)' if r['checks']['no_recompiles_after_warmup'] else '(RECOMPILED)'}"
          + (f"  {c['recompile_error']}" if c["recompile_error"] else ""))
    e = r["eager"]
    print(f"3. step time: eager first {e['first_step_ms']:.1f} ms, warm {e['warm_step_ms']:.2f} ms;"
          f" compiled first {c['first_step_ms']:.1f} ms, warm {c['warm_step_ms']:.2f} ms;"
          f" baseline {r['baseline_ms']:.2f} ms ({r['baseline_source']})")
    st = r["checks"]["step_time"]
    print("   step-time check: " + ("not enforced on the CPU" if st is None else ("PASS" if st else "FAIL")))
    print("PORT CHECK: " + ("PASS" if r["passed"] else "FAIL"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run on the CPU even if a TPU is present")
    ap.add_argument("--baseline-ms", type=float, default=None, help="step time to beat, in ms")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--json", default=None, help="write the report as JSON to this path")
    args = ap.parse_args(argv)
    device = pick_device(force_cpu=args.cpu_smoke)
    r = run_all(device, steps=args.steps, warmup=args.warmup, baseline_ms=args.baseline_ms)
    print_report(r)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=2)
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

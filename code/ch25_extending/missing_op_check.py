#!/usr/bin/env python3
"""Find the ATen ops a model needs that torch_tpu does not register, on a laptop (chapter 25).

A TPU tensor dispatches every ATen op to the `PrivateUse1` key, which torch_tpu renames to
"tpu". An op with no kernel there lands in torch_tpu's catch-all `TpuMissingOpFallback`
(csrc/eager/tpu_aten_kernels.cc), which by default raises

    NotImplementedError: operator 'aten::<op>' is not implemented for TPU. Please file a
    feature request

and, only when the internal `torch_tpu._internal.execution_mode.enable_cpu_fallback` is set,
logs "Falling back to CPU" and runs the op on the host instead. Either way you would rather know
before you book a TPU. This script traces a model's forward (and optionally backward) to ATen
ops on the CPU with `torch.fx.experimental.proxy_tensor.make_fx`, and checks each one against a
list of registered ops.

Each traced op gets one status:

  registered   the op itself is in the list.
  via_out      the op is a functional or in-place variant whose kernel PyTorch builds from an
               out= variant (it has a CompositeExplicitAutogradNonFunctional kernel), and an
               out= overload of the same op is registered. Most torch_tpu registrations are out=
               variants (`abs.out`, `add.out`, `xlogy.OutTensor`) for this reason.
  composite    the op has a CompositeExplicitAutograd kernel, so it decomposes into other ops on
               the TPU (view ops such as `t` and `expand` are here). Its pieces are not traced
               here; the TPU run is the final check.
  missing      none of the above: the TPU would raise the NotImplementedError above.

The list of registered ops comes from one of:

  * `--dump-registrations FILE` on a TPU host with torch_tpu installed: writes
    `torch._C._dispatch_get_registrations_for_dispatch_key("PrivateUse1")`, the call torch_tpu's
    tests/native_functions_test.py uses. This is the authority.
  * data/torch_tpu_privateuse1_aten_ops.txt: what registrations_from_source.py read from a
    torch_tpu checkout (commit f2aa01706, 685 ops). Good enough to plan, not to sign off.

`torch._C._dispatch_*` and `torch._C._jit_get_schemas_for_operator` are private PyTorch APIs;
this script was checked against torch 2.15.0.

Usage:
  python code/ch25_extending/missing_op_check.py --cpu-smoke
  python code/ch25_extending/missing_op_check.py --demo-model --backward \
      --supported code/ch25_extending/data/torch_tpu_privateuse1_aten_ops.txt
  # On a TPU VM, to get the authoritative list:
  python code/ch25_extending/missing_op_check.py --dump-registrations tpu_ops.txt

Exit status: 0 when nothing is missing, 1 when an op is missing (so it can gate CI), 2 on usage
errors.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch.fx.experimental.proxy_tensor import make_fx

HERE = Path(__file__).resolve().parent
DEFAULT_SUPPORTED = HERE / "data" / "torch_tpu_privateuse1_aten_ops.txt"

STATUSES = ("registered", "via_out", "composite", "missing")


# ---- names ----------------------------------------------------------------------------------

def op_name(target: Any) -> str | None:
    """`torch.ops.aten.add.Tensor` -> 'aten::add.Tensor'; `...gelu.default` -> 'aten::gelu'."""
    if not isinstance(target, torch._ops.OpOverload):
        return None
    ns, rest = target.name().split("::", 1)      # name() is 'aten::add.Tensor' or 'aten::gelu'
    return f"{ns}::{rest}"


def _split(op: str) -> tuple[str, str]:
    """'aten::add.Tensor' -> ('aten::add', 'Tensor'); 'aten::gelu' -> ('aten::gelu', '')."""
    ns, rest = op.split("::", 1)
    base, _, overload = rest.partition(".")
    return f"{ns}::{base}", overload


def _full(base: str, overload: str) -> str:
    return f"{base}.{overload}" if overload else base


# ---- the list of registered ops ---------------------------------------------------------------

def load_supported(path: Path | str) -> frozenset[str]:
    """One op per line, `aten::` optional, '#' comments and blank lines ignored."""
    ops = set()
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        ops.add(line if "::" in line else f"aten::{line}")
    return frozenset(ops)


def runtime_registrations(key: str = "PrivateUse1") -> list[str]:
    """ATen ops with a kernel registered directly for `key` in this process."""
    regs = torch._C._dispatch_get_registrations_for_dispatch_key(key)
    return sorted(r for r in regs if r.startswith("aten::"))


# ---- tracing ------------------------------------------------------------------------------------

def trace_aten_ops(model: torch.nn.Module, example_inputs: tuple[torch.Tensor, ...],
                   backward: bool = False) -> Counter:
    """Count the ATen ops the model reaches the backend with, after CompositeImplicit decomposition."""
    params = [p for p in model.parameters() if p.requires_grad]

    def step(*xs: torch.Tensor):
        out = model(*xs)
        if not backward:
            return out
        loss = out.float().sum()
        return out, torch.autograd.grad(loss, params)

    gm = make_fx(step)(*example_inputs)
    ops: Counter = Counter()
    for node in gm.graph.nodes:
        if node.op == "call_function":
            name = op_name(node.target)
            if name is not None:
                ops[name] += 1
    return ops


# ---- classification ------------------------------------------------------------------------------

def _has_kernel(op: str, key: str) -> bool:
    try:
        return bool(torch._C._dispatch_has_kernel_for_dispatch_key(op, key))
    except RuntimeError:
        return False


def out_overloads(op: str) -> list[str]:
    """Every overload of `op`'s base name whose schema has an out= argument."""
    base, _ = _split(op)
    found = []
    for schema in torch._C._jit_get_schemas_for_operator(base):
        if any(a.is_out for a in schema.arguments):
            found.append(_full(base, schema.overload_name))
    return sorted(found)


@dataclass(frozen=True)
class OpStatus:
    op: str
    count: int
    status: str
    detail: str = ""


def classify(op: str, supported: Iterable[str]) -> tuple[str, str]:
    supported = supported if isinstance(supported, (set, frozenset)) else frozenset(supported)
    if op in supported:
        return "registered", ""
    if _has_kernel(op, "CompositeExplicitAutogradNonFunctional"):
        outs = out_overloads(op)
        hit = sorted((o for o in outs if o in supported), key=lambda o: (_split(o)[1] != "out", o))
        if hit:
            return "via_out", hit[0]
        return "missing", "needs one of: " + (", ".join(outs) if outs else "an out= overload")
    if _has_kernel(op, "CompositeExplicitAutograd") or _has_kernel(op, "CompositeImplicitAutograd"):
        return "composite", "decomposes on the backend"
    return "missing", ""


def check(ops: Counter, supported: Iterable[str]) -> list[OpStatus]:
    supported = frozenset(supported)
    rows = []
    for op, n in sorted(ops.items()):
        status, detail = classify(op, supported)
        rows.append(OpStatus(op, n, status, detail))
    return rows


def report(rows: list[OpStatus], title: str = "") -> str:
    width = max([len(r.op) for r in rows] + [10])
    lines = [title] if title else []
    lines.append(f"{'op':<{width}}  {'calls':>5}  status      detail")
    order = {s: i for i, s in enumerate(("missing", "composite", "via_out", "registered"))}
    for r in sorted(rows, key=lambda r: (order[r.status], r.op)):
        lines.append(f"{r.op:<{width}}  {r.count:>5}  {r.status:<10}  {r.detail}")
    totals = Counter(r.status for r in rows)
    lines.append("summary: " + ", ".join(f"{s} {totals.get(s, 0)}" for s in STATUSES))
    return "\n".join(lines)


# ---- a model with two real gaps ---------------------------------------------------------------------

class DemoBlock(torch.nn.Module):
    """A small block that uses two ops torch_tpu lists as unregistered (tests/native_functions_data.py):
    `logaddexp.out` (the ring-attention LSE merge SGLang-TorchTPU patches around) and
    `linalg_matrix_exp` (the op torch_tpu's own tpu_errors_test.py uses to show the error)."""

    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(d, d)
        self.norm = torch.nn.LayerNorm(d)
        self.skew = torch.nn.Parameter(0.01 * torch.randn(d, d, generator=torch.Generator().manual_seed(1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(torch.nn.functional.gelu(self.fc(x)))
        lse = torch.logaddexp(h, 0.5 * h)                      # merge two log-sum-exp halves
        rot = torch.linalg.matrix_exp(self.skew - self.skew.T)   # exp(skew-symmetric) is a rotation
        return torch.softmax(lse @ rot, dim=-1)


def demo_inputs(d: int = 8) -> tuple[torch.Tensor, ...]:
    return (torch.randn(4, d, generator=torch.Generator().manual_seed(0)),)


# ---- CLI ------------------------------------------------------------------------------------------

def cpu_smoke() -> int:
    supported = load_supported(DEFAULT_SUPPORTED)
    model = DemoBlock()
    rows = check(trace_aten_ops(model, demo_inputs(), backward=True), supported)
    print(report(rows, f"DemoBlock forward + backward vs {DEFAULT_SUPPORTED.name} ({len(supported)} ops)"))
    status = {r.op: r.status for r in rows}
    assert status["aten::logaddexp"] == "missing", status
    assert status["aten::linalg_matrix_exp"] == "missing", status
    assert status["aten::gelu"] == "registered"
    assert status["aten::add.Tensor"] == "via_out"
    assert status["aten::t"] == "composite"
    assert sum(s == "missing" for s in status.values()) == 2, status
    # A model without the two gaps comes back clean.
    clean = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.GELU(), torch.nn.LayerNorm(8))
    clean_rows = check(trace_aten_ops(clean, demo_inputs(), backward=True), supported)
    assert not [r for r in clean_rows if r.status == "missing"], report(clean_rows)
    print("clean model (Linear, GELU, LayerNorm, fwd+bwd): 0 missing")
    print("cpu-smoke: OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check a model's ATen ops against torch_tpu's registrations.")
    ap.add_argument("--cpu-smoke", action="store_true", help="check the demo model, assert the known gaps")
    ap.add_argument("--demo-model", action="store_true", help="check DemoBlock")
    ap.add_argument("--backward", action="store_true", help="trace the backward pass too")
    ap.add_argument("--supported", type=Path, default=DEFAULT_SUPPORTED,
                    help="file of registered ops, one per line (default: the source-derived list)")
    ap.add_argument("--dump-registrations", type=Path, metavar="FILE",
                    help="on a TPU host: write this process's PrivateUse1 ATen registrations and exit")
    args = ap.parse_args(argv)

    if args.dump_registrations:
        regs = runtime_registrations()
        if not regs:
            print("No ATen ops are registered for PrivateUse1 in this process. Run this on a host "
                  "where torch_tpu is installed (import torch autoloads it).", file=sys.stderr)
            return 2
        args.dump_registrations.write_text(
            f"# torch._C._dispatch_get_registrations_for_dispatch_key('PrivateUse1'), torch {torch.__version__}\n"
            + "\n".join(regs) + "\n")
        print(f"wrote {len(regs)} ops to {args.dump_registrations}")
        return 0
    if args.cpu_smoke:
        return cpu_smoke()
    if not args.demo_model:
        ap.print_help()
        print("\nTo check your own model, import this module and call "
              "check(trace_aten_ops(model, inputs, backward=True), load_supported(path)).")
        return 2
    rows = check(trace_aten_ops(DemoBlock(), demo_inputs(), backward=args.backward),
                 load_supported(args.supported))
    print(report(rows))
    return 1 if any(r.status == "missing" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())

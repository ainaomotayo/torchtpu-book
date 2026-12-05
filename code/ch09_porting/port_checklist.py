#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Static porting-hazard scanner for PyTorch scripts moving to TorchTPU (chapter 9).

Reads Python source with the standard library's `ast` module and reports the lines a port to
TorchTPU usually has to touch. It never imports or runs the scanned code and never imports torch,
so it runs anywhere, in CI, and on code whose dependencies you do not have installed.

Each rule is one item of the chapter's porting checklist, with the source it comes from
(torch_tpu/... paths are files in https://github.com/google-pytorch/torch_tpu):

  id                      sev    what it flags
  cuda-device             error  .cuda(), and a "cuda" / "cuda:N" string given as a device
                                 (torch.device, .to, autocast, DeviceMesh, device=, device_map=).
                                 torch_tpu/docs/api_reference.md (torch.device("tpu"),
                                 torch.accelerator.current_accelerator(), torch.amp.autocast("tpu"))
  torch-cuda-api          error  torch.cuda.<name>; the fix names the torch.accelerator or torch.tpu
                                 call from the API reference's CUDA tables (book chapter 3)
  nccl-backend            error  a "nccl" string in a call: "tpu_dist" (alias "tpu") is the default
                                 torch.distributed backend for "tpu" devices (api_reference.md)
  cuda-env                warn   CUDA_VISIBLE_DEVICES / CUDA_LAUNCH_BLOCKING string literals:
                                 TPU_VISIBLE_DEVICES / TORCH_TPU_LAUNCH_BLOCKING (api_reference.md)
  compile-backend         warn   torch.compile(...) or model.compile() without backend="tpu": the
                                 default backend is Inductor, not XLA (book chapter 3;
                                 https://huggingface.co/blog/hf-torchtpu)
  compile-dynamic-true    error  torch.compile(..., dynamic=True): TorchTPU raises NotImplementedError
                                 and asks for dynamic=None (book chapter 7, torch_tpu/_loader.py)
  host-sync-in-loop       warn   .item() .cpu() .tolist() .numpy() inside a loop: a materialization
                                 point that makes the host wait every iteration (book chapter 4,
                                 torch_tpu/docs/torchtpu_execution_model.md). Downgraded to
                                 info when it sits under an `if` that tests `step % N`.
  tensor-branch           warn   if/while/assert/ternary whose test calls .any() .all() .sum() .mean()
                                 .max() .min() .norm() .item(): Python needs a host bool (chapter 4)
  data-dependent-shape    warn   torch.nonzero / .nonzero(), torch.masked_select / .masked_select(),
                                 and boolean-mask indexing x[x > 0]: the output shape depends on the
                                 values (chapters 4 and 7)
  growing-tensor-in-loop  warn   x = torch.cat([x, ...]) (or stack) inside a loop: a new shape every
                                 iteration, one compile per step under dynamic=False (chapter 7;
                                 transformers DynamicLayer.update)
  dataloader-workers      warn   num_workers=N with N > 0 (keyword or dict key): a forked worker tries
                                 to reacquire the libtpu device lockfile
                                 (torch_tpu/docs/get_started_on_gke.md, MNIST example)
  matmul-precision        info   torch.set_float32_matmul_precision("high"|"highest"): about 3x / 6x
                                 the MXU cost of the TorchTPU default "medium" (chapters 3 and 6)
  rearrange-qkv           info   einops rearrange(...): the FLUX case study's QKV split moved an axis
                                 and cost an HBM copy in backward; view + unbind did not
                                 (torch_tpu/docs/case_studies_flux.md, Milestone 1)

A line that contains the comment `# port: ok` is skipped. Heuristics have false positives: a
`.sum()` in an `if` may be on a Python list subclass or a NumPy array. Treat findings as a review
list, then prove the port with parity, step time and a recompile count (chapter 9).

Usage:
  python code/ch09_porting/port_checklist.py PATH [PATH ...]   # files or directories of *.py
  python code/ch09_porting/port_checklist.py --json PATH        # machine-readable findings
  python code/ch09_porting/port_checklist.py --strict PATH      # warnings also fail (exit 1)
  python code/ch09_porting/port_checklist.py --cpu-smoke        # scan the bundled fixtures

Exit codes: 0 when there are no error findings (no warnings either, with --strict), 1 otherwise,
2 when a file cannot be parsed. There is no separate TPU path: the scan is the same on any machine.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
SUPPRESS = "# port: ok"
SEVERITIES = ("error", "warn", "info")

# torch.cuda.<name> -> replacement, from the API reference's CUDA tables (book chapter 3).
CUDA_API_MAP = {
    "is_available": "torch.accelerator.is_available()",
    "device_count": "torch.accelerator.device_count()",
    "current_device": "torch.accelerator.current_device_index()",
    "set_device": "torch.accelerator.set_device_index(rank)",
    "device": "torch.accelerator.device_index(rank)",
    "synchronize": "torch.accelerator.synchronize()",
    "get_device_name": "torch.tpu.get_device_properties().name",
    "get_device_properties": "torch.tpu.get_device_properties()",
    "is_initialized": "torch.tpu.is_initialized()",
    "manual_seed": "torch.tpu.manual_seed(seed)",
    "manual_seed_all": "torch.tpu.manual_seed_all(seed)",
    "current_stream": "torch.accelerator.current_stream() (streams are not needed on TPU)",
    "Stream": "torch.tpu.Stream (manual multi-stream management is not needed on TPU)",
    "Event": "torch.tpu.Event(enable_timing=...)",
    "memory_allocated": "torch.accelerator.memory.memory_allocated()",
    "max_memory_allocated": "torch.accelerator.memory.max_memory_allocated()",
    "empty_cache": "torch.accelerator.memory.empty_cache()",
    "amp": 'torch.amp.autocast("tpu", ...)',
}
ENV_MAP = {
    "CUDA_VISIBLE_DEVICES": "TPU_VISIBLE_DEVICES",
    "CUDA_LAUNCH_BLOCKING": "TORCH_TPU_LAUNCH_BLOCKING",
}
SYNC_METHODS = {"item", "cpu", "tolist", "numpy"}
REDUCTION_METHODS = {"any", "all", "sum", "mean", "max", "min", "norm", "item"}
DATA_DEP_FUNCS = {"nonzero", "masked_select"}
GROW_FUNCS = {"cat", "stack", "concat", "concatenate"}
# Calls whose positional arguments may be a device, and keywords that name one.
DEVICE_CALLEES = {"device", "to", "autocast", "DeviceMesh", "init_device_mesh", "set_device", "Generator"}
DEVICE_KWARGS = {"device", "device_type", "device_map"}


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    col: int
    rule: str
    severity: str
    message: str
    fix: str

    def format(self) -> str:
        return f"{self.path}:{self.line}:{self.col}: {self.severity:5s} {self.rule}: {self.message} (fix: {self.fix})"


def _dotted(node: ast.AST) -> str:
    """'torch.cuda.synchronize' for an Attribute chain on a Name, '' otherwise."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _str_const(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_cuda_string(s: str | None) -> bool:
    return s is not None and (s == "cuda" or (s.startswith("cuda:") and s[5:].isdigit()))


def _callee_name(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


class _Scanner(ast.NodeVisitor):
    def __init__(self, path: str, lines: list[str]):
        self.path = path
        self.lines = lines
        self.findings: list[Finding] = []
        self.loop_depth = 0
        self.periodic_if_depth = 0   # enclosing `if` tests that use `%` inside a loop

    # -- helpers -------------------------------------------------------------------------------
    def add(self, node: ast.AST, rule: str, severity: str, message: str, fix: str) -> None:
        line = getattr(node, "lineno", 0)
        if 0 < line <= len(self.lines) and SUPPRESS in self.lines[line - 1]:
            return
        self.findings.append(Finding(self.path, line, getattr(node, "col_offset", 0) + 1,
                                     rule, severity, message, fix))

    def _visit_loop(self, node: ast.AST) -> None:
        # The loop header (iterator, test) runs every iteration too, but scan it outside the body
        # count so `for x in loader:` is not itself reported.
        saved_periodic = self.periodic_if_depth
        self.periodic_if_depth = 0
        for field in ("target", "iter", "test"):
            child = getattr(node, field, None)
            if child is not None:
                self.visit(child)
        self.loop_depth += 1
        for stmt in getattr(node, "body", []):
            self.visit(stmt)
        self.loop_depth -= 1
        for stmt in getattr(node, "orelse", []):
            self.visit(stmt)
        self.periodic_if_depth = saved_periodic

    # -- loops and branches --------------------------------------------------------------------
    def visit_For(self, node: ast.For) -> None:
        self._visit_loop(node)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        self._check_branch_test(node.test, "while")
        self._visit_loop(node)

    def visit_ListComp(self, node: ast.AST) -> None:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    visit_SetComp = visit_GeneratorExp = visit_DictComp = visit_ListComp

    def visit_If(self, node: ast.If) -> None:
        self._check_branch_test(node.test, "if")
        self.visit(node.test)
        periodic = self.loop_depth > 0 and any(
            isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod) for n in ast.walk(node.test))
        if periodic:
            self.periodic_if_depth += 1
        for stmt in node.body:
            self.visit(stmt)
        if periodic:
            self.periodic_if_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._check_branch_test(node.test, "conditional expression")
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        self._check_branch_test(node.test, "assert")
        self.generic_visit(node)

    def _check_branch_test(self, test: ast.AST, kind: str) -> None:
        for n in ast.walk(test):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr in REDUCTION_METHODS and not _dotted(n.func).startswith(("np.", "math."))):
                self.add(n, "tensor-branch", "warn",
                         f"`{kind}` tests .{n.func.attr}(); on a tensor this is a host sync and a graph break",
                         "keep the decision on the device with torch.where / torch.clamp / a mask")
                return

    # -- assignments ---------------------------------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        if self.loop_depth and isinstance(node.value, ast.Call):
            call = node.value
            if _callee_name(call) in GROW_FUNCS and call.args:
                targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
                seq = call.args[0]
                names = {n.id for n in ast.walk(seq) if isinstance(n, ast.Name)}
                if targets & names:
                    name = sorted(targets & names)[0]
                    self.add(node, "growing-tensor-in-loop", "warn",
                             f"`{name}` grows by concatenation every iteration: a new shape each step",
                             "preallocate a fixed buffer and write with index_copy_ (a static cache)")
        self.generic_visit(node)

    # -- subscripts ----------------------------------------------------------------------------
    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.slice, ast.Compare):
            self.add(node, "data-dependent-shape", "warn",
                     "boolean-mask indexing: the result's length depends on the values",
                     "keep the full shape: torch.where(mask, x, 0) and carry the mask")
        self.generic_visit(node)

    # -- constants used outside calls (env var names) ------------------------------------------
    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and node.value in ENV_MAP:
            self.add(node, "cuda-env", "warn", f"{node.value} has no effect on TPU",
                     f"use {ENV_MAP[node.value]}")

    # -- calls ---------------------------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        dotted = _dotted(node.func)
        name = _callee_name(node)
        self._check_cuda_device(node, dotted, name)
        self._check_cuda_api(node, dotted)
        self._check_nccl(node)
        self._check_compile(node, dotted, name)
        self._check_sync(node, name)
        self._check_data_dependent(node, dotted, name)
        self._check_workers(node)
        self._check_precision(node, dotted)
        if name == "rearrange":
            self.add(node, "rearrange-qkv", "info",
                     "an axis-moving rearrange before a split can cost an HBM copy in backward",
                     "if it splits Q/K/V, use .view(B, L, 3, H, D) and torch.unbind(dim=2)")
        self.generic_visit(node)

    def _check_cuda_device(self, node: ast.Call, dotted: str, name: str) -> None:
        if isinstance(node.func, ast.Attribute) and name == "cuda" and dotted != "torch.cuda":
            self.add(node, "cuda-device", "error", ".cuda() moves the tensor or module to a GPU",
                     '.to(device) with device = torch.device("tpu")')
            return
        values = [k.value for k in node.keywords if k.arg in DEVICE_KWARGS]
        if name in DEVICE_CALLEES:
            values += list(node.args)
        for v in values:
            if _is_cuda_string(_str_const(v)):
                what = {"device": "torch.device", "autocast": "autocast", "to": ".to()",
                        "DeviceMesh": "DeviceMesh"}.get(name, f"{name}()")
                fix = ('torch.amp.autocast("tpu", ...)' if name == "autocast"
                       else 'DeviceMesh("tpu", ...)' if name == "DeviceMesh"
                       else '"tpu" or torch.accelerator.current_accelerator()')
                self.add(v, "cuda-device", "error", f'"{_str_const(v)}" passed to {what}', fix)

    def _check_cuda_api(self, node: ast.Call, dotted: str) -> None:
        if not dotted.startswith("torch.cuda."):
            return
        member = dotted.split(".")[2]
        fix = CUDA_API_MAP.get(member, "the torch.accelerator equivalent, or remove it")
        self.add(node, "torch-cuda-api", "error", f"{dotted}() is CUDA-only", fix)

    def _check_nccl(self, node: ast.Call) -> None:
        for v in list(node.args) + [k.value for k in node.keywords]:
            if _str_const(v) == "nccl":
                self.add(v, "nccl-backend", "error", '"nccl" backend on a TPU',
                         'backend="tpu_dist" (alias "tpu"), or omit it: it is the default for "tpu"')

    def _check_compile(self, node: ast.Call, dotted: str, name: str) -> None:
        is_torch_compile = dotted == "torch.compile"
        # model.compile() / pipe.transformer.compile(...): nn.Module.compile takes keywords only,
        # which also keeps re.compile(pattern) out.
        is_module_compile = (isinstance(node.func, ast.Attribute) and name == "compile"
                             and not node.args and dotted.split(".")[0] not in ("re", "regex"))
        if not (is_torch_compile or is_module_compile):
            return
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        backend = _str_const(kw["backend"]) if "backend" in kw else None
        if "backend" not in kw:
            self.add(node, "compile-backend", "warn", "compile without backend=: this is Inductor, not XLA",
                     'pass backend="tpu"')
        elif backend is not None and backend != "tpu":
            self.add(node, "compile-backend", "warn", f'compile with backend="{backend}"', 'backend="tpu"')
        dyn = kw.get("dynamic")
        if isinstance(dyn, ast.Constant) and dyn.value is True:
            self.add(dyn, "compile-dynamic-true", "error",
                     "dynamic=True raises NotImplementedError on TorchTPU",
                     "dynamic=False (the TPU default) or dynamic=None for bounded dynamism")

    def _check_sync(self, node: ast.Call, name: str) -> None:
        if not (self.loop_depth and isinstance(node.func, ast.Attribute) and name in SYNC_METHODS):
            return
        if name == "numpy" and _dotted(node.func).startswith(("np.", "numpy.")):
            return
        if self.periodic_if_depth:
            self.add(node, "host-sync-in-loop", "info",
                     f".{name}() in a loop, under a periodic `%` condition: a sync every N steps",
                     "fine for logging; keep N large")
        else:
            self.add(node, "host-sync-in-loop", "warn",
                     f".{name}() in a loop: the host waits for the TPU every iteration",
                     "keep values on the device; read them every N steps or after the loop")

    def _check_data_dependent(self, node: ast.Call, dotted: str, name: str) -> None:
        if name not in DATA_DEP_FUNCS or dotted.split(".")[0] in ("np", "numpy"):
            return
        if dotted.startswith("torch.") or isinstance(node.func, ast.Attribute):
            self.add(node, "data-dependent-shape", "warn",
                     f"{name}: the output shape depends on the values (a host sync, then a new shape)",
                     "keep a fixed shape and carry a mask (torch.where), or pad to a static size")

    def _check_workers(self, node: ast.Call) -> None:
        def flag(v: ast.AST) -> None:
            if isinstance(v, ast.Constant) and isinstance(v.value, int) and not isinstance(v.value, bool) \
                    and v.value > 0:
                self.add(v, "dataloader-workers", "warn",
                         f"num_workers={v.value}: forked workers try to reacquire the libtpu lockfile",
                         "num_workers=0 in the process that owns the TPU")
        for k in node.keywords:
            if k.arg == "num_workers":
                flag(k.value)

    def visit_Dict(self, node: ast.Dict) -> None:
        for k, v in zip(node.keys, node.values):
            if k is not None and _str_const(k) == "num_workers":
                if isinstance(v, ast.Constant) and isinstance(v.value, int) and not isinstance(v.value, bool) \
                        and v.value > 0:
                    self.add(v, "dataloader-workers", "warn",
                             f"num_workers={v.value}: forked workers try to reacquire the libtpu lockfile",
                             "num_workers=0 in the process that owns the TPU")
        self.generic_visit(node)

    def _check_precision(self, node: ast.Call, dotted: str) -> None:
        if dotted != "torch.set_float32_matmul_precision" or not node.args:
            return
        level = _str_const(node.args[0])
        cost = {"high": "about 3x", "highest": "about 6x"}.get(level or "")
        if cost:
            self.add(node, "matmul-precision", "info",
                     f'"{level}" is {cost} the MXU cost of the TorchTPU default "medium"',
                     'translate by intent: "medium" for speed; scope higher precision where needed')


def scan_source(source: str, path: str = "<string>") -> list[Finding]:
    """Scans one module's source text. Raises SyntaxError if it does not parse."""
    tree = ast.parse(source, filename=path)
    sc = _Scanner(path, source.splitlines())
    sc.visit(tree)
    return sorted(sc.findings, key=lambda f: (f.line, f.col, f.rule))


def iter_py_files(paths: Iterable[str | Path]) -> Iterator[Path]:
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*.py") if "__pycache__" not in q.parts)
        else:
            yield p


def scan_paths(paths: Iterable[str | Path]) -> tuple[list[Finding], list[str]]:
    findings: list[Finding] = []
    errors: list[str] = []
    for p in iter_py_files(paths):
        try:
            findings += scan_source(p.read_text(encoding="utf-8"), str(p))
        except (SyntaxError, UnicodeDecodeError, OSError) as e:
            errors.append(f"{p}: cannot scan: {e}")
    return findings, errors


def summarize(findings: list[Finding]) -> dict[str, int]:
    return {s: sum(f.severity == s for f in findings) for s in SEVERITIES}


def exit_code(findings: list[Finding], parse_errors: list[str], strict: bool = False) -> int:
    if parse_errors:
        return 2
    c = summarize(findings)
    return 1 if c["error"] or (strict and c["warn"]) else 0


# Expected rule sets for the bundled fixtures, checked by --cpu-smoke and the tests.
SMOKE_EXPECT = {
    "before_port.py": {"cuda-device", "torch-cuda-api", "nccl-backend", "cuda-env", "compile-backend",
                       "compile-dynamic-true", "host-sync-in-loop", "tensor-branch",
                       "data-dependent-shape", "growing-tensor-in-loop", "dataloader-workers",
                       "matmul-precision", "rearrange-qkv"},
}


def cpu_smoke() -> int:
    print("port_checklist --cpu-smoke: scanning the bundled fixtures (no torch import, no TPU)\n")
    ok = True
    before, errs = scan_paths([FIXTURES / "before_port.py"])
    after, errs2 = scan_paths([FIXTURES / "after_port.py"])
    for f in before:
        print(" ", f.format().replace(str(HERE) + "/", ""))
    got = {f.rule for f in before}
    missing = SMOKE_EXPECT["before_port.py"] - got
    print(f"\nbefore_port.py: {summarize(before)}; rules hit: {len(got)} of {len(SMOKE_EXPECT['before_port.py'])}")
    if missing or errs:
        ok = False
        print("  MISSING:", sorted(missing), errs)
    counts = summarize(after)
    print(f"after_port.py:  {counts}")
    for f in after:
        print(" ", f.format().replace(str(HERE) + "/", ""))
    if counts["error"] or counts["warn"] or errs2:
        ok = False
        print("  after_port.py should have no errors or warnings")
    print("\ncpu-smoke: OK" if ok else "\ncpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", help="Python files or directories")
    ap.add_argument("--json", action="store_true", help="print findings as JSON")
    ap.add_argument("--strict", action="store_true", help="warnings also make the exit code 1")
    ap.add_argument("--min-severity", choices=SEVERITIES, default="info",
                    help="hide findings below this severity")
    ap.add_argument("--cpu-smoke", action="store_true", help="scan the bundled fixtures and check them")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    if not args.paths:
        ap.error("give at least one path, or --cpu-smoke")
    findings, errors = scan_paths(args.paths)
    keep = SEVERITIES[: SEVERITIES.index(args.min_severity) + 1]
    shown = [f for f in findings if f.severity in keep]
    if args.json:
        print(json.dumps({"findings": [asdict(f) for f in shown], "summary": summarize(findings),
                          "parse_errors": errors}, indent=2))
    else:
        for f in shown:
            print(f.format())
        for e in errors:
            print(e, file=sys.stderr)
        c = summarize(findings)
        print(f"{len(findings)} finding(s): {c['error']} error, {c['warn']} warn, {c['info']} info")
    return exit_code(findings, errors, args.strict)


if __name__ == "__main__":
    sys.exit(main())

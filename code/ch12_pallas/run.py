# Copyright 2026 the TorchTPU Book contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Plan, test and call a Pallas kernel from PyTorch: chapter 12's companion driver.

  CPU (--cpu-smoke), any machine:
    1. plans tiles for four configurations (alignment, grid coverage, VMEM, HBM reads per order);
    2. checks the PyTorch reference against F.rms_norm + F.linear;
    3. with `jax` installed: runs the kernel in the Pallas interpreter on the CPU against the
       reference, in float32 and bf16, both grid orders, one and several inter tiles;
    4. with `jax` installed: runs four deliberately broken variants and shows how each one is
       caught (an exception, NaN in memory the kernel never wrote, or values off the reference);
    ends with "cpu-smoke: OK". Without `jax`, steps 3 and 4 are skipped and say so.

  TPU (no flag), on a TPU VM with TorchTPU and `jax` installed:
    registers the kernel with `torch.tpu.pallas.jax_op`, runs the verifier in STATIC mode, checks
    eager and compiled outputs against the reference, and times the kernel against the
    compiled PyTorch reference with the FLUX case study's method (warm-up, back-to-back timed
    steps, one synchronize, profiler off). --profile-dir adds one XProf trace of each.

  python code/ch12_pallas/run.py --cpu-smoke
  python code/ch12_pallas/run.py --rows 4096 --hidden 4096 --inter 14336 --block-inter 1024 \
      --grid-order inter_outer --vmem-limit-mib 64          # on a TPU VM

APIs: torch.tpu.pallas.jax_op and torch.tpu.pallas.verifier (torch_tpu/docs/custom_kernels.md,
public_apis.md, src/torch_tpu/_internal/pallas/); pl.pallas_call, pl.BlockSpec,
pltpu.CompilerParams and pltpu.InterpretParams (jax.experimental.pallas, tested with jax 0.12.1).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import kernel as K  # noqa: E402
import reference as R  # noqa: E402
import tiles as T  # noqa: E402

SMOKE = dict(rows=256, hidden=256, inter=512, block_rows=64, block_inter=128)


def tpu_available() -> bool:
    try:
        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu" and hasattr(torch, "tpu")


def synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize()


def _check(ok: bool, msg: str, failures: list[str]) -> None:
    print(f"   [{'ok' if ok else 'FAIL'}] {msg}")
    if not ok:
        failures.append(msg)


# ----------------------------------------------------------------------------------------------- #
# CPU: the Pallas interpreter                                                                      #
# ----------------------------------------------------------------------------------------------- #

def run_interpreted(args: tuple[torch.Tensor, ...], *, interpret: Any = "tpu",
                    **make_kw: Any) -> torch.Tensor:
    """Runs the kernel in a Pallas interpreter on the CPU and returns a float32 torch tensor."""
    import jax.numpy as jnp
    import numpy as np

    jdt = jnp.bfloat16 if args[0].dtype == torch.bfloat16 else jnp.float32
    fn = K.make_fused_rmsnorm_swiglu(interpret=interpret, **make_kw)
    out = fn(*(jnp.asarray(t.float().numpy(), dtype=jdt) for t in args))
    return torch.from_numpy(np.array(out, dtype=np.float32))


def compare(out: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> dict[str, Any]:
    ref = ref.float()
    nan = int(torch.isnan(out).sum())
    finite = ~torch.isnan(out)
    err = (out[finite] - ref[finite]).abs().max().item() if finite.any() else float("nan")
    tol = R.TOLERANCES[dtype]
    close = nan == 0 and torch.allclose(out, ref, **tol)
    nan_rows = torch.isnan(out).any(dim=1)
    off = (~torch.isclose(out, ref, **tol)) & ~torch.isnan(out)
    wrong_rows = off.any(dim=1) & ~nan_rows
    wrong_err = (out[off] - ref[off]).abs().max().item() if off.any() else 0.0
    return dict(max_err=err, nan=nan, close=close, nan_rows=int(nan_rows.sum()),
                wrong_rows=int(wrong_rows.sum()), wrong_err=wrong_err)


def bug_report(bug: str, interpret: Any) -> str:
    # The strict interpreter raises inside a JAX callback, which also logs a traceback; keep the
    # output to the one line that matters.
    logging.getLogger("jax._src.callback").setLevel(logging.CRITICAL)
    cfg = dict(SMOKE)
    if bug == "floor_grid":
        cfg["rows"] = 288                           # 4 full tiles of 64 rows and 32 rows left over
    args = R.make_inputs(cfg["rows"], cfg["hidden"], cfg["inter"])
    ref = R.fused_rmsnorm_swiglu_reference(*args)
    try:
        out = run_interpreted(args, interpret=interpret, block_rows=cfg["block_rows"],
                              block_inter=cfg["block_inter"], bug=bug)
    except Exception as e:  # noqa: BLE001  the strict interpreter raises inside a callback
        text = str(e)
        if "Out-of-bounds block index" in text:
            start = text.index("Out-of-bounds block index")
            return "raised: " + text[start:start + 76] + "..."
        return f"raised {type(e).__name__}"
    c = compare(out, ref, torch.float32)
    if c["close"]:
        return "not caught: output matches the reference"
    parts = []
    if c["nan"]:
        parts.append(f"NaN in {c['nan']} never-written elements ({c['nan_rows']} rows)")
    if c["wrong_rows"]:
        parts.append(f"wrong values in {c['wrong_rows']} of {cfg['rows']} rows"
                     f" (max |err| {c['wrong_err']:.2f})")
    return "; ".join(parts)


def run_cpu_smoke() -> int:
    failures: list[str] = []
    print("== 1. tile plans (bf16, VMEM budget 64 MiB, the v6e scoped limit in the TorchTitan guide)")
    plans = [
        T.plan_tiles(1024, 512, 1024, block_rows=256),                       # the chapter's default shape
        T.plan_tiles(1024, 500, 1024, block_rows=256),                       # unaligned hidden
        T.plan_tiles(4096, 4096, 14336, block_rows=256),                     # a large MLP, no inter tiling
        T.plan_tiles(4096, 4096, 14336, block_rows=256, block_inter=1024),
        T.plan_tiles(4096, 4096, 14336, block_rows=256, block_inter=1024, grid_order="inter_outer"),
    ]
    for p in plans:
        print("   " + p.summary())
        for prob in p.problems:
            print("      problem: " + prob)
    best = T.best_block_inter(4096, 4096, 14336, block_rows=256, grid_order="inter_outer")
    print(f"   largest block_inter that fits for the large MLP: {best.block_inter if best else None}")
    _check(plans[0].ok and abs(plans[0].vmem_mib - 8.53) < 0.01,
           "default shape fits: 8.53 MiB double-buffered", failures)
    _check(not plans[1].aligned, "hidden=500 is flagged as misaligned", failures)
    _check(not plans[2].fits and plans[3].fits, "the large MLP fits only once inter is tiled", failures)
    _check(plans[4].hbm_read_bytes < plans[3].hbm_read_bytes,
           f"grid order changes HBM reads: {plans[3].hbm_read_bytes / T.MiB:.0f} MiB rows_outer, "
           f"{plans[4].hbm_read_bytes / T.MiB:.0f} MiB inter_outer", failures)

    print("\n== 2. the PyTorch reference against F.rms_norm + F.linear (float32)")
    args = R.make_inputs(SMOKE["rows"], SMOKE["hidden"], SMOKE["inter"])
    ref = R.fused_rmsnorm_swiglu_reference(*args)
    alt = R.reference_unfused(*args)
    d = (ref - alt).abs().max().item()
    _check(torch.allclose(ref, alt, atol=1e-5, rtol=1e-5), f"max |difference| {d:.2e}", failures)

    if not K.jax_available():
        print("\n== 3-4. skipped: jax is not installed (pip install -r requirements-optional.txt)")
    else:
        print("\n== 3. the Pallas kernel in the interpreter on the CPU, against the reference")
        print(f"   shape rows={SMOKE['rows']} hidden={SMOKE['hidden']} inter={SMOKE['inter']}, "
              f"block_rows={SMOKE['block_rows']}")
        print(f"   {'dtype':9} {'interpreter':12} {'grid order':12} {'block_inter':>11} "
              f"{'grid':>8} {'max |err|':>10}  result")
        for dtype in (torch.float32, torch.bfloat16):
            a = tuple(t.to(dtype) for t in args)
            r = R.fused_rmsnorm_swiglu_reference(*a)
            for interp, order, bi in (("tpu", "rows_outer", None), ("tpu", "rows_outer", 128),
                                      ("tpu", "inter_outer", 128), (True, "rows_outer", 128)):
                out = run_interpreted(a, interpret=interp, block_rows=SMOKE["block_rows"],
                                      block_inter=bi, grid_order=order)
                c = compare(out, r, dtype)
                p = T.plan_tiles(SMOKE["rows"], SMOKE["hidden"], SMOKE["inter"],
                                 dtype_bytes=a[0].element_size(), block_rows=SMOKE["block_rows"],
                                 block_inter=bi, grid_order=order)
                name = "TPU" if interp == "tpu" else "generic"
                print(f"   {str(dtype).split('.')[1]:9} {name:12} {order:12} "
                      f"{bi or SMOKE['inter']:>11} {str(p.grid):>8} {c['max_err']:>10.2e}  "
                      f"{'ok' if c['close'] else 'MISMATCH'}")
                if not c["close"]:
                    failures.append(f"interpreter mismatch {dtype} {interp} {order} {bi}")

        print("\n== 4. broken index maps and grids: what the interpreters report")
        for bug in K.BUGS:
            print(f"   {bug}")
            for interp, name in (("tpu", "TPU interpreter"), (True, "interpret=True ")):
                rep = bug_report(bug, interp)
                print(f"      {name}: {rep}")
                if rep.startswith("not caught"):
                    failures.append(f"{bug} not caught by {name.strip()}")
        # A block of 36 rows breaks the TPU tile rule (rows divisible by 8), yet both
        # interpreters compute it correctly: they do not model the hardware's tiles or VMEM.
        a36 = R.make_inputs(216, SMOKE["hidden"], SMOKE["inter"])
        c36 = compare(run_interpreted(a36, interpret="tpu", block_rows=36, block_inter=128),
                      R.fused_rmsnorm_swiglu_reference(*a36), torch.float32)
        p36 = T.plan_tiles(216, SMOKE["hidden"], SMOKE["inter"], dtype_bytes=4, block_rows=36,
                           block_inter=128)
        print(f"   block_rows=36 (rows=216, float32)\n      TPU interpreter: "
              f"{'matches the reference' if c36['close'] else 'mismatch'} "
              f"(max |err| {c36['max_err']:.2e}); planner: {'; '.join(p36.problems) or 'ok'}")
        _check(c36["close"] and not p36.aligned,
               "only the planner flags the misaligned block; the interpreter runs it", failures)
        print("   not checked by either interpreter: (8, 128) block alignment and VMEM capacity;"
              " use tiles.plan_tiles, then the verifier's TPU lowering on a machine with TorchTPU")

    print("\ncpu-smoke: " + ("OK" if not failures else f"FAILED ({len(failures)})"))
    return 0 if not failures else 1


# ----------------------------------------------------------------------------------------------- #
# TPU: jax_op, verifier, parity, timing                                                            #
# ----------------------------------------------------------------------------------------------- #

_OPS: dict[str, Any] = {}


def register(op_name: str, **make_kw: Any) -> Any:
    """Registers the kernel as a PyTorch custom op once per process (op names must be unique)."""
    if op_name not in _OPS:
        _OPS[op_name] = torch.tpu.pallas.jax_op(op_name, K.make_fused_rmsnorm_swiglu(**make_kw))
    return _OPS[op_name]


def mean_step_ms(fn, args, device: torch.device, warmup: int = 3, steps: int = 10) -> float:
    """The FLUX case study's timing: warm up, dispatch the timed calls back to back, synchronize
    once after the last, divide by the number of calls. Profiler off."""
    for _ in range(warmup):
        fn(*args)
    synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        fn(*args)
    synchronize(device)
    return (time.perf_counter() - t0) * 1e3 / steps


def profile(log_dir: Path, fn, args, device: torch.device, steps: int = 5) -> None:
    from torch.tpu.profiler import TpuProfilerConfig  # chapter 10

    for _ in range(3):
        fn(*args)
    synchronize(device)
    log_dir.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.TPU],
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(log_dir)),
        experimental_config=TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1,
                                              run_dir=log_dir),
    ) as prof:
        for i in range(steps):
            with torch.profiler.record_function(f"step_{i}"):
                fn(*args)
                synchronize(device)
            prof.step()


def run_tpu(ns: argparse.Namespace) -> int:
    from torch.tpu.pallas import verifier

    device = torch.device("tpu")
    dtype = torch.bfloat16
    plan = T.plan_tiles(ns.rows, ns.hidden, ns.inter, dtype_bytes=2, block_rows=ns.block_rows,
                        block_inter=ns.block_inter, grid_order=ns.grid_order,
                        vmem_budget=int(ns.vmem_limit_mib * T.MiB))
    print("plan: " + plan.summary())
    for p in plan.problems:
        print("  problem: " + p)
    if not plan.ok:
        print("Fix the plan before running the kernel.", file=sys.stderr)
        return 1

    op = register(f"ch12::fused_rmsnorm_swiglu_{ns.block_rows}_{plan.block_inter}_{ns.grid_order}",
                  block_rows=ns.block_rows, block_inter=ns.block_inter, grid_order=ns.grid_order,
                  vmem_limit_bytes=int(ns.vmem_limit_mib * T.MiB))
    cpu_args = R.make_inputs(ns.rows, ns.hidden, ns.inter, dtype=dtype)
    args = tuple(t.to(device) for t in cpu_args)

    # STATIC never executes kernels and needs no JAX devices, so it is safe in a process that
    # owns the TPU through TorchTPU. FULL initializes JAX backends: run it in its own process.
    report = verifier.verify(op, args, mode=verifier.VerificationMode.STATIC)
    print(report.summary())
    report.raise_for_errors()

    ref_cpu = R.fused_rmsnorm_swiglu_reference(*cpu_args).float()
    ref_compiled = torch.compile(R.fused_rmsnorm_swiglu_reference, backend="tpu", dynamic=False)
    kernel_compiled = torch.compile(lambda *a: op(*a), backend="tpu", dynamic=False, fullgraph=True)
    failures: list[str] = []
    for name, fn in (("kernel, eager", op), ("kernel, compiled", kernel_compiled),
                     ("reference, compiled", ref_compiled)):
        out = fn(*args).cpu().float()
        ok = torch.allclose(out, ref_cpu, **R.TOLERANCES[dtype])
        _check(ok, f"{name}: max |err| vs CPU reference "
                   f"{(out - ref_cpu).abs().max().item():.3e}", failures)

    print(f"\n{'variant':24} {'mean ms':>9}")
    times = {}
    for name, fn in (("reference, compiled", ref_compiled), ("kernel, eager", op),
                     ("kernel, compiled", kernel_compiled)):
        times[name] = mean_step_ms(fn, args, device)
        print(f"{name:24} {times[name]:>9.3f}")
    speed = times["reference, compiled"] / times["kernel, compiled"]
    print(f"kernel vs compiled reference: {speed:.2f}x "
          f"({'faster' if speed > 1 else 'not faster'}; keep the kernel only if it is faster "
          "and the trace shows why)")

    if ns.profile_dir:
        root = Path(ns.profile_dir)
        profile(root / "reference", ref_compiled, args, device)
        profile(root / "kernel", kernel_compiled, args, device)
        print(f"traces in {root}/reference and {root}/kernel; open with: xprof --logdir={root}")
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="plans, reference and interpreter")
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--inter", type=int, default=14336)
    ap.add_argument("--block-rows", type=int, default=256)
    ap.add_argument("--block-inter", type=int, default=1024)
    ap.add_argument("--grid-order", choices=T.GRID_ORDERS, default="inter_outer")
    ap.add_argument("--vmem-limit-mib", type=float, default=64.0)
    ap.add_argument("--profile-dir", default=None)
    ns = ap.parse_args(argv)
    if ns.cpu_smoke:
        # The interpreter runs on JAX's CPU backend; never let it initialize a TPU backend.
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        return run_cpu_smoke()
    if not tpu_available():
        print("No TPU found. Run with --cpu-smoke on a machine without TorchTPU.", file=sys.stderr)
        return 2
    if not K.jax_available():
        print("The TPU path needs jax to trace the kernel: pip install jax", file=sys.stderr)
        return 2
    return run_tpu(ns)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Check that a PyTorch process is really running on TorchTPU (chapter 3, "Verifying the result").

The checks, in order:
  versions      torch and torch_tpu versions (the compile-options cache key includes the TorchTPU,
                libtpu and PJRT versions: torch_tpu/docs/how_torchtpu_works.md and
                https://pytorch.org/blog/introducing-torchtpu/)
  backend       TorchTPU autoloaded and "tpu" is the current accelerator
  devices       how many devices this process sees and which one is current
  properties    what the chip reports about itself (experimental torch.tpu API)
  placement     a tensor created on the device, and the result of an op on it, stay on the device
  distributed   the torch.distributed backend, if a process group is already initialized
  numerics      an fp32 matmul on the device against a CPU fp32 reference, at the default MXU precision
                and at Precision.HIGHEST

Only APIs listed in torch_tpu/docs/public_apis.md (Stable or Experimental) or standard PyTorch are used.

Usage:
  python code/ch03_stack/check_env.py --cpu-smoke   # runs anywhere: prints the checks, runs them on
                                                    # CPU, shows why the validator rejects a CPU run,
                                                    # and validates the example TPU report fixture
  python code/ch03_stack/check_env.py               # on a TPU VM with TorchTPU: runs the checks on the
                                                    # TPU, prints the report and the verdict
  python code/ch03_stack/check_env.py --json out.json   # also write the report as JSON
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLE_FIXTURE = HERE / "fixtures" / "report_tpu_example.json"

# Relative Frobenius error thresholds for the matmul smoke test.
# Default precision ("medium", torch.tpu.Precision.DEFAULT) rounds fp32 inputs to bf16 for one MXU pass
# and accumulates in fp32 (https://pytorch.org/blog/introducing-torchtpu/, "Numerical Precision").
# simulate_bf16_pass_error() reproduces that rounding on CPU; for the shapes below it gives about 2e-3, so 1e-2 leaves margin.
# Precision.HIGHEST "approximates full IEEE FP32 accuracy" (same source), so its error should be far smaller.
DEFAULT_MAX_REL_ERR = 1e-2
HIGHEST_MAX_REL_ERR = 1e-4
# Below this, a default-precision result is "too exact": it was probably not computed by a bf16 MXU pass
# (for example the matmul ran on the CPU, or a global precision override is in effect).
DEFAULT_MIN_REL_ERR = 1e-5
MATMUL_SHAPE = (512, 512, 512)   # (m, k, n); multiples of 256, so no MXU padding on v6e or v7x (chapter 1)
SEED = 0


@dataclass(frozen=True)
class Check:
    name: str
    question: str
    apis: str
    stage: str   # stage of the TorchTPU-specific API, per torch_tpu/docs/public_apis.md


CHECKS = [
    Check("versions", "Which torch and torch_tpu are installed?",
          "torch.__version__, importlib.metadata.version('torch_tpu')", "PyTorch / packaging"),
    Check("backend", "Did TorchTPU autoload, and is 'tpu' the current accelerator?",
          "torch.accelerator.is_available(), torch.accelerator.current_accelerator()", "Stable"),
    Check("devices", "How many devices does this process see, and which is current?",
          "torch.accelerator.device_count(), torch.accelerator.current_device_index()", "Stable"),
    Check("properties", "What does the chip report about itself?",
          "torch.tpu.get_device_properties().name, .devices_per_chip, .hbm_bytes_per_device", "Experimental"),
    Check("eager_mode", "Which eager mode is active?", "torch.tpu.eager_mode", "Experimental"),
    Check("placement", "Do a new tensor and an op's result live on the TPU?",
          "torch.randn(..., device=dev).device, (x @ x).device", "PyTorch"),
    Check("distributed", "If a process group exists, which backend does it use?",
          "torch.distributed.is_initialized(), torch.distributed.get_backend()", "PyTorch"),
    Check("numerics", "Does an fp32 matmul agree with a CPU reference, at bf16-pass accuracy?",
          "a @ b on the device vs on CPU; again inside torch.tpu.precision(torch.tpu.Precision.HIGHEST)",
          "Experimental (torch.tpu.precision)"),
]

REQUIRED_KEYS = [
    "torch", "torch_tpu", "accelerator", "device_count", "current_device_index",
    "tensor_device", "result_device", "matmul_rel_err_default", "matmul_rel_err_highest",
]


# ------------------------------------------------------------------------------------------------
# Numerics
# ------------------------------------------------------------------------------------------------

def _inputs(torch):
    m, k, n = MATMUL_SHAPE
    g = torch.Generator().manual_seed(SEED)
    a = torch.randn(m, k, generator=g, dtype=torch.float32)
    b = torch.randn(k, n, generator=g, dtype=torch.float32)
    return a, b


def rel_err(out, ref) -> float:
    """Relative Frobenius error ||out - ref|| / ||ref||, computed in float64 on the CPU."""
    out = out.detach().to("cpu").double()
    ref = ref.detach().to("cpu").double()
    return float((out - ref).norm() / ref.norm())


def simulate_bf16_pass_error() -> float:
    """Error of one bf16 MXU pass with fp32 accumulation, simulated on the CPU.

    Rounds both fp32 inputs to bfloat16, multiplies the rounded values in float64, and compares with
    the float64 product of the original inputs. This is what the default TPU precision does to the
    inputs; it is a model of the expected error, not a measurement of a TPU.
    """
    import torch

    a, b = _inputs(torch)
    ref = a.double() @ b.double()
    sim = a.to(torch.bfloat16).double() @ b.to(torch.bfloat16).double()
    return rel_err(sim, ref)


# ------------------------------------------------------------------------------------------------
# Collecting a report
# ------------------------------------------------------------------------------------------------

def _version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_report(device_type: str | None = None) -> dict:
    """Run every check and return the results as a JSON-serializable dict.

    device_type=None uses the current accelerator if it is "tpu", else the CPU. Passing "cpu" forces
    the CPU path (the --cpu-smoke run). TorchTPU-specific calls only happen on the TPU path.
    """
    import torch

    rep: dict = {"schema": 1, "torch": torch.__version__, "torch_tpu": _version("torch_tpu")}

    has_acc = bool(torch.accelerator.is_available())
    acc = torch.accelerator.current_accelerator() if has_acc else None
    rep["accelerator"] = acc.type if acc is not None else None
    on_tpu = device_type != "cpu" and rep["accelerator"] == "tpu"
    dev = acc if on_tpu else torch.device("cpu")
    rep["device_used"] = dev.type

    if on_tpu:
        rep["device_count"] = torch.accelerator.device_count()
        rep["current_device_index"] = torch.accelerator.current_device_index()
        props = torch.tpu.get_device_properties()          # Experimental
        rep["device_name"] = props.name
        rep["devices_per_chip"] = props.devices_per_chip
        rep["hbm_bytes_per_device"] = props.hbm_bytes_per_device
        rep["eager_mode"] = str(torch.tpu.eager_mode)       # Experimental
    else:
        # On the CPU fallback we record what PyTorch sees, but no TPU device facts.
        rep["device_count"] = 0
        rep["current_device_index"] = None
        rep["device_name"] = None
        rep["devices_per_chip"] = None
        rep["hbm_bytes_per_device"] = None
        rep["eager_mode"] = None

    x = torch.randn(8, 8, device=dev)
    rep["tensor_device"] = str(x.device)
    rep["result_device"] = str((x @ x).device)

    import torch.distributed as dist
    rep["dist_backend"] = str(dist.get_backend()) if dist.is_available() and dist.is_initialized() else None

    a, b = _inputs(torch)
    ref = a @ b                                            # CPU fp32 reference
    out = (a.to(dev) @ b.to(dev)).to("cpu")                # .to("cpu") waits for the device result
    rep["matmul_rel_err_default"] = rel_err(out, ref)
    if on_tpu:
        with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
            out_hi = (a.to(dev) @ b.to(dev)).to("cpu")
        rep["matmul_rel_err_highest"] = rel_err(out_hi, ref)
    else:
        rep["matmul_rel_err_highest"] = rep["matmul_rel_err_default"]
    return rep


# ------------------------------------------------------------------------------------------------
# Validating a report
# ------------------------------------------------------------------------------------------------

def _torch_at_least(version: str, major: int, minor: int) -> bool:
    try:
        parts = version.split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except (ValueError, IndexError):
        return False


def validate_report(rep: dict) -> tuple[list[str], list[str]]:
    """Return (failures, warnings) for a report produced by collect_report() or loaded from JSON."""
    failures: list[str] = []
    warnings: list[str] = []

    missing = [k for k in REQUIRED_KEYS if k not in rep]
    if missing:
        return [f"report is missing keys: {', '.join(missing)}"], warnings

    if not rep["torch_tpu"]:
        failures.append("versions: torch_tpu is not installed (pip install torch_tpu)")
    if not _torch_at_least(str(rep["torch"]), 2, 11):
        warnings.append(f"versions: torch {rep['torch']} is older than 2.11; the torch.accelerator device "
                        "APIs need 2.11 or later (TorchTPU API Reference)")

    if rep["accelerator"] != "tpu":
        failures.append(f"backend: current accelerator is {rep['accelerator']!r}, expected 'tpu' "
                        "(is torch_tpu installed and TORCH_DEVICE_BACKEND_AUTOLOAD not set to 0?)")
    if not isinstance(rep["device_count"], int) or rep["device_count"] < 1:
        failures.append(f"devices: device_count is {rep['device_count']!r}, expected at least 1")

    for key in ("tensor_device", "result_device"):
        if not str(rep[key]).startswith("tpu"):
            failures.append(f"placement: {key} is {rep[key]!r}, expected a 'tpu' device")

    err = rep["matmul_rel_err_default"]
    err_hi = rep["matmul_rel_err_highest"]
    if err is None or err != err or err > DEFAULT_MAX_REL_ERR:
        failures.append(f"numerics: default-precision matmul error {err!r} is above {DEFAULT_MAX_REL_ERR:g}")
    elif err < DEFAULT_MIN_REL_ERR:
        warnings.append(f"numerics: default-precision error {err:.2e} is below {DEFAULT_MIN_REL_ERR:g}; a bf16 "
                        "MXU pass should show about 1e-3. Did the matmul run on the CPU, or is a global "
                        "precision override set?")
    if err_hi is None or err_hi != err_hi or err_hi > HIGHEST_MAX_REL_ERR:
        failures.append(f"numerics: Precision.HIGHEST matmul error {err_hi!r} is above {HIGHEST_MAX_REL_ERR:g}")

    if rep.get("dist_backend") not in (None, "tpu_dist", "tpu"):
        warnings.append(f"distributed: process group backend is {rep['dist_backend']!r}; TorchTPU registers "
                        "'tpu_dist' (alias 'tpu')")
    return failures, warnings


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------

def _print_plan() -> None:
    print("Checks check_env.py runs on a TPU VM:")
    for i, c in enumerate(CHECKS, 1):
        print(f"  {i}. {c.name:<12} {c.question}")
        print(f"     {'':<12} {c.apis}  [{c.stage}]")


def _print_report(rep: dict) -> None:
    for k, v in rep.items():
        if k.startswith("_"):
            continue
        if isinstance(v, float):
            v = f"{v:.3e}"
        print(f"  {k:<24} {v}")


def _print_verdict(failures: list[str], warnings: list[str]) -> None:
    for f in failures:
        print(f"  FAIL  {f}")
    for w in warnings:
        print(f"  WARN  {w}")
    print("  verdict: " + ("FAIL" if failures else "PASS"))


def _cpu_smoke() -> int:
    _print_plan()

    sim = simulate_bf16_pass_error()
    m, k, n = MATMUL_SHAPE
    print(f"\nExpected default-precision error, simulated on CPU (bf16 inputs, wide accumulation, "
          f"[{m}, {k}] @ [{k}, {n}]): {sim:.2e}")
    print(f"Thresholds: default < {DEFAULT_MAX_REL_ERR:g} (and > {DEFAULT_MIN_REL_ERR:g}), "
          f"HIGHEST < {HIGHEST_MAX_REL_ERR:g}")
    ok = DEFAULT_MIN_REL_ERR < sim < DEFAULT_MAX_REL_ERR

    print("\nThe same checks run on this machine's CPU (no TPU path is taken):")
    rep = collect_report("cpu")
    _print_report(rep)
    failures, warnings = validate_report(rep)
    _print_verdict(failures, warnings)
    # A CPU run must be rejected, and for the right reasons.
    ok = ok and any(f.startswith("backend:") for f in failures) and any(f.startswith("placement:") for f in failures)

    print(f"\nExample TPU report ({EXAMPLE_FIXTURE.relative_to(HERE.parents[1])}, hand-written, not measured):")
    example = json.loads(EXAMPLE_FIXTURE.read_text())
    _print_report(example)
    f2, w2 = validate_report(example)
    _print_verdict(f2, w2)
    ok = ok and not f2

    print("\ncpu-smoke: " + ("OK, the validator accepts the TPU-shaped report and rejects the CPU run"
                              if ok else "UNEXPECTED RESULT"))
    return 0 if ok else 1


def _tpu_run(json_path: str | None) -> int:
    import torch

    if not (torch.accelerator.is_available() and torch.accelerator.current_accelerator().type == "tpu"):
        print("No TPU found: 'tpu' is not the current accelerator. This path needs a TPU VM with "
              "TorchTPU installed (pip install torch_tpu). Run with --cpu-smoke to check the logic on CPU.")
        return 2
    rep = collect_report()
    _print_report(rep)
    failures, warnings = validate_report(rep)
    _print_verdict(failures, warnings)
    if json_path:
        Path(json_path).write_text(json.dumps(rep, indent=2) + "\n")
        print(f"  wrote {json_path}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the CPU checks and validate the fixture")
    ap.add_argument("--json", metavar="PATH", help="on a TPU, also write the report to PATH")
    args = ap.parse_args(argv)
    return _cpu_smoke() if args.cpu_smoke else _tpu_run(args.json)


if __name__ == "__main__":
    sys.exit(main())

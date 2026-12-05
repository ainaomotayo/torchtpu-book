#!/usr/bin/env python3
"""Roofline arithmetic for chapter 2: arithmetic intensity, ridge points and time estimates.

Every constant names its public source (the chapter's References list them with links). The
formulas follow How to Scale Your Model, All About Rooflines
(https://jax-ml.github.io/scaling-book/roofline/), restated for PyTorch shapes.

Usage:
  python code/ch02_rooflines/roofline.py --cpu-smoke   # arithmetic only, runs anywhere
  python code/ch02_rooflines/roofline.py               # on a TPU VM with TorchTPU: also times a bf16
                                                       # matmul and compares it with the estimate
  python code/ch02_rooflines/roofline.py --m 8 --k 8192 --n 8192   # choose the matmul to time
"""
from __future__ import annotations

import math

import argparse
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Chip:
    name: str
    bf16_flops_per_chip: float   # FLOP/s
    hbm_bw_per_chip: float       # bytes/s
    devices_per_chip: int        # PyTorch "tpu" devices per chip

    @property
    def bf16_flops_per_device(self) -> float:
        return self.bf16_flops_per_chip / self.devices_per_chip

    @property
    def hbm_bw_per_device(self) -> float:
        return self.hbm_bw_per_chip / self.devices_per_chip


# bf16 FLOP/s and devices per chip: TorchTPU's hardware table, csrc/common/tpu_hardware.cc in
# https://github.com/google-pytorch/torch_tpu (TpuSpec). HBM bandwidth: Google's published per-chip
# figures (https://cloud.google.com/tpu/docs/system-architecture-tpu-vm).
# These are the same numbers chapter 1 uses (code/ch01_hardware/hardware_math.py).
CHIPS = {
    "v5e": Chip("v5e", 197e12, 819e9, 1),
    "v5p": Chip("v5p", 459e12, 2765e9, 1),
    "v6e": Chip("v6e", 918e12, 1638e9, 1),
    "v7x": Chip("v7x", 2307e12, 7380e9, 2),
}

# `torch.tpu.get_device_properties().name` values, as listed in CHIP_SPECS of the sample code at
# https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_01_torchtpu_execution_xprof_and_pallas.py
DEVICE_NAMES = {"TPU v5e": "v5e", "TPU v5p": "v5p", "TPU v6e": "v6e", "TPU v7": "v7x"}


# ---------------------------------------------------------------------------------------------
# Counting FLOPs and bytes
# ---------------------------------------------------------------------------------------------

def matmul_flops(m: int, k: int, n: int) -> float:
    """FLOPs for [m, k] @ [k, n]: one multiply and one add per (i, j, l) triple."""
    return 2.0 * m * k * n


def matmul_bytes(m: int, k: int, n: int, bytes_per_el: int = 2) -> float:
    """HBM bytes for [m, k] @ [k, n] -> [m, n] when each operand is read once and the output written once."""
    return float(bytes_per_el) * (m * k + k * n + m * n)


def arithmetic_intensity(m: int, k: int, n: int, bytes_per_el: int = 2) -> float:
    """FLOPs per HBM byte for [m, k] @ [k, n] -> [m, n], every tensor stored with `bytes_per_el` bytes.

    For the square case m = k = n = 4096 in bf16 it gives 4096 / 3 = 1365.3.
    """
    if min(m, k, n) <= 0 or bytes_per_el <= 0:
        raise ValueError("dimensions and bytes_per_el must be positive")
    return matmul_flops(m, k, n) / matmul_bytes(m, k, n, bytes_per_el)


def elementwise_intensity(flops_per_el: float, n_inputs: int, n_outputs: int, bytes_per_el: int = 2) -> float:
    """FLOPs per HBM byte for an elementwise op over equally sized tensors (no reuse, no fusion)."""
    return flops_per_el / ((n_inputs + n_outputs) * bytes_per_el)


# ---------------------------------------------------------------------------------------------
# The roofline
# ---------------------------------------------------------------------------------------------

def ridge_point(peak_flops: float, hbm_bw: float) -> float:
    """The intensity at which memory time equals compute time: peak FLOP/s divided by bytes/s."""
    if peak_flops <= 0 or hbm_bw <= 0:
        raise ValueError("peak_flops and hbm_bw must be positive")
    return peak_flops / hbm_bw


def bound(intensity: float, peak_flops: float, hbm_bw: float) -> str:
    """Return "compute" if an op of this intensity is limited by peak FLOP/s, else "memory".

    An op exactly at the ridge point reaches peak FLOP/s, so it counts as compute-bound.
    """
    if intensity < 0:
        raise ValueError("intensity must be non-negative")
    return "compute" if intensity >= ridge_point(peak_flops, hbm_bw) else "memory"


def attainable_flops(intensity: float, peak_flops: float, hbm_bw: float) -> float:
    """The roofline itself: the best FLOP/s an op of this intensity can reach."""
    return min(peak_flops, intensity * hbm_bw)


@dataclass(frozen=True)
class Estimate:
    t_math: float   # seconds at peak FLOP/s
    t_mem: float    # seconds at peak HBM bandwidth
    lower: float    # max(t_math, t_mem): perfect overlap
    upper: float    # t_math + t_mem: no overlap
    bound: str      # "compute" or "memory"


def estimate(flops: float, nbytes: float, peak_flops: float, hbm_bw: float) -> Estimate:
    """Roofline time bounds for one op (or one step) from its FLOPs and HBM bytes."""
    t_math = flops / peak_flops
    t_mem = nbytes / hbm_bw
    return Estimate(t_math, t_mem, max(t_math, t_mem), t_math + t_mem,
                    "compute" if t_math >= t_mem else "memory")


def critical_batch(d: int, f: int, peak_flops: float, hbm_bw: float) -> int | None:
    """Smallest integer batch B (tokens) at which [B, d] @ [d, f] in bf16 is compute-bound, using exact bytes.

    Takes the ceiling of the root of B*d*f / (B*d + d*f + B*f) = ridge. Returns None if the layer can never reach the ridge:
    as B grows the intensity tends to d*f / (d + f), which can be below the ridge for small layers.
    """
    r = ridge_point(peak_flops, hbm_bw)
    denom = d * f - r * (d + f)
    if denom <= 0:
        return None
    return math.ceil(r * d * f / denom)


def ici_critical_d(peak_flops: float, link_bw: float) -> float:
    """Contracting dimension D above which a 2-chip, D-sharded bf16 matmul stays compute-bound over ICI.

    Each chip does half of 2*B*D*F FLOPs and sends a bf16[B, F] partial sum (2*B*F bytes) to the
    other, so the ICI intensity is D/2 and the condition is D/2 > peak_flops / link_bw
    (scaling book Part 1, "Network communication rooflines").
    """
    return 2.0 * peak_flops / link_bw


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def _fmt_s(t: float) -> str:
    return f"{t * 1e6:,.1f} us" if t < 1e-3 else f"{t * 1e3:,.2f} ms"


def _report_matmul(m: int, k: int, n: int, chip: Chip) -> Estimate:
    ai = arithmetic_intensity(m, k, n)
    peak, bw = chip.bf16_flops_per_device, chip.hbm_bw_per_device
    e = estimate(matmul_flops(m, k, n), matmul_bytes(m, k, n), peak, bw)
    print(f"  {chip.name}: ridge {ridge_point(peak, bw):6.1f} FLOP/B  -> {bound(ai, peak, bw)}-bound; "
          f"t_math {_fmt_s(e.t_math)}, t_mem {_fmt_s(e.t_mem)}, "
          f"estimate {_fmt_s(e.lower)} to {_fmt_s(e.upper)} per device")
    return e


def _cpu_smoke() -> int:
    for (m, k, n) in [(4096, 4096, 4096), (8, 8192, 8192)]:
        print(f"bf16 [{m}, {k}] @ [{k}, {n}]: intensity {arithmetic_intensity(m, k, n):.1f} FLOP/B")
        for name in ("v6e", "v7x"):
            _report_matmul(m, k, n, CHIPS[name])
    add = elementwise_intensity(1, 2, 1)
    print(f"bf16 elementwise add: intensity {add:.3f} FLOP/B -> memory-bound on every chip listed")
    for name in ("v6e", "v7x"):
        c = CHIPS[name]
        b = critical_batch(8192, 8192, c.bf16_flops_per_device, c.hbm_bw_per_device)
        print(f"  {name}: [B, 8192] @ [8192, 8192] becomes compute-bound at B >= {b:,} tokens")
    print(f"2-chip D-sharded matmul over one v6e ICI link (90 GB/s one way): compute-bound if "
          f"D > {ici_critical_d(CHIPS['v6e'].bf16_flops_per_chip, 90e9):,.0f}")
    print("cpu-smoke OK (arithmetic from published specs, not a measurement)")
    return 0


def _tpu_measure(m: int, k: int, n: int, warmup: int = 3, steps: int = 20) -> int:
    """Time a bf16 matmul on the attached TPU and compare with the roofline. Needs TorchTPU."""
    import torch

    # torch.tpu.get_device_properties is experimental in TorchTPU 0.2.0
    # (torch_tpu/src/torch_tpu/_internal/device/_device_module.py).
    props = torch.tpu.get_device_properties(0)
    key = DEVICE_NAMES.get(props.name)
    if key is None:
        print(f"no bandwidth figure for {props.name!r}; add it to CHIPS")
        return 1
    peak = props.bf16_flops_per_device
    bw = CHIPS[key].hbm_bw_per_device
    e = estimate(matmul_flops(m, k, n), matmul_bytes(m, k, n), peak, bw)

    device = torch.device("tpu")
    a = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    b = torch.randn(k, n, dtype=torch.bfloat16, device=device)
    # The first call compiles; warm up, then time many calls and synchronize once, because TPU
    # execution is asynchronous and the host would otherwise only time the dispatch.
    for _ in range(warmup):
        out = a @ b
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        out = a @ b
    torch.accelerator.synchronize()
    measured = (time.perf_counter() - t0) / steps
    del out

    print(f"{props.name}: bf16 [{m}, {k}] @ [{k}, {n}], intensity {arithmetic_intensity(m, k, n):.1f} FLOP/B, "
          f"{e.bound}-bound by the roofline")
    print(f"  estimate  {_fmt_s(e.lower)} (perfect overlap) to {_fmt_s(e.upper)} (no overlap)")
    print(f"  measured  {_fmt_s(measured)} per call  ->  {measured / e.lower:.2f}x the lower bound, "
          f"{matmul_flops(m, k, n) / measured / peak:.0%} of peak bf16 FLOP/s")
    if measured < e.lower:
        print("  measured is below the lower bound: check the chip figures (per chip vs per device)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="arithmetic only, no TPU needed")
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4096)
    args = ap.parse_args(argv)
    rc = _cpu_smoke()
    if not args.cpu_smoke:
        rc = rc or _tpu_measure(args.m, args.k, args.n)
    return rc


if __name__ == "__main__":
    sys.exit(main())

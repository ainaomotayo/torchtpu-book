#!/usr/bin/env python3
"""Back-of-envelope TPU hardware arithmetic for chapter 1.

Every constant below names its public source (the chapter's References list them with links).

Usage:
  python code/ch01_hardware/hardware_math.py --cpu-smoke   # arithmetic only, runs anywhere
  python code/ch01_hardware/hardware_math.py               # on a TPU VM with TorchTPU: also prints what
                                                           # torch.tpu.get_device_properties() reports
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

GIB = 2**30


@dataclass(frozen=True)
class Chip:
    name: str
    bf16_flops_per_chip: float   # FLOP/s
    hbm_bytes_per_chip: float    # bytes
    hbm_bw_per_chip: float       # bytes/s
    devices_per_chip: int        # PyTorch "tpu" devices per chip


# bf16 FLOP/s, HBM capacity and devices per chip: TorchTPU's hardware table, csrc/common/tpu_hardware.cc
# in https://github.com/google-pytorch/torch_tpu (TpuSpec::V5e/V5p/V6e/V7). HBM bandwidth: Google's
# published per-chip figures (https://cloud.google.com/tpu/docs/system-architecture-tpu-vm); the scaling
# book (https://jax-ml.github.io/scaling-book/tpus/) gives the same values rounded.
CHIPS = {
    "v5e": Chip("v5e", 197e12, 16 * GIB, 819e9, 1),
    "v5p": Chip("v5p", 459e12, 95 * GIB, 2765e9, 1),
    "v6e": Chip("v6e", 918e12, 32 * GIB, 1638e9, 1),
    "v7x": Chip("v7x", 2307e12, 192 * GIB, 7380e9, 2),
}


def mxu_flops_per_cycle(lhs_rows: int = 8, dim: int = 256, cycles: int = 4) -> float:
    """bf16 FLOPs one MXU completes per cycle.

    The scaling book (https://jax-ml.github.io/scaling-book/tpus/, "What Is a TPU?" and
    Appendix B) states that an MXU performs one bf16[lhs_rows, dim] @ bf16[dim, dim] matmul
    every `cycles` cycles: 8 rows, 256 wide, every 4 cycles from v6e on; 128 wide, every 8 cycles before v6e. A matmul of [M, K] @ [K, N]
    costs 2*M*K*N FLOPs.
    """
    return 2 * lhs_rows * dim * dim / cycles


def peak_bf16_flops(mxus_per_core: int, cores_per_chip: int, clock_hz: float,
                    dim: int = 256, cycles: int = 4) -> float:
    """Peak bf16 FLOP/s per chip from MXU geometry and clock."""
    return mxu_flops_per_cycle(dim=dim, cycles=cycles) * mxus_per_core * cores_per_chip * clock_hz


def pod_totals(chips: int, chips_per_host: int, cores_per_chip: int, chip: Chip) -> dict[str, float]:
    """Hosts, TensorCores, peak bf16 FLOP/s and HBM bytes for a group of chips."""
    return {
        "hosts": chips / chips_per_host,
        "tensorcores": chips * cores_per_chip,
        "bf16_flops": chips * chip.bf16_flops_per_chip,
        "hbm_bytes": chips * chip.hbm_bytes_per_chip,
    }


def weight_stream_seconds(param_count: float, bytes_per_param: int, chips: int, chip: Chip) -> float:
    """Lower bound on the time to read every weight once from HBM, weights split evenly over chips."""
    return param_count * bytes_per_param / chips / chip.hbm_bw_per_chip


def ici_transfer_seconds(nbytes: float, links: int, link_bw_one_way: float, hops: int,
                         hop_latency_s: float) -> float:
    """Point-to-point ICI transfer: bandwidth term plus per-hop latency (scaling book, Question 5)."""
    return nbytes / (links * link_bw_one_way) + hops * hop_latency_s


def _cpu_smoke() -> int:
    # v7x: 2 MXUs per TensorCore, 2 TensorCores per chip, about 2.2 GHz (scaling book, How to Think About TPUs).
    v7x = peak_bf16_flops(mxus_per_core=2, cores_per_chip=2, clock_hz=2.2e9)
    print(f"v7x peak from MXU geometry: {v7x / 1e12:,.0f} TFLOP/s per chip "
          f"(tpu_hardware.cc lists {CHIPS['v7x'].bf16_flops_per_chip / 1e12:,.0f})")

    # v6e pod: 16x16 chips, 8 chips per host, 1 TensorCore per chip (scaling book, How to Think About TPUs).
    pod = pod_totals(chips=256, chips_per_host=8, cores_per_chip=1, chip=CHIPS["v6e"])
    print(f"v6e 16x16 pod: {pod['hosts']:.0f} hosts, {pod['tensorcores']:.0f} TensorCores, "
          f"{pod['bf16_flops'] / 1e15:.0f} PFLOP/s bf16, {pod['hbm_bytes'] / 2**40:.0f} TiB HBM")

    # 70e9 bf16 parameters on 8 v7x chips.
    t = weight_stream_seconds(70e9, 2, 8, CHIPS["v7x"])
    print(f"70B bf16 weights on 8 v7x chips: >= {t * 1e3:.2f} ms per full read of the weights")

    # bf16[8, 128, 8192] across a v5e 4x4 slice corner to corner (scaling book, How to Think About TPUs, Question 5).
    t = ici_transfer_seconds(2 * 8 * 128 * 8192, links=2, link_bw_one_way=4.5e10, hops=6, hop_latency_s=1e-6)
    print(f"v5e 4x4 corner-to-corner transfer: {t * 1e6:.0f} us")
    print("cpu-smoke OK (arithmetic from published specs, not a measurement)")
    return 0


def _tpu_report() -> int:
    """Print what TorchTPU reports for the attached chip. Needs a TPU VM with TorchTPU installed."""
    import torch

    # torch.tpu.get_device_properties is marked experimental in TorchTPU
    # (torch_tpu/src/torch_tpu/_internal/device/_device_module.py).
    props = torch.tpu.get_device_properties(0)
    print(f"name:                {props.name}")
    print(f"devices per chip:    {props.devices_per_chip}")
    print(f"HBM per device:      {props.hbm_bytes_per_device / GIB:.1f} GiB")
    print(f"bf16 per device:     {props.bf16_flops_per_device / 1e12:,.1f} TFLOP/s")
    print(f"visible devices:     {torch.accelerator.device_count()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="arithmetic only, no TPU needed")
    args = ap.parse_args(argv)
    rc = _cpu_smoke()
    if not args.cpu_smoke:
        rc = rc or _tpu_report()
    return rc


if __name__ == "__main__":
    sys.exit(main())

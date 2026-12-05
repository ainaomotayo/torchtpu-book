#!/usr/bin/env python3
"""Chapter 2, worked problem 8: roofline estimate for a SwiGLU MLP block on one v7x device.

The block computes, for T tokens, hidden size D and intermediate size F, all in bf16:
  gate = x @ W_gate        [T, D] @ [D, F]
  up   = x @ W_up          [T, D] @ [D, F]
  h    = silu(gate) * up   elementwise over [T, F]: reads gate and up, writes h
  y    = h @ W_down        [T, F] @ [F, D]

Each op is estimated on its own, as if nothing were fused, then the block total is summed.
Matmuls are measured against the MXU peak; the elementwise op against the VPU peak.

Usage: python code/solutions/ch02/mlp_estimate.py --cpu-smoke   (pure arithmetic, runs anywhere)
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path


def _roofline():
    # `code` shadows the stdlib `code` module, so load the chapter module by path.
    path = Path(__file__).resolve().parents[2] / "ch02_rooflines" / "roofline.py"
    spec = importlib.util.spec_from_file_location("ch02_roofline", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


rl = _roofline()

# v7x VPU: about 1.8e13 bf16 FLOP/s per TensorCore (scaling book, How to Think About TPUs,
# "Calculating VPU throughput": https://jax-ml.github.io/scaling-book/tpus/); one v7x PyTorch
# device is one TensorCore (tpu_hardware.cc, devices_per_chip = 2).
V7X_VPU_BF16_PER_DEVICE = 1.8e13
# Exercise assumption, not a measured count: silu(g) * u costs about 4 FLOPs per element.
SWIGLU_FLOPS_PER_EL = 4


@dataclass(frozen=True)
class Op:
    name: str
    flops: float
    nbytes: float
    peak: float


def mlp_ops(t: int, d: int, f: int, chip: str = "v7x") -> list[Op]:
    c = rl.CHIPS[chip]
    mxu = c.bf16_flops_per_device
    return [
        Op("gate = x @ W_gate", rl.matmul_flops(t, d, f), rl.matmul_bytes(t, d, f), mxu),
        Op("up = x @ W_up", rl.matmul_flops(t, d, f), rl.matmul_bytes(t, d, f), mxu),
        Op("h = silu(gate) * up", SWIGLU_FLOPS_PER_EL * t * f, 3 * 2 * t * f, V7X_VPU_BF16_PER_DEVICE),
        Op("y = h @ W_down", rl.matmul_flops(t, f, d), rl.matmul_bytes(t, f, d), mxu),
    ]


def block_estimate(t: int, d: int, f: int, chip: str = "v7x"):
    """Return [(op, Estimate)] and the summed (lower, upper) bounds in seconds."""
    bw = rl.CHIPS[chip].hbm_bw_per_device
    rows = [(op, rl.estimate(op.flops, op.nbytes, op.peak, bw)) for op in mlp_ops(t, d, f, chip)]
    return rows, sum(e.lower for _, e in rows), sum(e.upper for _, e in rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="accepted for symmetry; this script is CPU-only")
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--d", type=int, default=4096)
    ap.add_argument("--f", type=int, default=14336)
    args = ap.parse_args(argv)
    rows, lo, hi = block_estimate(args.tokens, args.d, args.f)
    print(f"SwiGLU MLP, T={args.tokens}, D={args.d}, F={args.f}, bf16, one v7x device")
    for op, e in rows:
        print(f"  {op.name:22s} intensity {op.flops / op.nbytes:8.1f} FLOP/B  {e.bound + '-bound':14s} "
              f"t_math {e.t_math * 1e6:7.1f} us  t_mem {e.t_mem * 1e6:7.1f} us")
    ew = next(e for op, e in rows if "silu" in op.name)
    print(f"  block: {lo * 1e6:,.0f} us (overlap) to {hi * 1e6:,.0f} us (no overlap); "
          f"the elementwise op is {ew.lower / lo:.1%} of the lower bound")
    print("cpu-smoke OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

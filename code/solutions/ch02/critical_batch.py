#!/usr/bin/env python3
"""Chapter 2, worked problem 5: the batch at which a bf16 linear layer becomes compute-bound.

For [B, D] @ [D, F] in bf16 with exact byte counts, find the smallest B (tokens) whose intensity
reaches the chip's ridge point, for several layer sizes on v6e and v7x. Some layers never get there.

Usage: python code/solutions/ch02/critical_batch.py --cpu-smoke   (pure arithmetic, runs anywhere)
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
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

LAYERS = [1024, 4096, 8192]   # D = F, square layers chosen for the exercise
CHIPS = ["v6e", "v7x"]


def table() -> dict[tuple[str, int], int | None]:
    """{(chip, D): critical batch or None}, per device, bf16, D = F."""
    out = {}
    for name in CHIPS:
        c = rl.CHIPS[name]
        for d in LAYERS:
            out[(name, d)] = rl.critical_batch(d, d, c.bf16_flops_per_device, c.hbm_bw_per_device)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="accepted for symmetry; this script is CPU-only")
    ap.parse_args(argv)
    t = table()
    for name in CHIPS:
        c = rl.CHIPS[name]
        ridge = rl.ridge_point(c.bf16_flops_per_device, c.hbm_bw_per_device)
        print(f"{name} (ridge {ridge:.1f} FLOP/B)")
        for d in LAYERS:
            b = t[(name, d)]
            cap = d * d / (d + d)
            msg = f"B >= {b:,} tokens" if b is not None else f"never (intensity caps at {cap:.0f})"
            print(f"  D = F = {d:5d}: {msg}")
    print("cpu-smoke OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

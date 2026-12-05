#!/usr/bin/env python3
"""MFU from tokens per second, the 6N way (book chapter 16).

``mfu(tokens_per_s, params, peak_flops)`` is model FLOPs utilization as a fraction:

    MFU = tokens_per_s * 6 * params / peak_flops

The 6N approximation
--------------------
Training a dense transformer costs about 6 FLOPs per parameter per token: 2 in the forward
matmuls (one multiply and one add per weight) and 4 in the backward (the gradient with respect to
the activations and the gradient with respect to the weights), the scaling book's rule
("Training LLaMA 3 on TPUs", https://jax-ml.github.io/scaling-book/applied-training/). It leaves out three things,
on purpose:

* attention's quadratic term (``Q K^T`` and ``P V`` have no parameters). TorchTitan adds it; use
  ``code/ch14_fsdp/fsdp_memory.py`` (``dense_decoder_flops_per_token``) or
  ``estimate.torchtitan_flops_per_token`` here when you need TorchTitan's number;
* recomputation. Activation checkpointing makes the chip run each checkpointed forward twice, but
  MFU counts the model's FLOPs, not the hardware's; the extra work shows up as lower MFU;
* the embedding lookup, which is a gather, not a matmul. Pass ``params`` *without* embedding
  tables that are not shared with the output head (TorchTitan's "active" parameters).

Units: keep ``tokens_per_s`` and ``peak_flops`` both per chip or both per device. A v7x chip is two
PyTorch devices; TorchTitan's ``get_peak_flops`` gives 2,307e12 / 2 per device, Google's case
studies quote throughput per chip. Mixing them is off by 2x (chapter 14).

This wraps ``mfu`` from ``code/ch14_fsdp/fsdp_memory.py`` (which takes FLOPs per token) rather than
duplicating it.

Run ``python mfu.py`` (or ``--cpu-smoke``) to reproduce the MFU figures Google published for the
Muse Glimmer 30B examples. Pure arithmetic: no TPU needed, nothing to run on one.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_CH14 = Path(__file__).resolve().parents[1] / "ch14_fsdp" / "fsdp_memory.py"


def _load_ch14():
    name = "ch14_fsdp_memory"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _CH14)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fsdp_memory = _load_ch14()

# bf16 peak FLOP/s: chapter 1 and code/ch14_fsdp/fsdp_memory.py (TorchTPU's hardware table and
# TorchTitan's get_peak_flops): 2,307 TFLOP/s per v7x chip, half of it per device.
PEAK_V7X_CHIP = fsdp_memory.PEAK_BF16_FLOPS_PER_CHIP["v7x"]
PEAK_V7X_DEVICE = PEAK_V7X_CHIP / 2


def mfu(tokens_per_s: float, params: float, peak_flops: float) -> float:
    """Model FLOPs utilization, 6N approximation, as a fraction (0.38 means 38%).

    Args:
      tokens_per_s: training tokens processed per second, per chip or per device.
      params: parameters that take part in matmuls (exclude an untied embedding table).
      peak_flops: bf16 peak FLOP/s of the same unit as ``tokens_per_s``.
    """
    if tokens_per_s < 0 or params < 0:
        raise ValueError("tokens_per_s and params must be non-negative")
    return fsdp_memory.mfu(tokens_per_s, 6 * params, peak_flops)


def mfu_forward_only(tokens_per_s: float, params: float, peak_flops: float) -> float:
    """The inference (prefill) analogue: 2 FLOPs per parameter per token."""
    if tokens_per_s < 0 or params < 0:
        raise ValueError("tokens_per_s and params must be non-negative")
    return fsdp_memory.mfu(tokens_per_s, 2 * params, peak_flops)


def mfu_interval(tps: float, tps_step: float, params: float, peak_flops: float,
                 flops_per_param: int = 6) -> tuple[float, float]:
    """MFU range implied by a throughput quoted to ``tps_step`` ("~5.6k" has ``tps_step=100``)."""
    lo, hi = tps - tps_step / 2, tps + tps_step / 2
    return (fsdp_memory.mfu(lo, flops_per_param * params, peak_flops),
            fsdp_memory.mfu(hi, flops_per_param * params, peak_flops))


def consistent(published_pct: float, pct_step: float, interval: tuple[float, float]) -> bool:
    """Whether a percentage quoted to ``pct_step`` overlaps an MFU interval (fractions)."""
    lo = (published_pct - pct_step / 2) / 100
    hi = (published_pct + pct_step / 2) / 100
    return interval[0] <= hi and lo <= interval[1]


def _report() -> int:
    import estimate  # same directory

    n = estimate.param_counts(estimate.CONFIG)["active"]
    print(f"Muse Glimmer 30B matmul parameters (embedding excluded): N = {n:,}")
    print(f"v7x bf16 peak: {PEAK_V7X_CHIP / 1e12:,.0f} TFLOP/s per chip\n")
    print(f"{'published claim':58s} {'6N MFU':>14s}  {'published':>9s}  ok")
    bad = 0
    for row in estimate.PUBLISHED_6N:
        k = 2 if row["phase"] == "prefill" else 6
        lo, hi = mfu_interval(row["tps_chip"], row["tps_step"], n, PEAK_V7X_CHIP, k)
        ok = consistent(row["mfu_pct"], 1.0, (lo, hi))
        bad += not ok
        print(f"{row['label']:58s} {lo * 100:5.2f}-{hi * 100:5.2f}%  {row['mfu_pct']:8.0f}%  "
              f"{'yes' if ok else 'NO'}")
    print("\nEach row: the throughput's rounding interval through 6N (2N for prefill), against the "
          "published whole percent.")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true",
                    help="reproduce the published figures and exit 0 if all agree (same as no flag)")
    ap.add_argument("--tps", type=float, help="tokens per second per chip, to compute one MFU")
    ap.add_argument("--params", type=float, help="matmul parameters (default: Muse Glimmer 30B)")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if args.tps is not None:
        import estimate

        n = args.params if args.params else estimate.param_counts(estimate.CONFIG)["active"]
        print(f"MFU = {mfu(args.tps, n, PEAK_V7X_CHIP) * 100:.2f}% "
              f"({args.tps:,.0f} tok/s per v7x chip, N = {n:,.0f})")
        return 0
    rc = _report()
    if args.cpu_smoke:
        print("cpu-smoke: OK" if rc == 0 else "cpu-smoke: FAILED")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

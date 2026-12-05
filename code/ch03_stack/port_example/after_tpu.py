#!/usr/bin/env python3
"""Chapter 3 port example, AFTER: the same training script ported to TorchTPU.

On a TPU VM with TorchTPU installed it trains on the TPU. Anywhere else (a laptop, a GPU box) it falls
back to the CPU, runs eagerly without torch.compile, and says so: the CPU run checks the logic only.
"""
import argparse
import sys

import torch
import torch.nn.functional as F
from torch import nn

DIM, HIDDEN, BATCH = 256, 1024, 64


def build_model() -> nn.Module:
    return nn.Sequential(nn.Linear(DIM, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, DIM))


def make_batch(gen: torch.Generator, w_true: torch.Tensor):
    x = torch.randn(BATCH, DIM, generator=gen)
    return x, x @ w_true


def pick_device(force_cpu: bool = False) -> torch.device:
    """The current accelerator if it is a TPU, else the CPU."""
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    if acc is not None and acc.type == "tpu" and not force_cpu:
        return acc
    return torch.device("cpu")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cpu-smoke", action="store_true", help="use the CPU even if a TPU is present")
    args = ap.parse_args(argv)

    device = pick_device(args.cpu_smoke)
    on_tpu = device.type == "tpu"
    if on_tpu:
        print(f"device: {device} ({torch.tpu.get_device_properties().name})")
    else:
        print("device: cpu (CPU FALLBACK: no TPU found; eager, no torch.compile; checks logic only)")

    torch.manual_seed(0)
    if on_tpu:
        torch.tpu.manual_seed_all(0)
    torch.set_float32_matmul_precision("medium")

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step_fn = torch.compile(model, backend="tpu") if on_tpu else model

    gen = torch.Generator().manual_seed(0)
    w_true = torch.randn(DIM, DIM, generator=gen) / DIM**0.5
    losses = []
    for step in range(args.steps):
        x, y = make_batch(gen, w_true)
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16):
            loss = F.mse_loss(step_fn(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == args.steps - 1:
            losses.append(loss.item())
            print(f"step {step:3d}  loss {losses[-1]:.4f}")

    if on_tpu:
        torch.accelerator.synchronize()
        print(f"peak memory: {torch.accelerator.memory.max_memory_allocated() / 2**20:.1f} MiB")
    print("loss decreased" if losses[-1] < losses[0] else "loss did NOT decrease")
    return 0 if losses[-1] < losses[0] else 1


if __name__ == "__main__":
    sys.exit(main())

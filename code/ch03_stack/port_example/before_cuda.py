#!/usr/bin/env python3
"""Chapter 3 port example, BEFORE: a small single-device CUDA training script.

Needs an NVIDIA GPU. Without one it prints a message and exits 0. See after_tpu.py for the port.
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("before_cuda.py needs an NVIDIA GPU with CUDA; none found. Run after_tpu.py instead.")
        return 0
    device = torch.device("cuda")
    print(f"device: {device} ({torch.cuda.get_device_name()})")

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_float32_matmul_precision("high")

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step_fn = torch.compile(model)

    gen = torch.Generator().manual_seed(0)
    w_true = torch.randn(DIM, DIM, generator=gen) / DIM**0.5
    losses = []
    for step in range(args.steps):
        x, y = make_batch(gen, w_true)
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(step_fn(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == args.steps - 1:
            losses.append(loss.item())
            print(f"step {step:3d}  loss {losses[-1]:.4f}")

    torch.cuda.synchronize()
    print(f"peak memory: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
    print("loss decreased" if losses[-1] < losses[0] else "loss did NOT decrease")
    return 0 if losses[-1] < losses[0] else 1


if __name__ == "__main__":
    sys.exit(main())

# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""FIXTURE, not meant to run: before_port.py after the port, with every hazard removed.

port_checklist.py --cpu-smoke checks that this file has no error or warning findings. One info
finding is expected: the loss is read with .item() every 50 steps, which is a deliberate,
periodic host sync for logging.
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ["TPU_VISIBLE_DEVICES"] = "0"


def attention_qkv(qkv, heads):
    b, length, _ = qkv.shape
    q, k, v = torch.unbind(qkv.view(b, length, 3, heads, -1), dim=2)   # zero-copy split
    return q, k, v


def train(model, dataset, steps, max_steps=1000):
    dist.init_process_group(backend="tpu_dist")
    torch.accelerator.set_device_index(0)
    torch.set_float32_matmul_precision("medium")
    device = torch.device("tpu")
    model = model.to(device)
    step_fn = torch.compile(model, backend="tpu", dynamic=False)
    loader = DataLoader(dataset, batch_size=32, num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters())
    history = torch.zeros(max_steps, device=device)        # preallocated, fixed shape
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast("tpu", dtype=torch.bfloat16):
            loss = F.cross_entropy(step_fn(x), y)
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        loss.backward()
        opt.step()
        opt.zero_grad()
        history.index_copy_(0, torch.tensor([step], device=device), loss.detach()[None])
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f}")    # periodic: info only
        active = torch.where(x > 0, x, torch.zeros_like(x))
        mask = y != 0
    torch.accelerator.synchronize()
    return history, active, mask

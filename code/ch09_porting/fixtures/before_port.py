# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""FIXTURE, not meant to run: a CUDA-era training script with one of each porting hazard.

port_checklist.py --cpu-smoke scans this file and checks that every rule fires. The comment on
each line names the rule it should trigger. after_port.py is the same script after the port.
"""
import os

import einops
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ["CUDA_VISIBLE_DEVICES"] = "0"                   # cuda-env


def attention_qkv(qkv, heads):
    q, k, v = einops.rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=heads)   # rearrange-qkv
    return q, k, v


def train(model, dataset, steps):
    dist.init_process_group(backend="nccl")                # nccl-backend
    torch.cuda.set_device(0)                                # torch-cuda-api
    torch.set_float32_matmul_precision("high")              # matmul-precision
    model = model.cuda()                                    # cuda-device
    step_fn = torch.compile(model, dynamic=True)            # compile-backend, compile-dynamic-true
    loader = DataLoader(dataset, batch_size=32, num_workers=4)   # dataloader-workers
    opt = torch.optim.AdamW(model.parameters())
    history = torch.zeros(0, device="cuda")                # cuda-device
    for step, (x, y) in enumerate(loader):
        x, y = x.to("cuda"), y.to("cuda")                   # cuda-device (twice)
        with torch.autocast("cuda", dtype=torch.bfloat16):  # cuda-device
            loss = F.cross_entropy(step_fn(x), y)
        if torch.isnan(loss).any():                         # tensor-branch
            continue
        loss.backward()
        opt.step()
        opt.zero_grad()
        history = torch.cat([history, loss.detach()[None]])  # growing-tensor-in-loop
        print(f"step {step} loss {loss.item():.4f}")        # host-sync-in-loop
        active = x[x > 0]                                   # data-dependent-shape
        idx = torch.nonzero(y)                              # data-dependent-shape
    torch.cuda.synchronize()                                # torch-cuda-api
    return history, active, idx

#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Diffusers on TorchTPU: one chip (eager, then compiled), or the transformer sharded across chips.

The recipes follow https://huggingface.co/blog/hf-torchtpu and
https://dev.to/gde/hugging-face-on-tpu-transformers-v5-moe-kernels-and-diffusers-20i8:

  one chip     pipe = DiffusionPipeline.from_pretrained(model_id, dtype=torch.bfloat16)
               pipe.to("tpu")
               pipe.transformer.compile(backend="tpu", fullgraph=True, dynamic=False)
  several      one process per chip under torchrun; each rank joins the "tpu_dist" process group,
  chips        builds a DeviceMesh over the ranks, and loads the transformer with
               parallel_config=TensorParallelConfig(mesh=mesh), so each rank reads only its own
               slice of every weight named in the model's _tp_plan. Diffusers requires an
               initialized torch.distributed, no device_map, safetensors weights, and a TP degree
               that divides the attention head count.

Usage:
  python code/ch09_porting/diffusers_tp.py --cpu-smoke
      Any machine: checks the pre-flight rules this script enforces (head divisibility, refusing to
      run without a TPU) and prints the launch lines. No Diffusers import, no download.
  python code/ch09_porting/diffusers_tp.py --model stabilityai/stable-diffusion-3.5-medium --one-chip
      TPU VM, one process: eager, then compiled; times both calls at the same size.
  eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
  torchrun --nproc_per_node=$WORLD_SIZE code/ch09_porting/diffusers_tp.py \\
      --model Qwen/Qwen-Image-2.1 --transformer-class QwenImage21Transformer2DModel --heads 32
      TPU VM, one process per chip: the transformer sharded with TensorParallelConfig.

Parts of this module derive from code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py
(Apache 2.0; see NOTICE).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moe_tp import heads_divisible  # noqa: E402
from port_model import synchronize, tpu_available  # noqa: E402


def check_tp_plan(num_heads: int, world_size: int) -> list[str]:
    """The pre-flight problems Diffusers would raise for this TP setup, as readable strings."""
    problems = []
    if world_size < 1:
        problems.append("world size must be at least 1")
    elif not heads_divisible(num_heads, world_size):
        ok = [d for d in range(1, min(num_heads, 16) + 1) if heads_divisible(num_heads, d)]
        problems.append(f"TP degree {world_size} does not divide {num_heads} attention heads; use one of {ok}")
    return problems


def one_chip(model_id: str, prompt: str, size: int, steps: int) -> int:
    """Eager, then compiled, on one chip; the first compiled call compiles, the second reuses it."""
    import diffusers

    pipe = diffusers.DiffusionPipeline.from_pretrained(model_id, dtype=torch.bfloat16)
    pipe.to("tpu")
    device = torch.device("tpu")
    for label in ("eager", "compiled, first call", "compiled, second call"):
        if label.startswith("compiled") and not getattr(pipe, "_book_compiled", False):
            pipe.transformer.compile(backend="tpu", fullgraph=True, dynamic=False)
            pipe._book_compiled = True
        t0 = time.perf_counter()
        pipe(prompt, height=size, width=size, num_inference_steps=steps)
        synchronize(device)
        print(f"{label}: {time.perf_counter() - t0:.1f} s")
    return 0


def build_tp_pipeline(model_id: str, transformer_class: str, *, dtype: torch.dtype = torch.bfloat16,
                      compile_transformer: bool = True, pipeline_class: str = "DiffusionPipeline") -> Any:
    """Each rank loads only its slice of the transformer; text encoders and the VAE are local copies."""
    if not tpu_available():
        raise RuntimeError("build_tp_pipeline needs TPU chips and one process per chip (torchrun)")
    import diffusers
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    if not hasattr(diffusers, "TensorParallelConfig"):
        raise ImportError("this diffusers has no TensorParallelConfig; install a current release")
    if not dist.is_initialized():
        dist.init_process_group(backend="tpu_dist")
    mesh = DeviceMesh("tpu", list(range(dist.get_world_size())))
    transformer = getattr(diffusers, transformer_class).from_pretrained(
        model_id, subfolder="transformer", dtype=dtype,
        parallel_config=diffusers.TensorParallelConfig(mesh=mesh))
    pipe = getattr(diffusers, pipeline_class).from_pretrained(model_id, transformer=transformer, dtype=dtype)
    for name, comp in pipe.components.items():
        if name != "transformer" and isinstance(comp, nn.Module):
            comp.to("tpu")
    if compile_transformer:
        pipe.transformer.compile(backend="tpu", fullgraph=True, dynamic=False)
    return pipe


def cpu_smoke() -> int:
    ok = True
    for heads, ws in ((32, 4), (32, 3), (24, 8)):
        probs = check_tp_plan(heads, ws)
        print(f"{heads} heads, TP={ws}: " + ("ok" if not probs else probs[0]))
    ok &= check_tp_plan(32, 4) == [] and check_tp_plan(32, 3) != []
    try:
        build_tp_pipeline("Qwen/Qwen-Image-2.1", "QwenImage21Transformer2DModel")
        refused = False
    except (RuntimeError, ImportError) as e:
        refused = True
        print(f"build_tp_pipeline without a TPU: refused ({type(e).__name__})")
    ok &= refused or tpu_available()
    print("diffusers installed:", importlib.util.find_spec("diffusers") is not None)
    print("launch on a TPU VM:\n"
          "  eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')\n"
          "  torchrun --nproc_per_node=$WORLD_SIZE code/ch09_porting/diffusers_tp.py --model ... ")
    print("\ncpu-smoke: OK" if ok else "\ncpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--one-chip", action="store_true", help="no sharding: pipe.to('tpu') then compile")
    ap.add_argument("--transformer-class", default="QwenImage21Transformer2DModel")
    ap.add_argument("--heads", type=int, default=None, help="num_attention_heads from transformer/config.json")
    ap.add_argument("--prompt", default="a corgi astronaut planting a flag on a pizza moon")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    if not args.model:
        ap.print_help()
        return 0
    if not tpu_available():
        print("No TPU found: this path needs a TPU VM with TorchTPU. Use --cpu-smoke here.")
        return 1
    if args.one_chip:
        return one_chip(args.model, args.prompt, args.size, args.steps)
    import torch.distributed as dist

    dist.init_process_group(backend="tpu_dist")
    if args.heads is not None:
        probs = check_tp_plan(args.heads, dist.get_world_size())
        if probs:
            print(probs[0])
            return 1
    pipe = build_tp_pipeline(args.model, args.transformer_class)
    image = pipe(args.prompt, height=args.size, width=args.size, num_inference_steps=args.steps).images[0]
    if dist.get_rank() == 0:          # every rank runs the pipeline; save once
        image.save("tp_output.png")
        print("saved tp_output.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

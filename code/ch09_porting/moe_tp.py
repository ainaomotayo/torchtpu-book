#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""The arithmetic behind two chapter 9 tools: the Kernels Hub MoE kernel and tensor parallelism.

Pure PyTorch, any device, no Hugging Face libraries needed:

  ragged_dot_reference()          grouped matmul with rows sorted by expert, weights [G, N, K]: the
                                  operation tengomucho/ragged-dot-tpu runs as one Pallas kernel.
                                  Shapes never depend on the routing, so one compiled graph serves
                                  every routing decision (checked with torch.compile here).
  moe_decode_weight_bytes()       expert-weight bytes one MoE layer touches per decode step, for a
                                  gather path (one weight slab per token-expert pair) and a grouped
                                  path (each active expert once). A model, not a measurement.
  tensor_parallel_linear_parity() a colwise layer then a rowwise layer over P shards, summed by one
                                  all-reduce, equals the unsharded MLP.

The shapes used in --cpu-smoke are a Qwen3-30B-A3B-shaped layer (128 experts, top-8, hidden 2048,
expert intermediate 768), and the numbers it prints match
https://dev.to/gde/hugging-face-on-tpu-transformers-v5-moe-kernels-and-diffusers-20i8.

Parts of this module derive from code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py
(Apache 2.0; see NOTICE).

Usage:
  python code/ch09_porting/moe_tp.py --cpu-smoke     # any machine; there is no TPU path, the math
                                                    # is the same on every device
"""
from __future__ import annotations

import argparse
import sys

import torch
import torch.nn.functional as F


def ragged_dot_reference(lhs: torch.Tensor, rhs: torch.Tensor, group_sizes: torch.Tensor) -> torch.Tensor:
    """out[start_g:end_g] = lhs[start_g:end_g] @ rhs[g].T, rows sorted by group.

    rhs is stored [num_groups, out_features, in_features], the layout Hugging Face experts use, so
    no transposed copy is made. Rows past group_sizes.sum() come back as zeros. Accumulates in at
    least float32. A correctness reference: it gathers one weight slab per row.
    """
    num_groups = rhs.shape[0]
    ends = torch.cumsum(group_sizes, dim=0)
    rows = torch.arange(lhs.shape[0], device=lhs.device)
    group_of_row = torch.searchsorted(ends, rows, right=True)
    valid = group_of_row < num_groups
    w = rhs[group_of_row.clamp(max=num_groups - 1)]
    acc = torch.promote_types(lhs.dtype, torch.float32)
    out = torch.einsum("mk,mnk->mn", lhs.to(acc), w.to(acc)).to(lhs.dtype)
    return torch.where(valid[:, None], out, torch.zeros_like(out))


def ragged_dot_loop(lhs: torch.Tensor, rhs: torch.Tensor, group_sizes: torch.Tensor) -> torch.Tensor:
    """The obvious Python loop over groups, for checking ragged_dot_reference. Its slicing depends
    on group_sizes values (.tolist() is a host sync), so it is not what you want on a TPU."""
    out = torch.zeros(lhs.shape[0], rhs.shape[1], dtype=lhs.dtype)
    start = 0
    for g, n in enumerate(group_sizes.tolist()):
        out[start:start + n] = (lhs[start:start + n].double() @ rhs[g].double().T).to(lhs.dtype)
        start += n
    return out


def moe_decode_weight_bytes(batch: int, top_k: int, num_experts: int, hidden: int, moe_inter: int,
                            dtype_bytes: int = 2) -> dict[str, float]:
    """Expert-weight bytes one MoE layer touches in one decode step (back of the envelope).

    pairs = batch * top_k token-expert pairs; a gated expert holds 3 * hidden * moe_inter weights.
    gathered_bytes: a gather path (transformers' "batched_mm") materializes one slab per pair.
    grouped_bytes: a grouped matmul reads each active expert once; with uniform routing the
    expected number of active experts is E * (1 - (1 - k/E) ** batch).
    """
    per_expert = 3 * hidden * moe_inter * dtype_bytes
    pairs = batch * top_k
    active = num_experts * (1.0 - (1.0 - top_k / num_experts) ** batch)
    return {"pairs": float(pairs), "expected_active_experts": active, "bytes_per_expert": float(per_expert),
            "gathered_bytes": float(pairs * per_expert), "grouped_bytes": active * per_expert,
            "ratio": pairs / active}


def tensor_parallel_linear_parity(hidden: int = 64, inter: int = 256, tp_degree: int = 4,
                                  tokens: int = 8, seed: int = 0) -> dict[str, float]:
    """Colwise up-projection, elementwise GELU, rowwise down-projection, over `tp_degree` shards.

    Colwise splits the first weight's output features, so each shard computes a slice of the
    activations with no communication; rowwise splits the second weight's input features to match,
    so each shard holds a partial sum of the full output; one all-reduce (a sum here) recovers it.
    """
    if inter % tp_degree:
        raise ValueError(f"tp_degree={tp_degree} must divide inter={inter}")
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g, dtype=torch.float64)
    w_up = torch.randn(inter, hidden, generator=g, dtype=torch.float64)
    w_down = torch.randn(hidden, inter, generator=g, dtype=torch.float64)
    full = F.gelu(x @ w_up.T) @ w_down.T
    shard = inter // tp_degree
    partials = [F.gelu(x @ w_up[r * shard:(r + 1) * shard].T) @ w_down[:, r * shard:(r + 1) * shard].T
                for r in range(tp_degree)]
    reduced = torch.stack(partials).sum(0)
    return {"tp_degree": float(tp_degree), "max_abs_diff": (reduced - full).abs().max().item(),
            "weight_fraction_per_rank": 1.0 / tp_degree}


def heads_divisible(num_heads: int, tp_degree: int) -> bool:
    """Diffusers refuses a TP degree that does not divide the attention head count."""
    return tp_degree > 0 and num_heads % tp_degree == 0


def compiled_graphs_for_routings(num_routings: int = 3, seed: int = 0) -> int:
    """Compiles ragged_dot_reference once (fullgraph, dynamic=False) and feeds it different
    routings; returns how many graphs Dynamo built. Expected: 1."""
    count = 0

    def backend(gm, example_inputs):
        nonlocal count
        count += 1
        return gm.forward

    torch._dynamo.reset()
    fn = torch.compile(ragged_dot_reference, backend=backend, fullgraph=True, dynamic=False)
    g = torch.Generator().manual_seed(seed)
    lhs = torch.randn(16, 8, generator=g)
    rhs = torch.randn(4, 6, 8, generator=g)
    for i in range(num_routings):
        cuts = torch.sort(torch.randint(0, 17, (3,), generator=g)).values
        sizes = torch.diff(torch.cat([torch.tensor([0]), cuts, torch.tensor([16])]))
        fn(lhs, rhs, sizes)
    return count


def cpu_smoke() -> int:
    ok = True
    g = torch.Generator().manual_seed(0)
    lhs, rhs = torch.randn(12, 8, generator=g), torch.randn(4, 5, 8, generator=g)
    sizes = torch.tensor([4, 3, 0, 5])
    err = (ragged_dot_reference(lhs, rhs, sizes) - ragged_dot_loop(lhs, rhs, sizes)).abs().max().item()
    print(f"ragged_dot_reference vs a per-group loop, group sizes {sizes.tolist()}: max|diff| {err:.1e}")
    ok &= err < 1e-5
    n = compiled_graphs_for_routings()
    print(f"one compiled ragged dot, 3 different routings: {n} graph(s)")
    ok &= n == 1
    for b in (1, 8, 64):
        r = moe_decode_weight_bytes(b, 8, 128, 2048, 768)
        print(f"Qwen3-30B-A3B-shaped MoE layer, batch {b:2d}: gather path {r['gathered_bytes'] / 1e9:5.2f} GB,"
              f" grouped {r['grouped_bytes'] / 1e9:4.2f} GB ({r['ratio']:.1f}x)")
    tp = tensor_parallel_linear_parity()
    print(f"colwise + rowwise over {int(tp['tp_degree'])} shards, one all-reduce:"
          f" max|diff| vs full = {tp['max_abs_diff']:.2e}")
    ok &= tp["max_abs_diff"] < 1e-9
    print("TP degree that divides 32 heads:", [d for d in range(1, 9) if heads_divisible(32, d)])
    print("\ncpu-smoke: OK" if ok else "\ncpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the checks (any machine)")
    args = ap.parse_args(argv)
    if not args.cpu_smoke:
        ap.print_help()
        return 0
    return cpu_smoke()


if __name__ == "__main__":
    sys.exit(main())

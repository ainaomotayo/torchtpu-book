#!/usr/bin/env python3
"""FSDP memory, traffic and MFU arithmetic (book chapter 14).

Everything here is plain Python arithmetic; it runs anywhere.

Memory per FSDP shard
---------------------
Under FSDP (ZeRO-3) every rank of the sharding group keeps ``1 / n`` of each parameter, of its
gradient and of its optimizer state ("FSDP best practices",
https://torchtpu.readthedocs.io/en/0.2.0/case_studies_fsdp/: "each TPU core stores only a
1 / world_size slice of the model"). The persistent training state per shard is therefore

    memory_per_chip = params * (bytes_param + bytes_grad + optimizer_bytes_per_param) / n_chips

``n_chips`` is the number of shards: the size of the FSDP group. On v7x TorchTPU exposes each chip
as two devices with 96 GiB of HBM each, so pass the device count and compare with 96 GiB.

Three byte budgets appear in the sources:

* ``bytes_param=2, bytes_grad=0, optimizer_bytes_per_param=8``: the scaling book's rule of thumb,
  bf16 parameters plus two fp32 Adam moments, 10 bytes per parameter, gradients not counted
  ("How to Parallelize a Transformer for Training", https://jax-ml.github.io/scaling-book/training/,
  footnote 2 and "Takeaways").
* ``2, 2, 8`` (the defaults): the same with bf16 gradients kept as well, 12 bytes per parameter.
* ``4, 4, 8``: what the TorchTitan TPU recipes keep. Master weights are fp32
  (the Llama3-8B v6e-8 recipe says "Master weights are float32",
  https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/recipes/trillium/llama3-8b/v6e-8/README.md),
  the sharded gradient has the parameter's dtype, and AdamW keeps two fp32 moments:
  16 bytes per parameter. The bf16 copy exists only while a layer is gathered.

What this leaves out: activations, the transient unsharded weights of the layers being computed
(``allgather_peak_bytes``), temporaries, and the copy of parameters and optimizer state the
in-graph optimizer holds because step inputs are not donated today
("Guide to optimizing LLMs on TorchTPU", section 8,
https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/torch-tpu-optimization-guide.md).

Run ``python fsdp_memory.py`` for a table for a 70B model.
"""
from __future__ import annotations

import argparse
import math

GiB = 2**30

# name -> (bytes_param, bytes_grad, optimizer_bytes_per_param), see the module docstring
POLICIES: dict[str, tuple[int, int, int]] = {
    "scaling_book": (2, 0, 8),
    "bf16_params_and_grads": (2, 2, 8),
    "fp32_master": (4, 4, 8),
}

# HBM per PyTorch device in bytes, from book chapter 1 (TorchTPU's csrc/common/tpu_hardware.cc,
# https://github.com/google-pytorch/torch_tpu/blob/main/csrc/common/tpu_hardware.cc):
# v6e 32 GiB per chip = per device; v7x 192 GiB per chip, 96 GiB per device (two devices per chip).
HBM_PER_DEVICE = {"v6e": 32 * GiB, "v7x": 96 * GiB}

# bf16 peak FLOP/s per chip: get_peak_flops() in TorchTitan's torchtitan/tools/utils.py (918e12 for
# v6e; 2307e12 / 2 per v7x device, so 2307e12 per chip).
PEAK_BF16_FLOPS_PER_CHIP = {"v6e": 918e12, "v7x": 2307e12}


def memory_per_chip(params: float, n_chips: int, bytes_param: int = 2, bytes_grad: int = 2,
                    optimizer_bytes_per_param: int = 8) -> float:
    """Bytes of persistent training state on each of ``n_chips`` FSDP shards.

    ``params * (bytes_param + bytes_grad + optimizer_bytes_per_param) / n_chips``. With
    ``n_chips=1`` this is the unsharded (or plain data-parallel) footprint.
    """
    if n_chips < 1:
        raise ValueError(f"n_chips must be >= 1, got {n_chips}")
    if params < 0 or min(bytes_param, bytes_grad, optimizer_bytes_per_param) < 0:
        raise ValueError("params and byte counts must be non-negative")
    return params * (bytes_param + bytes_grad + optimizer_bytes_per_param) / n_chips


def allgather_peak_bytes(layer_params: float, gather_bytes: int = 2, layers_in_flight: int = 2) -> float:
    """Transient bytes of unsharded weights while layers are being computed.

    FSDP gathers a layer's full weights (in the gather dtype, bf16 in the TPU recipes) just before
    use. With per-layer activation checkpointing they are freed after the layer
    (FSDP best practices, item 2), so at most the current layer and the one being
    gathered ahead of it are full at once: ``layers_in_flight=2``. Without checkpointing the
    gathered weights stay alive until backward, which is ``layers_in_flight = n_layers``.
    """
    if layers_in_flight < 1:
        raise ValueError("layers_in_flight must be >= 1")
    return layer_params * gather_bytes * layers_in_flight


def min_shards_to_fit(params: float, hbm_bytes: float, bytes_param: int = 2, bytes_grad: int = 2,
                      optimizer_bytes_per_param: int = 8, headroom: float = 0.0) -> int:
    """Smallest FSDP group size whose persistent state fits in ``(1 - headroom) * hbm_bytes``.

    ``headroom`` is the fraction of HBM you keep for activations, gathered layers and temporaries.
    """
    if not 0.0 <= headroom < 1.0:
        raise ValueError("headroom must be in [0, 1)")
    total = memory_per_chip(params, 1, bytes_param, bytes_grad, optimizer_bytes_per_param)
    return max(1, math.ceil(total / (hbm_bytes * (1.0 - headroom))))


def fsdp_comm_bytes_per_step(params: float, n_chips: int, gather_bytes: int = 2, reduce_bytes: int = 4,
                             regathers_in_backward: int = 1) -> float:
    """Bytes one rank sends per step for FSDP's collectives (ring algorithms).

    Based on ``fsdp_bytes_per_step`` in the author's sample code
    (https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py,
    Apache 2.0; see NOTICE). An all-gather or reduce-scatter of P elements moves (n-1)/n of P per
    rank (chapter 13). Forward gathers every weight once, checkpointed backward gathers it again
    (``regathers_in_backward=1``), and the gradient is reduce-scattered once in ``reduce_bytes``
    (fp32 in the TPU recipes).
    """
    if n_chips < 1:
        raise ValueError(f"n_chips must be >= 1, got {n_chips}")
    frac = (n_chips - 1) / n_chips
    return (1 + regathers_in_backward) * params * gather_bytes * frac + params * reduce_bytes * frac


def dense_decoder_active_params(dim: int, n_layers: int, n_heads: int, n_kv_heads: int, head_dim: int,
                                ffn_dim: int, vocab: int) -> int:
    """Matmul-active parameters of a Llama-style decoder, as TorchTitan counts them for MFU.

    ``get_nparams_and_active_nparams`` in TorchTitan's torchtitan/models/utils.py: every parameter counts
    except embedding tables not shared with the output head. Per layer: q and o projections
    (``dim * n_heads * head_dim`` each), k and v (``dim * n_kv_heads * head_dim`` each), the three
    SwiGLU matrices (``dim * ffn_dim`` each) and two RMSNorm weights; then the final norm and the
    output head (``vocab * dim``).
    """
    attn = 2 * dim * n_heads * head_dim + 2 * dim * n_kv_heads * head_dim
    ffn = 3 * dim * ffn_dim
    per_layer = attn + ffn + 2 * dim
    return n_layers * per_layer + dim + vocab * dim


def attention_flops_per_token(n_layers: int, n_heads: int, head_dim: int, seq_len: int) -> int:
    """TorchTitan's ``quadratic_attention_flops_per_token`` summed over layers.

    ``6 * n_heads * (qk_head_dim + v_head_dim) * seq_len`` per layer, with no discount for the causal
    mask and no count for recomputation (TorchTitan's torchtitan/models/utils.py,
    https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/models/utils.py).
    """
    return n_layers * 6 * n_heads * (head_dim + head_dim) * seq_len


def dense_decoder_flops_per_token(dim: int, n_layers: int, n_heads: int, n_kv_heads: int, head_dim: int,
                                  ffn_dim: int, vocab: int, seq_len: int) -> int:
    """Training FLOPs per token: ``6 * active params + attention`` (TorchTitan's MFU convention)."""
    return (6 * dense_decoder_active_params(dim, n_layers, n_heads, n_kv_heads, head_dim, ffn_dim, vocab)
            + attention_flops_per_token(n_layers, n_heads, head_dim, seq_len))


def mfu(tokens_per_s_per_chip: float, flops_per_token: float, peak_flops_per_chip: float) -> float:
    """Model FLOPs utilization as a fraction: achieved model FLOP/s over the chip's bf16 peak.

    Keep both numbers per chip, or both per device. TorchTPU exposes a v7x chip as two devices and
    TorchTitan's ``get_peak_flops`` returns 2307e12 / 2 per device; mixing a per-device rate with a
    per-chip peak is off by 2x.
    """
    if peak_flops_per_chip <= 0:
        raise ValueError("peak_flops_per_chip must be positive")
    return tokens_per_s_per_chip * flops_per_token / peak_flops_per_chip


# Llama 3 8B shape: ``_8b`` in TorchTitan's torchtitan/models/llama3/__init__.py: dim 4096, 32 layers,
# 32 heads, 8 KV heads, head_dim 128, vocab 128256, FFN hidden compute_ffn_hidden_dim(4096,
# multiple_of=1024, ffn_dim_multiplier=1.3) = 14336.
LLAMA3_8B = dict(dim=4096, n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128, ffn_dim=14336, vocab=128256)

# Llama 3 70B parameter count: "Training LLaMA 3 on TPUs" (scaling book Part 6,
# https://jax-ml.github.io/scaling-book/applied-training/): FFW 56.3e9 +
# vocab 2.1e9 + attention 12e9 = 70.4e9.
LLAMA3_70B_PARAMS = 56.3e9 + 2.1e9 + 12e9


def _table(params: float) -> None:
    print(f"Persistent state per FSDP shard for {params / 1e9:.1f}B parameters (GiB; activations excluded)")
    header = f"{'shards':>7} " + " ".join(f"{name:>22}" for name in POLICIES)
    print(header)
    for n in (1, 8, 16, 32, 64, 128, 256, 512):
        row = " ".join(f"{memory_per_chip(params, n, *b) / GiB:22.1f}" for b in POLICIES.values())
        print(f"{n:7d} {row}")
    for name, b in POLICIES.items():
        for chip, hbm in HBM_PER_DEVICE.items():
            print(f"   {name:22s} fits {chip} ({hbm / GiB:.0f} GiB per device) from "
                  f"{min_shards_to_fit(params, hbm, *b)} shards, state only")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--params", type=float, default=LLAMA3_70B_PARAMS, help="parameter count")
    args = ap.parse_args(argv)
    _table(args.params)
    f = dense_decoder_flops_per_token(**LLAMA3_8B, seq_len=8192)
    print(f"Llama 3 8B, seq 8192: {f / 1e9:.2f} GFLOP per token; at 5,383 tok/s/chip on v6e "
          f"MFU = {mfu(5383, f, PEAK_BF16_FLOPS_PER_CHIP['v6e']) * 100:.2f}% (recipe README: 33.96%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

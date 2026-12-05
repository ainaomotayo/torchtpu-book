#!/usr/bin/env python3
"""Inference arithmetic for chapter 17: parameters, KV cache bytes, prefill and decode time.

The formulas are the roofline model of How to Scale Your Model, Parts 4 and 7 ("All the
Transformer Math You Need to Know", https://jax-ml.github.io/scaling-book/transformers/, and "All
About Transformer Inference", https://jax-ml.github.io/scaling-book/inference/), restated for
PyTorch serving on TPU.
They are estimates: lower bounds that assume perfect overlap of HBM reads with compute and ignore
everything that is not a matmul or an attention read. A measurement is expected at or above them.

Inputs, and where they come from:

* Chip figures per PyTorch device: the same numbers as chapter 2 (code/ch02_rooflines/roofline.py):
  bf16 FLOP/s from TorchTPU's hardware table (csrc/common/tpu_hardware.cc,
  https://github.com/google-pytorch/torch_tpu/blob/main/csrc/common/tpu_hardware.cc), HBM bandwidth
  from Google's published per-chip figures
  (https://cloud.google.com/tpu/docs/system-architecture-tpu-vm), HBM capacity from chapter 1
  (16 GiB v5e, 32 GiB v6e, 96 GiB per v7x device). The practical v7x figure, 3,207 GB/s per
  device, is chapter 1's ("Spec sheet bandwidths are theoretical peaks").
* LLaMA 2-13B: the configuration table in "All About Transformer Inference" ("What about memory?").
* Muse Glimmer 30B: ``Config`` in "Muse Glimmer 30B: autoregressive decoding"
  (https://torchtpu.readthedocs.io/en/0.2.0/case_studies_muse_glimmer_30b_inference/) (52 layers,
  d_model 6,656, d_ff 19,968, 32 query heads and 2 KV heads of 128, vocabulary 202,048, a sliding
  window of 2,048 in three of every four layers, an attention output gate, an untied LM head, logits
  for the last position only). Parameter counts match chapter 16 (code/ch16_case_study/estimate.py).

Usage:
  python code/ch17_inference_math/kv_cache.py --cpu-smoke
      prints the chapter's worked numbers and checks them; ends with ``cpu-smoke: OK``
  python code/ch17_inference_math/kv_cache.py --model muse-glimmer-30b --batch 1 --context 27 \
      --measured-tpot-ms 23.58
      predicts the decode step for one configuration and compares a TPOT you measured
  python code/ch17_inference_math/kv_cache.py --tpu
      on a TPU VM with TorchTPU: streams a stack of bf16 weights through a small token batch, the
      shape of a decode step, and compares the time with bytes / HBM bandwidth
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time

GiB = 2**30
HOP_LATENCY_S = 1e-6          # scaling book Part 3, "typically around 1us" per ICI hop (chapter 13)
ICI_LINK_BW = 90e9            # bytes/s per link one way, v6e and v7x (chapter 1)


# ----------------------------------------------------------------------------------------------- #
# Hardware                                                                                         #
# ----------------------------------------------------------------------------------------------- #

@dataclasses.dataclass(frozen=True)
class Device:
    """One PyTorch device (a v7x chip is two of these)."""
    name: str
    bf16_flops: float     # FLOP/s
    hbm_bw: float         # bytes/s
    hbm_bytes: float      # bytes


DEVICES = {
    # code/ch02_rooflines/roofline.py CHIPS (per device); HBM capacity from chapter 1.
    "v5e": Device("v5e", 197e12, 819e9, 16 * GiB),
    "v6e": Device("v6e", 918e12, 1638e9, 32 * GiB),
    "v7x": Device("v7x device", 2307e12 / 2, 7380e9 / 2, 96 * GiB),
}
V7X_PRACTICAL_BW = 3207e9     # chapter 1: practical HBM bandwidth per v7x device


def ridge(device: Device) -> float:
    """FLOPs per byte at which a bf16 op stops being HBM-bound (chapter 2)."""
    return device.bf16_flops / device.hbm_bw


# ----------------------------------------------------------------------------------------------- #
# Models                                                                                           #
# ----------------------------------------------------------------------------------------------- #

@dataclasses.dataclass(frozen=True)
class Model:
    name: str
    layers: int
    d_model: int
    d_ff: int
    q_heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    attn_gate: bool = False          # an extra D x (N*H) projection per layer (Muse Glimmer)
    tied_embeddings: bool = False
    norms_per_layer: int = 2
    window: int | None = None        # sliding window of the local layers, if any
    global_every: int = 1            # one global (full attention) layer every this many layers

    @property
    def global_layers(self) -> int:
        return self.layers // self.global_every if self.window else self.layers

    @property
    def window_layers(self) -> int:
        return self.layers - self.global_layers


LLAMA2_13B = Model("LLaMA 2-13B", layers=40, d_model=5120, d_ff=13824, q_heads=40, kv_heads=40,
                   head_dim=128, vocab=32000)                       # scaling book, Part 7
MUSE_GLIMMER_30B = Model("Muse Glimmer 30B", layers=52, d_model=6656, d_ff=19968, q_heads=32,
                         kv_heads=2, head_dim=128, vocab=202048, attn_gate=True,
                         norms_per_layer=4, window=2048, global_every=4)
# ^ "Muse Glimmer 30B: autoregressive decoding", Config and DecoderLayer (4 RMSNorms with
#   weights per layer; qk_norm and embed_norm have none) and "one full NoPE causal attention layer
#   every four blocks": 13 global layers and 39 sliding-window layers.
MODELS = {"llama2-13b": LLAMA2_13B, "muse-glimmer-30b": MUSE_GLIMMER_30B}


def param_counts(m: Model) -> dict[str, int]:
    """Parameters by group, counted from the shapes (scaling book Part 4's accounting)."""
    d = m.d_model
    q = o = d * m.q_heads * m.head_dim
    k = v = d * m.kv_heads * m.head_dim
    gate = d * m.q_heads * m.head_dim if m.attn_gate else 0
    attn = q + k + v + o + gate                    # 2DNH + 2DKH (+ the gate)
    ffn = 3 * d * m.d_ff                           # SwiGLU: up, gate, down
    embed = m.vocab * d
    head = 0 if m.tied_embeddings else m.vocab * d
    norms = m.layers * m.norms_per_layer * d + d
    layers = m.layers * (attn + ffn)
    total = layers + embed + head + norms
    return {"attention": m.layers * attn, "ffn": m.layers * ffn, "layers": layers, "embed": embed,
            "head": head, "norms": norms, "total": total,
            # A decode or prefill step multiplies by every weight except the embedding table, which
            # is a lookup of B rows. With tied embeddings the table is also the LM head and is read.
            "active": total - (0 if m.tied_embeddings else embed)}


def weight_bytes_per_step(m: Model, bytes_per_param: float = 2) -> float:
    """HBM bytes of weights one forward step reads: every weight except the embedding table."""
    return param_counts(m)["active"] * bytes_per_param


def weight_bytes_resident(m: Model, bytes_per_param: float = 2) -> float:
    """HBM bytes the weights occupy: every parameter, the embedding table included."""
    return param_counts(m)["total"] * bytes_per_param


# ----------------------------------------------------------------------------------------------- #
# KV cache                                                                                         #
# ----------------------------------------------------------------------------------------------- #

def kv_bytes(layers: int, kv_heads: int, head_dim: int, seq: int, batch: int,
             bytes_per_el: int = 2) -> int:
    """Bytes of KV cache for ``batch`` sequences of ``seq`` tokens.

    Counts both K and V: ``2 * layers * kv_heads * head_dim * seq * batch * bytes_per_el``. The
    leading 2 is K plus V. ``kv_heads`` is the number of KV heads, not query heads: MHA has as many
    as query heads, GQA fewer, MQA one. ``bytes_per_el`` is 2 for a bf16 cache and 1 for fp8.
    No padding, no page rounding and no layout overhead are included.
    """
    for name, val in (("layers", layers), ("kv_heads", kv_heads), ("head_dim", head_dim),
                      ("seq", seq), ("batch", batch), ("bytes_per_el", bytes_per_el)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return 2 * layers * kv_heads * head_dim * seq * batch * bytes_per_el


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_el: int = 2) -> int:
    """KV bytes one token adds across all layers (K and V)."""
    return kv_bytes(layers, kv_heads, head_dim, 1, 1, bytes_per_el)


def model_kv_bytes(m: Model, seq: int, batch: int = 1, bytes_per_el: int = 2,
                   cap_window: bool = True) -> int:
    """KV bytes for a model, with sliding-window layers holding at most ``window`` positions.

    ``cap_window=False`` gives the size of a cache that keeps every position in every layer, as the
    Muse Glimmer case study's StaticCache does for its short runs.
    """
    if not m.window or not cap_window:
        return kv_bytes(m.layers, m.kv_heads, m.head_dim, seq, batch, bytes_per_el)
    return (kv_bytes(m.global_layers, m.kv_heads, m.head_dim, seq, batch, bytes_per_el)
            + kv_bytes(m.window_layers, m.kv_heads, m.head_dim, min(seq, m.window), batch, bytes_per_el))


def kv_heads_per_device(kv_heads: int, tp: int) -> int:
    """KV heads each device holds under tensor parallelism of degree ``tp``.

    Up to ``tp == kv_heads`` each device holds kv_heads / tp heads. Beyond that, each device still
    needs one whole head, so heads are replicated (scaling book Part 7: shard KV over heads up to K,
    then over the batch).
    """
    if tp < 1 or kv_heads < 1:
        raise ValueError("tp and kv_heads must be >= 1")
    return math.ceil(kv_heads / tp)


# ----------------------------------------------------------------------------------------------- #
# Time                                                                                             #
# ----------------------------------------------------------------------------------------------- #

def decode_step_time(params_bytes: float, kv_bytes: float, hbm_bw: float) -> float:
    """Lower bound on one decode step, in seconds: every weight byte and every KV byte read once.

    This is the scaling book's "theoretical min step time" for small batches, where the step is
    memory-bound: (weights + batch * KV per sequence) / HBM bandwidth. ``kv_bytes`` is the KV of the
    whole batch. For one sequence it is also the TPOT floor.
    """
    if hbm_bw <= 0 or params_bytes < 0 or kv_bytes < 0:
        raise ValueError("need hbm_bw > 0 and non-negative byte counts")
    return (params_bytes + kv_bytes) / hbm_bw


def decode_step_time_general(batch: int, active_params: float, params_bytes: float,
                             kv_bytes_total: float, peak_flops: float, hbm_bw: float) -> float:
    """Decode step with the weight matmuls allowed to become compute-bound (scaling book Part 7).

    Attention reads the KV cache and is always bandwidth-bound; the linear layers cost
    max(2 * batch * params / FLOP/s, weight bytes / bandwidth).
    """
    t_attn = kv_bytes_total / hbm_bw
    t_linear = max(2.0 * batch * active_params / peak_flops, params_bytes / hbm_bw)
    return t_attn + t_linear


def prefill_attention_flops(tokens: int, layers: int, q_heads: int, head_dim: int,
                            window: int | None = None) -> int:
    """Causal attention FLOPs for one prompt: QK^T and AV, 4 FLOPs per (query, key, head, dim).

    Each query attends to the keys at or before it (at most ``window`` of them), so the number of
    (query, key) pairs is sum over i of min(i, window).
    """
    t = tokens
    if window is None or t <= window:
        pairs = t * (t + 1) // 2
    else:
        pairs = window * (window + 1) // 2 + (t - window) * window
    return 4 * pairs * q_heads * head_dim * layers


def model_prefill_attention_flops(m: Model, tokens: int) -> int:
    if not m.window:
        return prefill_attention_flops(tokens, m.layers, m.q_heads, m.head_dim)
    return (prefill_attention_flops(tokens, m.global_layers, m.q_heads, m.head_dim)
            + prefill_attention_flops(tokens, m.window_layers, m.q_heads, m.head_dim, m.window))


def prefill_time(tokens: int, active_params: float, params_bytes: float, peak_flops: float,
                 hbm_bw: float, attn_flops: float = 0.0) -> float:
    """Lower bound on a prefill of ``tokens`` tokens (summed over the prompts in the step), seconds.

    max(FLOPs / peak, weight bytes / bandwidth) with FLOPs = 2 * params * tokens + attention. For
    any prompt longer than the device's ridge point (about 313 tokens on v7x) the first term wins:
    prefill is compute-bound and its floor is the TTFT floor of a request that waits for nothing.
    """
    if peak_flops <= 0 or hbm_bw <= 0 or tokens < 0:
        raise ValueError("need peak_flops > 0, hbm_bw > 0 and tokens >= 0")
    return max((2.0 * active_params * tokens + attn_flops) / peak_flops, params_bytes / hbm_bw)


def intensity(tokens: int, active_params: float, params_bytes: float, kv_bytes_read: float = 0.0) -> float:
    """FLOPs per HBM byte of one step's weight matmuls (attention FLOPs left out)."""
    return 2.0 * active_params * tokens / (params_bytes + kv_bytes_read)


def max_batch(hbm_bytes: float, utilization: float, params_bytes: float, activation_bytes: float,
              kv_bytes_per_seq: float) -> int:
    """Sequences whose KV fits in what is left of ``utilization * hbm_bytes`` after the weights.

    Mirrors how a serving engine sizes its KV pool: reserve a fraction of HBM, subtract the weights
    and the step's working memory, and give the rest to the cache.
    """
    free = hbm_bytes * utilization - params_bytes - activation_bytes
    return max(0, int(free // kv_bytes_per_seq)) if kv_bytes_per_seq > 0 else 0


def activation_bytes(tokens: int, m: Model, bytes_per_el: int = 2) -> int:
    """A floor on one step's working memory: residual in and out plus the two FFN intermediates.

    The scaling book treats inference activations as small next to weights and KV; this proxy
    makes "small" a number. It leaves out attention scratch and compiler temporaries.
    """
    return tokens * (2 * m.d_model + 2 * m.d_ff) * bytes_per_el


def tp_allreduce_time(batch: int, d_model: int, tp: int, link_bw: float = ICI_LINK_BW,
                      bytes_per_el: int = 2, hop_latency: float = HOP_LATENCY_S) -> float:
    """One all-reduce of the [batch, d_model] activations on a ring of ``tp`` devices with wraparound.

    Chapter 13's model: max(hops * latency, 2 V (n - 1) / (2 n W)) with 2 * ceil((n - 1) / 2) hops.
    """
    if tp <= 1:
        return 0.0
    v = batch * d_model * bytes_per_el
    t_bw = 2 * v * (tp - 1) / (2 * tp * link_bw)
    hops = 2 * math.ceil((tp - 1) / 2)
    return max(hops * hop_latency, t_bw)


def tp_decode_step(m: Model, device: Device, tp: int, batch: int, seq: int,
                   bytes_per_param: float = 2, kv_bytes_per_el: int = 2,
                   link_bw: float = ICI_LINK_BW) -> dict[str, float]:
    """Decode step on ``tp`` devices with Megatron-style tensor parallelism.

    Each device reads 1/tp of the weights and the KV heads it holds; every layer pays two
    all-reduces of the activations (after attention and after the FFN). Seconds.
    """
    w = weight_bytes_per_step(m, bytes_per_param) / tp
    heads = kv_heads_per_device(m.kv_heads, tp)
    kv = model_kv_bytes(dataclasses.replace(m, kv_heads=heads), seq, batch, kv_bytes_per_el)
    p = param_counts(m)["active"] / tp
    t_mem = decode_step_time_general(batch, p, w, kv, device.bf16_flops, device.hbm_bw)
    t_comm = 2 * m.layers * tp_allreduce_time(batch, m.d_model, tp, link_bw)
    return {"weights_per_device": w, "kv_per_device": kv, "t_hbm": t_mem, "t_comm": t_comm,
            "t_step": t_mem + t_comm}


# ----------------------------------------------------------------------------------------------- #
# Worked numbers                                                                                   #
# ----------------------------------------------------------------------------------------------- #

CASE_STUDY_DECODE_MS = 23.58      # Muse Glimmer 30B decoding case study, StaticCache steps 2 to 20
CASE_STUDY_MAX_CACHE = 7 + 20     # prompt length + num_decode_steps (StaticCache max_cache_len = 27)
PREFILL_TPS_CHIP = 25_700         # "Introducing TorchTPU", Case Study 2: ~25.7k TPS, 59% MFU, seq 5,120
PREFILL_MFU_PCT = 59


def scaling_book_llama13b_table() -> list[tuple[int, float, float]]:
    """(batch, step ms, tokens/s) for LLaMA 2-13B on 8 TPU v5e, as the scaling book's Part 7 computes it.

    The book adds 26 GB of bf16 weights to 6.7 GB of KV per 8,192-token sequence and divides by
    8 x 8.2e11 B/s; it does not apply the FLOPs term.
    """
    rows = []
    for b in (1, 8, 16, 32, 64, 240):
        t = decode_step_time(26e9, b * 6.7e9, 8 * 0.82e12)
        rows.append((b, t * 1e3, b / t))
    return rows


def checks() -> list[tuple[bool, str]]:
    out = []
    pc = param_counts(MUSE_GLIMMER_30B)
    out.append((pc["total"] == 27_854_780_928, f"Muse Glimmer 30B parameters {pc['total']:,} (chapter 16)"))
    out.append((pc["active"] == 26_509_949_440, f"active (no embedding table) {pc['active']:,}"))
    out.append((param_counts(LLAMA2_13B)["total"] == 13_015_864_320, "LLaMA 2-13B 13.0B parameters"))
    l13 = model_kv_bytes(LLAMA2_13B, 8192)
    out.append((l13 == 6_710_886_400, f"LLaMA 2-13B KV for 8,192 tokens {l13:,} bytes (book: 6.7 GB)"))
    want = {1: 4.98, 8: 12.13, 16: 20.30, 32: 36.65, 64: 69.33, 240: 249.09}
    for b, ms, _ in scaling_book_llama13b_table():
        out.append((abs(ms - want[b]) < 0.01, f"scaling book table, batch {b}: {ms:.2f} ms (book {want[b]})"))
    mg_tok = kv_bytes_per_token(52, 2, 128)
    out.append((mg_tok == 53_248, f"Muse Glimmer KV per token, all 52 layers: {mg_tok:,} bytes"))
    t = decode_step_time(weight_bytes_per_step(MUSE_GLIMMER_30B),
                         model_kv_bytes(MUSE_GLIMMER_30B, CASE_STUDY_MAX_CACHE, cap_window=False),
                         DEVICES["v7x"].hbm_bw)
    out.append((t < CASE_STUDY_DECODE_MS / 1e3, f"decode floor {t * 1e3:.2f} ms < measured {CASE_STUDY_DECODE_MS} ms"))
    mfu = PREFILL_TPS_CHIP * 2 * pc["active"] / (2 * DEVICES["v7x"].bf16_flops)
    out.append((abs(mfu * 100 - PREFILL_MFU_PCT) < 0.5, f"prefill 25.7k TPS per chip is {mfu:.1%} MFU (post: 59%)"))
    return out


def _ms(t: float) -> str:
    return f"{t * 1e3:,.2f} ms"


def worksheet() -> None:
    v7 = DEVICES["v7x"]
    m = MUSE_GLIMMER_30B
    pc = param_counts(m)
    wb = weight_bytes_per_step(m)
    print(f"{m.name}: {pc['total']:,} parameters, {pc['active']:,} read per step "
          f"({wb / 1e9:.2f} GB in bf16)")
    print(f"  KV per token: {kv_bytes_per_token(m.layers, m.kv_heads, m.head_dim):,} bytes if every layer "
          f"keeps every position; {kv_bytes_per_token(m.global_layers, m.kv_heads, m.head_dim):,} per token "
          f"in the {m.global_layers} global layers once past the {m.window}-token window")
    for s in (4096, 32768, 131072):
        print(f"  KV for one {s:,}-token sequence: {model_kv_bytes(m, s) / 1e6:,.1f} MB "
              f"(windowed) vs {model_kv_bytes(m, s, cap_window=False) / 1e6:,.1f} MB (uncapped)")
    l = LLAMA2_13B
    print(f"{l.name} (MHA, 40 KV heads): {kv_bytes_per_token(l.layers, l.kv_heads, l.head_dim):,} bytes "
          f"per token; 8,192 tokens = {model_kv_bytes(l, 8192) / 1e9:.2f} GB")

    print(f"\nOne {v7.name}: {v7.bf16_flops / 1e12:,.1f} TFLOP/s bf16, {v7.hbm_bw / 1e9:,.0f} GB/s, "
          f"ridge {ridge(v7):.0f} FLOP/B")
    tp = prefill_time(4096, pc["active"], wb, v7.bf16_flops, v7.hbm_bw,
                      model_prefill_attention_flops(m, 4096))
    print(f"  prefill 4,096 tokens: intensity {intensity(4096, pc['active'], wb):,.0f} FLOP/B, "
          f"floor {_ms(tp)} (compute-bound)")
    kv27 = model_kv_bytes(m, CASE_STUDY_MAX_CACHE, cap_window=False)
    td = decode_step_time(wb, kv27, v7.hbm_bw)
    tdp = decode_step_time(wb, kv27, V7X_PRACTICAL_BW)
    print(f"  decode batch 1: intensity {intensity(1, pc['active'], wb):.2f} FLOP/B, floor {_ms(td)} "
          f"at peak bandwidth, {_ms(tdp)} at the practical 3,207 GB/s")
    print(f"  case study measured {CASE_STUDY_DECODE_MS} ms per token: {td * 1e3 / CASE_STUDY_DECODE_MS:.0%} "
          f"of peak HBM bandwidth, {tdp * 1e3 / CASE_STUDY_DECODE_MS:.0%} of practical")
    pre = 2 * v7.bf16_flops / (2 * pc["active"])
    print(f"  prefill ceiling per chip (2N per token at peak): {pre:,.0f} tokens/s; published "
          f"{PREFILL_TPS_CHIP:,} = {PREFILL_TPS_CHIP / pre:.0%} MFU")

    act = activation_bytes(4096, m)
    print(f"\nBatch sweep on one v7x device, 4,096-token context, 92% of HBM reserved:")
    kvs = model_kv_bytes(m, 4096)
    wr = weight_bytes_resident(m)
    mb = max_batch(v7.hbm_bytes, 0.92, wr, act, kvs)
    print(f"  weights {wr / GiB:.2f} GiB resident, activations {act / GiB:.2f} GiB, KV budget "
          f"{(v7.hbm_bytes * 0.92 - wr - act) / GiB:.1f} GiB -> at most {mb} sequences")
    for b in (1, 8, 64, 256, mb):
        t = decode_step_time_general(b, pc["active"], wb, b * kvs, v7.bf16_flops, v7.hbm_bw)
        print(f"  batch {b:4d}: step {_ms(t)}, {b / t:,.0f} tokens/s")

    print("\nTensor parallelism, batch 64, 4,096 tokens, ICI ring with wraparound:")
    for n in (1, 2, 4, 8):
        r = tp_decode_step(m, v7, n, 64, 4096)
        print(f"  TP={n}: weights {r['weights_per_device'] / 1e9:5.2f} GB/device, "
              f"KV {r['kv_per_device'] / 1e9:5.2f} GB/device, HBM {_ms(r['t_hbm'])}, "
              f"all-reduces {_ms(r['t_comm'])}, step {_ms(r['t_step'])}")


def _tpu_measure(layers: int, dim: int, batch: int, steps: int = 20) -> int:
    """Stream ``layers`` bf16 [dim, dim] weights through ``batch`` tokens and time it. Needs TorchTPU."""
    import torch

    device = torch.device("tpu")
    ws = [torch.randn(dim, dim, dtype=torch.bfloat16, device=device) for _ in range(layers)]
    x0 = torch.randn(batch, dim, dtype=torch.bfloat16, device=device)

    def step(x):
        for w in ws:
            x = x @ w
        return x

    for _ in range(3):                        # the first call compiles
        out = step(x0)
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        out = step(x0)
    torch.accelerator.synchronize()
    measured = (time.perf_counter() - t0) / steps
    del out
    wbytes = layers * dim * dim * 2
    # torch.tpu.get_device_properties is experimental in TorchTPU 0.2.0 (chapter 2 uses it too);
    # device names as in DEVICE_NAMES of code/ch02_rooflines/roofline.py.
    name = torch.tpu.get_device_properties(0).name
    key = {"TPU v5e": "v5e", "TPU v6e": "v6e", "TPU v7": "v7x"}.get(name)
    if key is None:
        print(f"no bandwidth figure for {name!r}; add it to DEVICES")
        return 1
    bw = DEVICES[key].hbm_bw
    floor = decode_step_time(wbytes, 0, bw)
    print(f"{layers} x bf16 [{dim}, {dim}] weights ({wbytes / 1e9:.2f} GB), batch {batch}")
    print(f"  floor (bytes / {bw / 1e9:,.0f} GB/s) {_ms(floor)}, measured {_ms(measured)}: "
          f"{floor / measured:.0%} of peak HBM bandwidth")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="worked numbers and checks, no TPU")
    ap.add_argument("--model", choices=sorted(MODELS), help="predict one decode configuration")
    ap.add_argument("--device", choices=sorted(DEVICES), default="v7x")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--context", type=int, default=4096, help="tokens per sequence in the KV cache")
    ap.add_argument("--bytes-per-param", type=float, default=2.0, help="2 for bf16 weights, 1 for fp8")
    ap.add_argument("--kv-bytes", type=int, default=2, help="2 for a bf16 KV cache, 1 for fp8")
    ap.add_argument("--measured-tpot-ms", type=float, help="your measured TPOT to compare")
    ap.add_argument("--tpu", action="store_true", help="time a weight-streaming step on a TPU")
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--dim", type=int, default=8192)
    args = ap.parse_args(argv)

    if args.tpu:
        return _tpu_measure(args.layers, args.dim, args.batch)
    if args.model:
        m, d = MODELS[args.model], DEVICES[args.device]
        pc = param_counts(m)
        wb = weight_bytes_per_step(m, args.bytes_per_param)
        kv = model_kv_bytes(m, args.context, args.batch, args.kv_bytes)
        t = decode_step_time_general(args.batch, pc["active"], wb, kv, d.bf16_flops, d.hbm_bw)
        print(f"{m.name} on one {d.name}: weights {wb / 1e9:.2f} GB, KV {kv / 1e9:.3f} GB, "
              f"predicted step {_ms(t)}, {args.batch / t:,.0f} tokens/s")
        if args.measured_tpot_ms:
            print(f"  measured {args.measured_tpot_ms} ms: the floor is {t * 1e3 / args.measured_tpot_ms:.0%} "
                  f"of it")
        return 0

    worksheet()
    if args.cpu_smoke:
        print()
        failed = 0
        for ok, msg in checks():
            print(("  ok   " if ok else "  FAIL ") + msg)
            failed += not ok
        print("cpu-smoke: OK" if not failed else "cpu-smoke: FAILED")
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

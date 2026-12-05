#!/usr/bin/env python3
"""Back-of-envelope estimates for the Muse Glimmer 30B training case study (book chapter 16).

Every number the chapter derives before looking at a measurement comes from here: parameter
counts, memory per device, FLOPs per step, collective time per step, the expected step time, and
the published figures they are checked against.

Inputs, and where they come from:

* The model shape and the run: ``Config`` in TorchTPU's
  examples/muse_glimmer_30b/pure_pytorch_fsdp_trainloop/model_fsdp.py
  (https://github.com/google-pytorch/torch_tpu/blob/main/examples/muse_glimmer_30b/pure_pytorch_fsdp_trainloop/),
  quoted in "Muse Glimmer 30B: training"
  (https://torchtpu.readthedocs.io/en/0.2.0/case_studies_muse_glimmer_30b_training/): 52 layers, d_model 6,656,
  d_ff 19,968, 32 query heads and 2 KV heads of 128, vocabulary 202,048, sliding window 2,048 with
  every 4th layer full attention (``is_swa = layer_idx % 4 != 3``), 8 sequences of 5,120 tokens per
  rank, chunked loss of 4,096 tokens.
* Which weights are sharded: ``get_non_fsdp_params`` in model_fsdp.py. The eight projections of
  every layer (attention q, k, v, gate, o; FFN up, gate, down) are split over all ranks; the
  embedding, the LM head and the norms are replicated and their gradients all-reduced at the end
  of the step (worker.py).
* Precision: worker.py calls ``torch.set_default_dtype(torch.bfloat16)``, so weights and gradients
  are bf16, and ``torch.optim.AdamW`` allocates its two moments like each parameter (bf16): 8 bytes
  per parameter. The layer norms are created with ``dtype=torch.float32``: 16 bytes.
* World size 8: launcher.py, "4 Ironwood TPUs ... show up in PyTorch as 8 devices".
* Hardware: chapter 1 (96 GiB HBM and 2,307 / 2 TFLOP/s per v7x device; 90 GB/s per ICI link one
  way; the two chiplets of a chip share its external links).
* Collective cost: chapter 13's ring model, ``code/ch13_collectives/cost_model.py``.
* FSDP traffic and memory budgets: chapter 14, ``code/ch14_fsdp/fsdp_memory.py``.

Run ``python estimate.py`` for the full worksheet; ``--cpu-smoke`` adds the consistency checks and
ends with ``cpu-smoke: OK``. Pure arithmetic, no TPU needed.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parent
GiB = 2**30


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fsdp_memory = _load("ch14_fsdp_memory", _CODE / "ch14_fsdp" / "fsdp_memory.py")
cost_model = _load("ch13_cost_model", _CODE / "ch13_collectives" / "cost_model.py")
mfu_mod = _load("ch16_mfu", _HERE / "mfu.py")

PEAK_DEVICE = mfu_mod.PEAK_V7X_DEVICE          # 1,153.5e12 FLOP/s, chapter 1 / ch14
PEAK_CHIP = mfu_mod.PEAK_V7X_CHIP              # 2,307e12 FLOP/s
HBM_DEVICE = fsdp_memory.HBM_PER_DEVICE["v7x"]  # 96 GiB, chapter 1
ICI_LINK = cost_model.ICI_LINK_BW["v7x"]       # 90e9 B/s one way, chapter 1
# Chapter 1 (HBM row): about 7.4 TB/s per v7x chip, so about 3,686 GB/s of theoretical HBM
# bandwidth per chiplet (one PyTorch device).
HBM_BW_DEVICE = 3_686e9


@dataclasses.dataclass(frozen=True)
class Config:
    """model_fsdp.Config plus the launch (worker.py, launcher.py)."""
    vocab_size: int = 202048
    num_layers: int = 52
    dmodel: int = 6656
    dff: int = 19968
    dhead: int = 128
    num_q_heads: int = 32
    num_kv_heads: int = 2
    swa_size: int = 2048
    full_every: int = 4            # layer i is full attention when i % 4 == 3
    batch_size: int = 8            # per rank
    seq_len: int = 5120
    world_size: int = 8            # 4 chips x 2 TensorCores
    loss_chunk: int = 4096         # CHUNKWISE_FUSED_LOSS_CHUNK_SIZE

    @property
    def n_full(self) -> int:
        return sum(1 for i in range(self.num_layers) if i % self.full_every == self.full_every - 1)

    @property
    def n_swa(self) -> int:
        return self.num_layers - self.n_full

    @property
    def tokens_per_rank(self) -> int:
        return self.batch_size * self.seq_len


CONFIG = Config()


def param_counts(c: Config = CONFIG) -> dict[str, int]:
    """Parameter counts by group, as model_fsdp.py builds them."""
    dm, dh = c.dmodel, c.dhead
    q = dm * c.num_q_heads * dh
    k = v = dm * c.num_kv_heads * dh
    attn_gate = dm * c.num_q_heads * dh
    o = c.num_q_heads * dh * dm
    ffn = 3 * dm * c.dff
    layer_proj = q + k + v + attn_gate + o + ffn
    layer_norms = 4 * dm                 # fp32 RMSNorm weights; embed_norm and qk_norm have none
    embed = c.vocab_size * dm
    head = c.vocab_size * dm             # lm_head in the loss module, not tied to the embedding
    final_norm = dm
    fsdp = c.num_layers * layer_proj
    norms = c.num_layers * layer_norms + final_norm
    return {
        "q": q, "k": k, "v": v, "attn_gate": attn_gate, "o": o, "attention": q + k + v + attn_gate + o,
        "ffn": ffn, "layer_proj": layer_proj, "fsdp": fsdp,
        "embed": embed, "head": head, "norms": norms,
        "replicated": embed + head + norms,
        "active": fsdp + head + norms,        # TorchTitan's count: all but the embedding table
        "total": fsdp + embed + head + norms,
    }


# ----------------------------------------------------------------------------------------------- #
# FLOPs                                                                                            #
# ----------------------------------------------------------------------------------------------- #

def attention_flops_per_token(c: Config = CONFIG, seq_len: int | None = None) -> int:
    """TorchTitan's attention term (models/utils.py ``quadratic_attention_flops_per_token``).

    ``6 * n_heads * (d_qk + d_v) * attended`` per layer, ``attended = min(seq, window)`` for the
    sliding-window layers, no causal discount, no recompute (TorchTitan's
    torchtitan/models/muse_glimmer/model.py,
    https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/models/muse_glimmer/model.py).
    """
    s = c.seq_len if seq_len is None else seq_len
    per = 6 * c.num_q_heads * (2 * c.dhead)
    return c.n_full * per * s + c.n_swa * per * min(s, c.swa_size)


def torchtitan_flops_per_token(c: Config = CONFIG, seq_len: int | None = None) -> int:
    """6 x active parameters + attention: the convention TorchTitan logs as TFLOPS and MFU."""
    return 6 * param_counts(c)["active"] + attention_flops_per_token(c, seq_len)


def matmul_flops_per_token_executed(c: Config = CONFIG) -> int:
    """Weight-matmul FLOPs the chip actually runs per token with per-layer checkpointing.

    Each decoder layer's forward runs twice (forward, then again inside backward): 2 + 2 + 4 = 8
    FLOPs per layer parameter. The LM head runs forward and backward once per chunk: 6. Attention's
    quadratic term is left out here; see ``attention_flops_per_token``.
    """
    p = param_counts(c)
    return 8 * p["fsdp"] + 6 * p["head"]


# ----------------------------------------------------------------------------------------------- #
# Memory per device                                                                                #
# ----------------------------------------------------------------------------------------------- #

def memory_per_device(c: Config = CONFIG, bytes_per_param: int = 8,
                      shard_embed_and_head: bool = False) -> dict[str, float]:
    """Bytes on one device, by item. ``bytes_per_param`` covers weight + gradient + AdamW moments.

    8 is what the example's code implies (bf16 everything). 16 is TorchTitan's fp32 weights and
    optimizer state with fp32 gradients (chapter 14's third budget), for the what-if.
    ``shard_embed_and_head=True`` is the other what-if: the embedding and LM head split over the
    ranks like the projections, instead of replicated as in the example.
    """
    p = param_counts(c)
    act = c.tokens_per_rank * c.dmodel * 2                      # one bf16 [B, S, D] tensor
    big = p["embed"] + p["head"]
    div = c.world_size if shard_embed_and_head else 1
    return {
        "sharded_state": fsdp_memory.memory_per_chip(p["fsdp"], c.world_size, bytes_per_param, 0, 0),
        "replicated_state": (big / div + c.dmodel) * bytes_per_param
                            + c.num_layers * 4 * c.dmodel * 16,   # fp32 layer norms: 4+4+8 bytes
        "saved_layer_inputs": c.num_layers * act,               # checkpoint keeps each layer's input
        "gathered_layer": fsdp_memory.allgather_peak_bytes(p["layer_proj"], 2, 1),
        "loss_chunk_logits": c.loss_chunk * c.vocab_size * 2,
        "naive_logits": c.tokens_per_rank * c.vocab_size * 2,     # what chunking avoids
    }


def memory_total(m: dict[str, float]) -> float:
    """Everything except the naive logits, which the chunked loss never allocates."""
    return sum(v for k, v in m.items() if k != "naive_logits")


# ----------------------------------------------------------------------------------------------- #
# Collectives per step                                                                             #
# ----------------------------------------------------------------------------------------------- #

def comm_per_step(c: Config = CONFIG, link_bw: float = ICI_LINK, bidirectional: bool = False
                  ) -> dict[str, float]:
    """Seconds per step for each collective, chapter 13's ring model over ``world_size`` ranks.

    Per layer: all-gather of the 8 projections in forward, again when the checkpointed layer is
    recomputed in backward, and the autograd reduce-scatter of their bf16 gradients. After backward:
    one all-reduce per replicated parameter (embedding, head, norms). ``bidirectional=False``
    (one-way ring) is the default because a 2x2x1 host has no wraparound links (chapter 1); pass
    ``link_bw=ICI_LINK / 2`` to model the two chiplets of a chip sharing its links.
    """
    p = param_counts(c)
    layer_bytes = p["layer_proj"] * 2
    ag = c.num_layers * cost_model.collective_time("all_gather", layer_bytes, c.world_size, link_bw,
                                                   bidirectional=bidirectional)
    rs = c.num_layers * cost_model.collective_time("reduce_scatter", layer_bytes, c.world_size, link_bw,
                                                   bidirectional=bidirectional)
    rep_bytes = (p["embed"] + p["head"] + c.dmodel) * 2 + c.num_layers * 4 * c.dmodel * 4
    ar = cost_model.collective_time("all_reduce", rep_bytes, c.world_size, link_bw,
                                    bidirectional=bidirectional)
    return {"all_gather_fwd": ag, "all_gather_remat": ag, "reduce_scatter": rs,
            "all_reduce_replicated": ar, "total": 2 * ag + rs + ar}


def fsdp_bytes_sent_per_step(c: Config = CONFIG) -> float:
    """Bytes one rank sends for the sharded weights: chapter 14's ``fsdp_comm_bytes_per_step``."""
    return fsdp_memory.fsdp_comm_bytes_per_step(param_counts(c)["fsdp"], c.world_size, 2, 2, 1)


# ----------------------------------------------------------------------------------------------- #
# Step time                                                                                        #
# ----------------------------------------------------------------------------------------------- #

def step_estimate(c: Config = CONFIG) -> dict[str, float]:
    """Seconds per step per device, from the roofline side and the collective side."""
    t = c.tokens_per_rank
    p = param_counts(c)
    model = 6 * p["active"] * t / PEAK_DEVICE
    executed = matmul_flops_per_token_executed(c) * t / PEAK_DEVICE
    attn = attention_flops_per_token(c) * 4 / 3 * t / PEAK_DEVICE   # forward runs twice: 4 of 3 parts
    # AdamW reads weight, gradient and two moments and writes weight and moments: 7 bf16 values
    # per local parameter, all HBM-bound.
    local = p["fsdp"] / c.world_size + p["replicated"]
    adamw = 7 * 2 * local / HBM_BW_DEVICE
    return {"model_flops_at_peak": model, "executed_matmuls_at_peak": executed,
            "attention_at_peak": attn, "adamw_hbm": adamw,
            "comm_one_way": comm_per_step(c)["total"],
            "comm_one_way_shared_links": comm_per_step(c, ICI_LINK / 2)["total"],
            "lower_bound": max(executed + attn + adamw, comm_per_step(c)["total"])}


def measured_step_s(tps_per_rank: float, c: Config = CONFIG) -> float:
    """Step time implied by a per-rank throughput: tokens per rank per step / tokens per second."""
    return c.tokens_per_rank / tps_per_rank


# ----------------------------------------------------------------------------------------------- #
# Published figures                                                                                #
# ----------------------------------------------------------------------------------------------- #

# "Introducing TorchTPU" (https://pytorch.org/blog/introducing-torchtpu/), "Case Study 2: Out of box
# performance". Throughput per v7x chip,
# quoted to 0.1k; MFU to whole percent. The post does not state its FLOP convention; 6N with the
# active parameter count reproduces every row (2N for prefill).
PUBLISHED_6N = [
    {"label": "Prefill, 1 chip, seq 5,120: ~25.7k TPS", "phase": "prefill",
     "seq": 5120, "tps_chip": 25_700, "tps_step": 100, "mfu_pct": 59},
    {"label": "Prefill, 1 chip, seq 10,240: ~22.4k TPS", "phase": "prefill",
     "seq": 10240, "tps_chip": 22_400, "tps_step": 100, "mfu_pct": 51},
    {"label": "Training, this example, seq 5,120: ~5.6k TPS/chip", "phase": "train",
     "seq": 5120, "tps_chip": 5_600, "tps_step": 100, "mfu_pct": 38},
    {"label": "Training, this example, seq 10,240: ~4.6k TPS/chip", "phase": "train",
     "seq": 10240, "tps_chip": 4_600, "tps_step": 100, "mfu_pct": 32},
    {"label": "Training, TorchTitan port, seq 5,120: ~5.3k TPS/chip", "phase": "train",
     "seq": 5120, "tps_chip": 5_300, "tps_step": 100, "mfu_pct": 36},
    {"label": "Training, TorchTitan port, seq 10,240: ~4.2k TPS/chip", "phase": "train",
     "seq": 10240, "tps_chip": 4_200, "tps_step": 100, "mfu_pct": 29},
]

# TorchTitan's TPU recipe, seq 16,384, one sequence per device, Graph Trainer + SimpleFSDP + Splash.
# Chip counts 8 to 128: the per-chip scaling table of "Integrating TorchTPU into TorchTitan and
# Optimizing Models for TPU" (TPS/chip, MFU to 0.01%),
# https://developers.googleblog.com/integrating-torchtpu-into-torchtitan-and-optimizing-models-for-tpu/
# The last row: the Muse Glimmer 30B tpu7x-4x4x4 recipe README, per *device*: ~3,245 TPS,
# ~562.8 TFLOPS, ~48.8% MFU, ~5.05 s per step,
# https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/recipes/ironwood/muse-glimmer-30b/tpu7x-4x4x4/README.md
PUBLISHED_TT = [
    {"chips": 8, "tps_chip": 6_096, "mfu_pct": 45.84},
    {"chips": 16, "tps_chip": 6_064, "mfu_pct": 45.60},
    {"chips": 32, "tps_chip": 5_860, "mfu_pct": 44.06},
    {"chips": 64, "tps_chip": 5_848, "mfu_pct": 43.98},
    {"chips": 128, "tps_chip": 5_768, "mfu_pct": 43.36},
]
RECIPE_README = {"chips": 64, "seq": 16384, "tps_device": 3_245, "tflops_device": 562.8,
                 "mfu_pct": 48.8, "step_s": 5.05}
RECIPE_SEQ = 16384

# The case study text ("Muse Glimmer 30B: training"): 2,400 to 2,800 TPS per rank,
# 19k to 22k in total; the example README's log: Run 1 to 4 at 17.04 to 17.20 s, 2,381 to 2,404 TPS.
CASE_STUDY_TPS_PER_RANK = (2_400, 2_800)
README_LOG_STEP_S = (17.040, 17.202, 17.101, 17.073)

# Llama 3 405B (TorchTitan's torchtitan/models/llama3/__init__.py ``_405b``: dim 16,384, 126 layers, 128 heads,
# 8 KV heads, FFN compute_ffn_hidden_dim(16384, 4096, 1.2) = 53,248, vocab 128,256) at 8,192 tokens,
# 500 tokens/s/chip on 1,024 v7x chips ("Introducing TorchTPU": "50+% MFU"; "Integrating TorchTPU
# into TorchTitan and Optimizing Models for TPU": "about 57% MFU from 128 to 1,024 chips").
LLAMA3_405B = dict(dim=16384, n_layers=126, n_heads=128, n_kv_heads=8, head_dim=128, ffn_dim=53248,
                   vocab=128256)


def llama3_405b_mfu(tps_chip: float = 500, seq_len: int = 8192) -> tuple[float, float]:
    """(6N MFU, TorchTitan MFU) for Llama 3 405B at ``tps_chip`` tokens per second per chip."""
    active = fsdp_memory.dense_decoder_active_params(**LLAMA3_405B)
    tt = fsdp_memory.dense_decoder_flops_per_token(**LLAMA3_405B, seq_len=seq_len)
    return mfu_mod.mfu(tps_chip, active, PEAK_CHIP), fsdp_memory.mfu(tps_chip, tt, PEAK_CHIP)


# ----------------------------------------------------------------------------------------------- #
# Worksheet                                                                                        #
# ----------------------------------------------------------------------------------------------- #

def worksheet(c: Config = CONFIG) -> list[str]:
    p = param_counts(c)
    out = []
    w = out.append
    w("== 1. Parameters (model_fsdp.py shapes)")
    w(f"   per layer: attention {p['attention']:,} (q {p['q']:,}, k {p['k']:,}, v {p['v']:,}, "
      f"gate {p['attn_gate']:,}, o {p['o']:,}) + FFN {p['ffn']:,} = {p['layer_proj']:,}")
    w(f"   {c.num_layers} layers, FSDP-sharded: {p['fsdp']:,}")
    w(f"   embedding {p['embed']:,} + LM head {p['head']:,} + norms {p['norms']:,}: replicated")
    w(f"   total {p['total']:,} ({p['total'] / 1e9:.2f}B); active (no embedding) {p['active']:,}")
    w(f"   bf16 weights: {p['total'] * 2 / GiB:.1f} GiB (case study: 'about 60 GiB')")

    w("== 2. Memory per device (8 B/param: bf16 weight, grad, AdamW m and v; world 8)")
    m = memory_per_device(c)
    for k, v in m.items():
        w(f"   {k:20s} {v / GiB:6.2f} GiB")
    w(f"   total (chunked loss)  {memory_total(m) / GiB:6.2f} GiB of {HBM_DEVICE / GiB:.0f} GiB")
    m16 = memory_per_device(c, 16)
    w(f"   what-if 16 B/param:   {memory_total(m16) / GiB:6.2f} GiB "
      f"(replicated state alone {m16['replicated_state'] / GiB:.1f} GiB)")
    m16s = memory_per_device(c, 16, shard_embed_and_head=True)
    w(f"   ... and embedding + head sharded: {memory_total(m16s) / GiB:6.2f} GiB")

    w(f"== 3. FLOPs per step per device ({c.tokens_per_rank:,} tokens)")
    w(f"   model, 6N:              {6 * p['active'] * c.tokens_per_rank:.4e}")
    w(f"   TorchTitan, 6N + attn:  {torchtitan_flops_per_token(c) * c.tokens_per_rank:.4e} "
      f"({torchtitan_flops_per_token(c) / 1e9:.2f} GFLOP/token)")
    w(f"   executed matmuls (remat): {matmul_flops_per_token_executed(c) * c.tokens_per_rank:.4e} "
      f"({matmul_flops_per_token_executed(c) / (6 * p['active']):.3f} x 6N)")

    w("== 4. Collectives per step per device (chapter 13 ring, 8 ranks)")
    w(f"   bytes sent for sharded weights: {fsdp_bytes_sent_per_step(c) / 1e9:.1f} GB")
    for label, cm in (("one-way, 90 GB/s", comm_per_step(c)),
                      ("one-way, links shared, 45 GB/s", comm_per_step(c, ICI_LINK / 2)),
                      ("bidirectional, 90 GB/s", comm_per_step(c, bidirectional=True))):
        w(f"   {label:32s} " + ", ".join(f"{k} {v:.3f} s" for k, v in cm.items()))

    w("== 5. Step time per device")
    s = step_estimate(c)
    for k, v in s.items():
        w(f"   {k:28s} {v:7.3f} s")
    for tps in CASE_STUDY_TPS_PER_RANK:
        w(f"   measured at {tps:,} TPS/rank: {measured_step_s(tps, c):.2f} s  "
          f"(MFU {mfu_mod.mfu(tps, p['active'], PEAK_DEVICE) * 100:.1f}%, executed matmuls "
          f"{matmul_flops_per_token_executed(c) * tps / PEAK_DEVICE * 100:.1f}% of peak)")
    w(f"   README log: {min(README_LOG_STEP_S):.2f} to {max(README_LOG_STEP_S):.2f} s")

    w("== 6. Published MFU on one convention")
    for row in PUBLISHED_6N:
        k = 2 if row["phase"] == "prefill" else 6
        sixn = row["tps_chip"] * k * p["active"] / PEAK_CHIP * 100
        tt = (row["tps_chip"] * torchtitan_flops_per_token(c, row["seq"]) / PEAK_CHIP * 100
              if row["phase"] == "train" else float("nan"))
        w(f"   {row['label']:56s} pub {row['mfu_pct']:>5}%  6N {sixn:5.2f}%  TorchTitan {tt:5.2f}%")
    f16 = torchtitan_flops_per_token(c, RECIPE_SEQ)
    for row in PUBLISHED_TT:
        tt = row["tps_chip"] * f16 / PEAK_CHIP * 100
        sixn = row["tps_chip"] * 6 * p["active"] / PEAK_CHIP * 100
        w(f"   TorchTitan recipe, {row['chips']:>3} chips, {row['tps_chip']:,} TPS/chip"
          f"{'':18s} pub {row['mfu_pct']:>5}%  6N {sixn:5.2f}%  TorchTitan {tt:5.2f}%")
    r = RECIPE_README
    w(f"   recipe README per device: {r['tps_device']:,} TPS x {f16 / 1e9:.2f} GFLOP = "
      f"{r['tps_device'] * f16 / 1e12:.1f} TFLOPS (pub {r['tflops_device']}), MFU "
      f"{r['tps_device'] * f16 / PEAK_DEVICE * 100:.2f}% (pub {r['mfu_pct']}%), step "
      f"{r['seq'] / r['tps_device']:.2f} s (pub {r['step_s']})")
    a, b = llama3_405b_mfu()
    w(f"   Llama 3 405B, 500 TPS/chip, seq 8,192: 6N {a * 100:.1f}% ('50+%'), "
      f"TorchTitan {b * 100:.1f}% ('about 57%')")
    return out


def checks(c: Config = CONFIG) -> list[tuple[bool, str]]:
    p = param_counts(c)
    res = []
    res.append((c.n_full == 13 and c.n_swa == 39, "13 full-attention and 39 sliding-window layers"))
    logits = memory_per_device(c)["naive_logits"] / GiB
    res.append((15 < logits < 17, f"naive logits {logits:.1f} GiB ('about 16 GiB')"))
    res.append((p["total"] * 2 / GiB < 96, "bf16 weights fit one 96 GiB device"))
    res.append((memory_total(memory_per_device(c)) < HBM_DEVICE, "8 B/param plan fits 96 GiB"))
    res.append((memory_total(memory_per_device(c, 16)) > HBM_DEVICE,
                "16 B/param with a replicated embedding and head does not"))
    res.append((memory_total(memory_per_device(c, 16, shard_embed_and_head=True)) < HBM_DEVICE,
                "16 B/param fits again once the embedding and head are sharded"))
    s = step_estimate(c)
    res.append((s["comm_one_way_shared_links"] < s["executed_matmuls_at_peak"],
                "collectives fit behind the matmuls even with shared links"))
    lo, hi = (measured_step_s(t, c) for t in reversed(CASE_STUDY_TPS_PER_RANK))
    res.append((all(lo * 0.99 < x < hi * 1.01 for x in README_LOG_STEP_S),
                "README log step times inside the case study's range"))
    for row in PUBLISHED_6N:
        k = 2 if row["phase"] == "prefill" else 6
        iv = mfu_mod.mfu_interval(row["tps_chip"], row["tps_step"], p["active"], PEAK_CHIP, k)
        res.append((mfu_mod.consistent(row["mfu_pct"], 1.0, iv), f"6N reproduces: {row['label']}"))
    f16 = torchtitan_flops_per_token(c, RECIPE_SEQ)
    for row in PUBLISHED_TT:
        got = row["tps_chip"] * f16 / PEAK_CHIP * 100
        res.append((abs(got - row["mfu_pct"]) <= 0.02, f"TorchTitan convention reproduces "
                    f"{row['chips']} chips: {got:.2f}% vs {row['mfu_pct']}%"))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="also run the consistency checks")
    args = ap.parse_args(argv)
    print("\n".join(worksheet()))
    if not args.cpu_smoke:
        return 0
    print("== checks")
    bad = 0
    for ok, what in checks():
        bad += not ok
        print(f"   {'ok' if ok else 'FAIL'}: {what}")
    print("cpu-smoke: OK" if not bad else "cpu-smoke: FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

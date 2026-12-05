#!/usr/bin/env python3
"""Estimates and published ratios for the Muse Glimmer 30B inference case study (book chapter 22).

The chapter analyzes the case study the way chapter 16 analyzed the training run: estimate first,
then read the measurements, then compare. This module holds both halves:

* Estimates from the model's shape and one v7x device, built on chapter 17's helpers
  (``code/ch17_inference_math/kv_cache.py``): resident weight bytes, state-dict tensor count, KV
  cache bytes for the case study's two caches, the decode floor (TPOT) and the prefill floor (TTFT)
  of its 7-token prompt, and the same floors on both devices of a chip with TP=2.
* The case study's own published numbers, transcribed from its benchmark table, and the ratios the
  chapter derives from them. ``checks()`` reproduces every rounded figure the case study states
  (23.58 ms, 24.17 ms, ~21.0 s, ~19.8 s, ~22.0 s, ~4.9 s, ~23.6 ms, ~24.2 ms, ~55.7 GB, ~9.3 GB,
  627 tensors, ~2.7 GB) within the source's own rounding.

Inputs, and where they come from:

* "Muse Glimmer 30B: autoregressive decoding"
  (https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_muse_glimmer_30b_inference.md;
  the 0.2.0 documentation at
  https://torchtpu.readthedocs.io/en/0.2.0/case_studies_muse_glimmer_30b_inference/ has the same
  numbers):
  ``Config`` (52 layers, d_model 6,656, d_ff 19,968, 32 query and 2 KV heads of 128, vocabulary
  202,048, window 2,048, 20 decode steps), the four RMSNorms per block created in fp32, the
  embedding norm and QK norm without weights, the untied LM head, ``StaticCache`` with
  ``max_cache_len = prefill_seq_len + num_decode_steps`` and ``prefill_seq_len = inputs.shape[1]``,
  the prompt length "seq_len = 7 tokens for this prompt and tokenizer", "~55.7 GB" (52 layers) and
  "~9.3 GB" (4 layers) of weights, "627 tensors", "~2.7 GB for embed_tokens and lm_head", load
  times "between ~100 s and ~420 s", and section 7's benchmark table on "a single TPU v7x chip".
* Device figures: chapter 17 (``DEVICES["v7x"]``: 2,307 / 2 TFLOP/s bf16 and 7,380 / 2 GB/s per
  device; 3,207 GB/s practical), which takes them from chapters 1 and 2.

Usage:
  python code/ch22_case_study/analysis.py             prints the worksheet
  python code/ch22_case_study/analysis.py --cpu-smoke adds the checks; ends ``cpu-smoke: OK``
  python code/ch22_case_study/analysis.py --log run.txt
      after running the case study notebook on a TPU, parses its printed timings (the lines
      "Prefill done in ... ms" and "Decode Step k/N: ... ms") and computes the same ratios for
      your run, next to the published ones
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


kc = _load("ch17_kv_cache_for_ch22", ROOT / "code" / "ch17_inference_math" / "kv_cache.py")

MODEL = kc.MUSE_GLIMMER_30B
V7X = kc.DEVICES["v7x"]                      # one v7x device: 1,153.5 TFLOP/s, 3,690 GB/s, 96 GiB

# ----------------------------------------------------------------------------------------------- #
# Published numbers (case_studies_muse_glimmer_30b_inference.md, section 7 unless stated)         #
# ----------------------------------------------------------------------------------------------- #

PROMPT_TOKENS = 7                 # "seq_len = 7 tokens for this prompt and tokenizer"
DECODE_STEPS = 20                 # Config.num_decode_steps; "num_decode_steps=20"
STATIC_PREFILL_MS = 21024.81      # StaticCache (dynamic=False), "Prefill time (ms)"
DYNAMIC_PREFILL_MS = 18256.18     # DynamicCache (dynamic=None), "Prefill time (ms)"
# "Decode Step 1 (ms)" to "Decode Step 20 (ms)", in order.
STATIC_DECODE_MS = (19756.86, 24.66, 24.29, 23.69, 23.59, 23.58, 23.56, 23.43, 23.38, 23.42,
                    23.48, 23.52, 23.53, 23.41, 23.43, 23.42, 23.42, 23.42, 23.34, 23.41)
DYNAMIC_DECODE_MS = (19969.41, 21985.62, 4908.23, 25.57, 24.83, 24.15, 24.10, 23.97, 24.04, 24.03,
                     24.06, 24.07, 24.04, 24.05, 24.00, 24.01, 23.95, 23.96, 23.99, 24.05)
STATIC_AVG_MS = 23.58             # "Avg decode time / token (no warmup)", steps 2 to 20
DYNAMIC_AVG_MS = 24.17            # same row, steps 4 to 20
STATIC_STEADY_FIRST = 2           # "(steps 2–20)"
DYNAMIC_STEADY_FIRST = 4          # "(steps 4–20)"
# Rounded figures in the prose under the table: (value the prose quotes, unit, what it rounds).
PROSE_ROUNDED = {
    "static prefill ~21.0 s": (21.0, "s", STATIC_PREFILL_MS / 1e3),
    "static step 1 ~19.8 s": (19.8, "s", STATIC_DECODE_MS[0] / 1e3),
    "static steady ~23.6 ms": (23.6, "ms", STATIC_AVG_MS),
    "dynamic step 2 ~22.0 s": (22.0, "s", DYNAMIC_DECODE_MS[1] / 1e3),
    "dynamic step 3 ~4.9 s": (4.9, "s", DYNAMIC_DECODE_MS[2] / 1e3),
    "dynamic steady ~24.2 ms": (24.2, "ms", DYNAMIC_AVG_MS),
}
WEIGHTS_GB_52 = 55.7              # "~55.7 GB of weights in TPU HBM" (full model)
WEIGHTS_GB_4 = 9.3                # "~9.3 GB of weights" (first 4 layers)
STATE_DICT_TENSORS = 627          # "Loading the 52-layer checkpoint (627 tensors)"
EMBED_HEAD_GB = 2.7               # "~2.7 GB for embed_tokens and lm_head" (each)
LOAD_S = (100.0, 420.0)           # "took between ~100 s and ~420 s in our runs"


# ----------------------------------------------------------------------------------------------- #
# Estimates from the model's shape                                                                 #
# ----------------------------------------------------------------------------------------------- #

def state_dict_tensors(layers: int = MODEL.layers) -> int:
    """Tensors in ``MuseGlimmer30B.state_dict()``.

    Per block: q, k, v, gate and o projections, FFN up, gate and down, and four RMSNorm weights (12).
    Plus ``embed_tokens``, the final ``norm`` and ``lm_head``. ``embed_norm`` and ``qk_norm`` are
    built with ``elementwise_affine=False`` and the RoPE tables are non-persistent buffers, so none
    of them is in the state dict.
    """
    return 12 * layers + 3


def resident_weight_bytes(layers: int = MODEL.layers) -> int:
    """HBM bytes of the weights: bf16 everywhere except the four per-block norms, built in fp32."""
    d = MODEL.d_model
    m = dataclasses.replace(MODEL, layers=layers)
    pc = kc.param_counts(m)
    block_norms = layers * 4 * d                   # fp32, 4 bytes each
    return (pc["total"] - block_norms) * 2 + block_norms * 4


def static_cache_positions(prompt: int = PROMPT_TOKENS, steps: int = DECODE_STEPS) -> int:
    """``max_cache_len`` of the case study's StaticCache: ``prefill_seq_len + num_decode_steps``."""
    return prompt + steps


def static_cache_bytes(prompt: int = PROMPT_TOKENS, steps: int = DECODE_STEPS) -> int:
    """Bytes the StaticCache allocates, and reads in every attention step (it masks, not slices).

    Every layer keeps every position (the case study does not cap its window layers), bf16.
    """
    return kc.model_kv_bytes(MODEL, static_cache_positions(prompt, steps), cap_window=False)


def dynamic_cache_bytes(step: int, prompt: int = PROMPT_TOKENS) -> int:
    """Bytes the DynamicCache holds after decode step ``step`` (prompt + step positions, unpadded).

    Under bounded dynamism the executable runs on buffers padded to the bucket's upper bound
    (https://github.com/google-pytorch/torch_tpu/blob/main/docs/dynamic_shapes.md), so this is the logical size, not the HBM footprint.
    """
    return kc.model_kv_bytes(MODEL, prompt + step, cap_window=False)


def weight_bytes_read() -> float:
    """Bytes of weights one forward step reads: everything but the embedding table (chapter 17)."""
    return kc.weight_bytes_per_step(MODEL)


def decode_floor_s(hbm_bw: float = V7X.hbm_bw, kv: float | None = None) -> float:
    """TPOT floor at batch 1: (weights read + KV read) / bandwidth, chapter 17's decode_step_time."""
    kv = static_cache_bytes() if kv is None else kv
    return kc.decode_step_time(weight_bytes_read(), kv, hbm_bw)


def prefill_floor_s(tokens: int = PROMPT_TOKENS) -> float:
    """TTFT floor of the case study's prompt on one device, chapter 17's prefill_time.

    At 7 tokens the step's intensity is about 7 FLOPs per byte, far below the ridge of 313, so the
    floor is the weight read, the same as a decode step.
    """
    pc = kc.param_counts(MODEL)
    return kc.prefill_time(tokens, pc["active"], weight_bytes_read(), V7X.bf16_flops, V7X.hbm_bw,
                           kc.model_prefill_attention_flops(MODEL, tokens))


def tp2_decode_floor_s(batch: int = 1) -> dict[str, float]:
    """The decode floor on both devices of one chip with TP=2, from chapter 17's tp_decode_step.

    Its all-reduces use the ICI ring model (90 GB/s per link, 1 us per hop); the two devices of a
    v7x chip are joined by the faster die-to-die link, so this is pessimistic.
    """
    return kc.tp_decode_step(MODEL, V7X, 2, batch, static_cache_positions())


def estimates() -> dict[str, float]:
    e = {
        "weights_resident_bytes": resident_weight_bytes(),
        "weights_resident_bytes_4_layers": resident_weight_bytes(4),
        "embed_bytes": MODEL.vocab * MODEL.d_model * 2,
        "weights_read_bytes": weight_bytes_read(),
        "kv_bytes_per_token": kc.kv_bytes_per_token(MODEL.layers, MODEL.kv_heads, MODEL.head_dim),
        "static_cache_positions": static_cache_positions(),
        "static_cache_bytes": static_cache_bytes(),
        "dynamic_cache_bytes_step20": dynamic_cache_bytes(DECODE_STEPS),
        "decode_floor_s": decode_floor_s(),
        "decode_floor_practical_s": decode_floor_s(kc.V7X_PRACTICAL_BW),
        "decode_floor_chip_s": decode_floor_s(2 * V7X.hbm_bw),
        "prefill_floor_s": prefill_floor_s(),
        "prefill_intensity": kc.intensity(PROMPT_TOKENS, kc.param_counts(MODEL)["active"],
                                          weight_bytes_read()),
    }
    tp2 = tp2_decode_floor_s()
    e["tp2_hbm_s"], e["tp2_comm_s"], e["tp2_step_s"] = tp2["t_hbm"], tp2["t_comm"], tp2["t_step"]
    return e


# ----------------------------------------------------------------------------------------------- #
# Ratios from the case study's own numbers                                                         #
# ----------------------------------------------------------------------------------------------- #

def steady_mean(decode_ms, first: int, last: int | None = None) -> float:
    """Mean of decode steps ``first`` to ``last`` (1-based, inclusive), as the source averages."""
    last = len(decode_ms) if last is None else last
    window = decode_ms[first - 1:last]
    return sum(window) / len(window)


def warmup_steps(prefill_ms: float, decode_ms) -> int:
    """Calls (prefill counted as call 0) that compiled: slower than 10 times the median step.

    Returns the number of compiling calls including the prefill. For the published table this is
    2 for StaticCache (prefill, step 1) and 4 for DynamicCache (prefill, steps 1 to 3).
    """
    med = statistics.median(decode_ms)
    return sum(1 for t in (prefill_ms, *decode_ms) if t > 10 * med)


def steady_first_step(decode_ms) -> int:
    """First decode step after the last compiling one (1-based): where the source starts its mean."""
    med = statistics.median(decode_ms)
    slow = [i + 1 for i, t in enumerate(decode_ms) if t > 10 * med]
    return (max(slow) + 1) if slow else 1


def ratios(static_prefill=STATIC_PREFILL_MS, static_decode=STATIC_DECODE_MS,
           dynamic_prefill=DYNAMIC_PREFILL_MS, dynamic_decode=DYNAMIC_DECODE_MS) -> dict[str, float]:
    """Every ratio the chapter derives from the benchmark table. Times in ms unless named _s."""
    e = estimates()
    s_first, d_first = steady_first_step(static_decode), steady_first_step(dynamic_decode)
    s_avg, d_avg = steady_mean(static_decode, s_first), steady_mean(dynamic_decode, d_first)
    s_same = steady_mean(static_decode, d_first)            # static over the dynamic run's window
    s_warm = static_prefill + sum(static_decode[:s_first - 1])
    d_warm = dynamic_prefill + sum(dynamic_decode[:d_first - 1])
    return {
        "static_first": s_first, "dynamic_first": d_first,
        "static_avg": s_avg, "dynamic_avg": d_avg,
        "static_median": statistics.median(static_decode[s_first - 1:]),
        "dynamic_median": statistics.median(dynamic_decode[d_first - 1:]),
        "static_avg_same_window": s_same,
        "dynamic_over_static": d_avg / s_avg,
        "dynamic_over_static_same_window": d_avg / s_same,
        "static_spread": max(static_decode[s_first - 1:]) - min(static_decode[s_first - 1:]),
        "static_compiles": warmup_steps(static_prefill, static_decode),
        "dynamic_compiles": warmup_steps(dynamic_prefill, dynamic_decode),
        "static_warmup_ms": s_warm, "dynamic_warmup_ms": d_warm,
        "extra_warmup_ms": d_warm - s_warm,
        "static_warmup_tokens": s_warm / s_avg, "dynamic_warmup_tokens": d_warm / d_avg,
        "static_total_ms": static_prefill + sum(static_decode),
        "dynamic_total_ms": dynamic_prefill + sum(dynamic_decode),
        "step1_over_steady": static_decode[0] / s_avg,
        "prefill_over_floor": static_prefill / (e["prefill_floor_s"] * 1e3),
        "tokens_per_s_static": 1e3 / s_avg, "tokens_per_s_dynamic": 1e3 / d_avg,
        "floor_over_static": e["decode_floor_s"] * 1e3 / s_avg,
        "floor_over_dynamic": e["decode_floor_s"] * 1e3 / d_avg,
        "practical_floor_over_static": e["decode_floor_practical_s"] * 1e3 / s_avg,
        "chip_floor_over_static": e["decode_floor_chip_s"] * 1e3 / s_avg,
        "measured_over_floor": s_avg / (e["decode_floor_s"] * 1e3),
        "gap_ms": s_avg - e["decode_floor_s"] * 1e3,
        "effective_bw": e["weights_read_bytes"] / (s_avg / 1e3),
        "load_gb_per_s_fast": WEIGHTS_GB_52 / LOAD_S[0],
        "load_gb_per_s_slow": WEIGHTS_GB_52 / LOAD_S[1],
        "load_tokens_fast": LOAD_S[0] * 1e3 / s_avg, "load_tokens_slow": LOAD_S[1] * 1e3 / s_avg,
    }


def rounds_to(value: float, quoted: float, decimals: int) -> bool:
    """True when ``value`` rounded to ``decimals`` places is ``quoted`` (the source's rounding)."""
    return math.isclose(round(value, decimals), quoted, abs_tol=10 ** -(decimals + 3))


def checks() -> list[tuple[bool, str]]:
    e, r = estimates(), ratios()
    out = []
    out.append((len(STATIC_DECODE_MS) == len(DYNAMIC_DECODE_MS) == DECODE_STEPS,
                f"{DECODE_STEPS} decode steps transcribed for each cache"))
    out.append((rounds_to(r["static_avg"], STATIC_AVG_MS, 2),
                f"StaticCache mean of steps {r['static_first']} to 20 = {r['static_avg']:.4f} ms "
                f"(table: {STATIC_AVG_MS})"))
    out.append((rounds_to(r["dynamic_avg"], DYNAMIC_AVG_MS, 2),
                f"DynamicCache mean of steps {r['dynamic_first']} to 20 = {r['dynamic_avg']:.4f} ms "
                f"(table: {DYNAMIC_AVG_MS})"))
    out.append(((r["static_first"], r["dynamic_first"]) == (STATIC_STEADY_FIRST, DYNAMIC_STEADY_FIRST),
                f"steady windows found from the data: steps {r['static_first']}+ and "
                f"{r['dynamic_first']}+ (table: 2 to 20 and 4 to 20)"))
    out.append((r["dynamic_compiles"] - r["static_compiles"] == 2,
                f"compiling calls: {r['static_compiles']} static, {r['dynamic_compiles']} dynamic "
                f"(\"two more warmup steps than StaticCache\")"))
    for name, (quoted, unit, value) in PROSE_ROUNDED.items():
        out.append((rounds_to(value, quoted, 1), f"{name}: {value:.3f} {unit}"))
    out.append((rounds_to(e["weights_resident_bytes"] / 1e9, WEIGHTS_GB_52, 1),
                f"52-layer weights {e['weights_resident_bytes'] / 1e9:.2f} GB (~{WEIGHTS_GB_52} GB)"))
    out.append((rounds_to(e["weights_resident_bytes_4_layers"] / 1e9, WEIGHTS_GB_4, 1),
                f"4-layer weights {e['weights_resident_bytes_4_layers'] / 1e9:.2f} GB (~{WEIGHTS_GB_4} GB)"))
    out.append((state_dict_tensors() == STATE_DICT_TENSORS,
                f"state-dict tensors {state_dict_tensors()} ({STATE_DICT_TENSORS})"))
    out.append((rounds_to(e["embed_bytes"] / 1e9, EMBED_HEAD_GB, 1),
                f"embed_tokens and lm_head {e['embed_bytes'] / 1e9:.2f} GB each (~{EMBED_HEAD_GB} GB)"))
    out.append((e["weights_resident_bytes"] < V7X.hbm_bytes,
                "the full model fits in one device's 96 GiB"))
    out.append((e["decode_floor_s"] * 1e3 < r["static_avg"] and e["decode_floor_s"] * 1e3 < r["dynamic_avg"],
                f"decode floor {e['decode_floor_s'] * 1e3:.2f} ms below both measurements"))
    out.append((rounds_to(e["decode_floor_s"] * 1e3, 14.37, 2),
                "decode floor matches chapter 17's 14.37 ms"))
    out.append((math.isclose(e["prefill_floor_s"], weight_bytes_read() / V7X.hbm_bw),
                "a 7-token prefill is bound by the weight read, like a decode step"))
    return out


# ----------------------------------------------------------------------------------------------- #
# Parsing a run of the notebook                                                                    #
# ----------------------------------------------------------------------------------------------- #

_PREFILL = re.compile(r"^(?P<prefix>.*?)Prefill done in (?P<ms>[0-9.]+) ms")
_DECODE = re.compile(r"^(?P<prefix>.*?)Decode Step (?P<k>\d+)/(?P<n>\d+): (?P<ms>[0-9.]+) ms")


def parse_log(text: str) -> dict[str, dict]:
    """Group the notebook's timing lines by their prefix, e.g. ``[StaticCache, dynamic=False] ``.

    The notebook prints ``{prefix}Prefill done in {ms:.2f} ms`` and
    ``{prefix}Decode Step {k}/{n}: {ms:.2f} ms`` (section 4, ``model_generate``).
    """
    runs: dict[str, dict] = {}
    for line in text.splitlines():
        m = _PREFILL.match(line.strip())
        if m:
            runs.setdefault(m["prefix"].strip(), {"prefill": None, "decode": []})["prefill"] = float(m["ms"])
            continue
        m = _DECODE.match(line.strip())
        if m:
            runs.setdefault(m["prefix"].strip(), {"prefill": None, "decode": []})["decode"].append(float(m["ms"]))
    return runs


def summarize_run(prefill_ms: float, decode_ms) -> dict[str, float]:
    first = steady_first_step(decode_ms)
    avg = steady_mean(decode_ms, first)
    return {"compiles": warmup_steps(prefill_ms, decode_ms), "steady_first": first, "steady_avg": avg,
            "floor_over_measured": decode_floor_s() * 1e3 / avg,
            "warmup_ms": prefill_ms + sum(decode_ms[:first - 1])}


# ----------------------------------------------------------------------------------------------- #
# Worksheet                                                                                        #
# ----------------------------------------------------------------------------------------------- #

def worksheet() -> list[str]:
    e, r = estimates(), ratios()
    pc = kc.param_counts(MODEL)
    L = []
    L.append("Estimates (one v7x device, bf16)")
    L.append(f"  parameters {pc['total']:,}; resident weights {e['weights_resident_bytes'] / 1e9:.2f} GB "
             f"(4 layers: {e['weights_resident_bytes_4_layers'] / 1e9:.2f} GB); "
             f"{state_dict_tensors()} state-dict tensors")
    L.append(f"  read per step {e['weights_read_bytes'] / 1e9:.2f} GB (no embedding table)")
    L.append(f"  KV per token {e['kv_bytes_per_token']:,} B; StaticCache {e['static_cache_positions']} positions "
             f"= {e['static_cache_bytes']:,} B; DynamicCache after step 20 {e['dynamic_cache_bytes_step20']:,} B")
    L.append(f"  prefill of {PROMPT_TOKENS} tokens: intensity {e['prefill_intensity']:.1f} FLOP/B, floor "
             f"{e['prefill_floor_s'] * 1e3:.2f} ms (memory-bound)")
    L.append(f"  decode floor {e['decode_floor_s'] * 1e3:.2f} ms at 3,690 GB/s, "
             f"{e['decode_floor_practical_s'] * 1e3:.2f} ms at the practical 3,207 GB/s, "
             f"{e['decode_floor_chip_s'] * 1e3:.2f} ms if both devices' bandwidth counted")
    L.append(f"  TP=2 on one chip: HBM {e['tp2_hbm_s'] * 1e3:.2f} ms + all-reduces "
             f"{e['tp2_comm_s'] * 1e3:.2f} ms = {e['tp2_step_s'] * 1e3:.2f} ms")
    L.append("")
    L.append("Measured (case study table) and ratios")
    L.append(f"  StaticCache: {r['static_compiles']} compiling calls, steady steps {r['static_first']}-20 "
             f"mean {r['static_avg']:.2f} ms (median {r['static_median']:.2f}, spread "
             f"{r['static_spread']:.2f} ms), {r['tokens_per_s_static']:.1f} tokens/s")
    L.append(f"  DynamicCache: {r['dynamic_compiles']} compiling calls, steady steps {r['dynamic_first']}-20 "
             f"mean {r['dynamic_avg']:.2f} ms (median {r['dynamic_median']:.2f}), "
             f"{r['tokens_per_s_dynamic']:.1f} tokens/s")
    L.append(f"  dynamic / static: {r['dynamic_over_static']:.4f} on the published windows, "
             f"{r['dynamic_over_static_same_window']:.4f} on steps 4-20 for both "
             f"(static {r['static_avg_same_window']:.2f} ms)")
    L.append(f"  warm-up: static {r['static_warmup_ms'] / 1e3:.2f} s ({r['static_warmup_tokens']:,.0f} steady "
             f"tokens), dynamic {r['dynamic_warmup_ms'] / 1e3:.2f} s ({r['dynamic_warmup_tokens']:,.0f}); "
             f"dynamic pays {r['extra_warmup_ms'] / 1e3:.2f} s more")
    L.append(f"  whole run: static {r['static_total_ms'] / 1e3:.2f} s, dynamic {r['dynamic_total_ms'] / 1e3:.2f} s; "
             f"step 1 is {r['step1_over_steady']:,.0f}x a steady step; cold prefill is "
             f"{r['prefill_over_floor']:,.0f}x its floor")
    L.append(f"  floor / measured: {r['floor_over_static']:.1%} (static), {r['floor_over_dynamic']:.1%} "
             f"(dynamic); practical {r['practical_floor_over_static']:.1%}; per-chip reading "
             f"{r['chip_floor_over_static']:.1%}")
    L.append(f"  measured / floor {r['measured_over_floor']:.2f}x, gap {r['gap_ms']:.2f} ms; effective "
             f"bandwidth {r['effective_bw'] / 1e9:,.0f} GB/s")
    L.append(f"  loading 55.7 GB in {LOAD_S[0]:.0f} to {LOAD_S[1]:.0f} s: {r['load_gb_per_s_slow']:.3f} to "
             f"{r['load_gb_per_s_fast']:.3f} GB/s, the time of {r['load_tokens_fast']:,.0f} to "
             f"{r['load_tokens_slow']:,.0f} steady decode steps")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="also run the checks (no TPU needed)")
    ap.add_argument("--log", type=Path, help="a saved run of the case study notebook to analyze")
    args = ap.parse_args(argv)

    if args.log:
        runs = parse_log(args.log.read_text())
        if not runs:
            print("no 'Prefill done in' or 'Decode Step' lines found")
            return 1
        for prefix, run in runs.items():
            if run["prefill"] is None or len(run["decode"]) < 2:
                print(f"{prefix or '(no prefix)'}: incomplete run, skipped")
                continue
            s = summarize_run(run["prefill"], run["decode"])
            print(f"{prefix or '(no prefix)'}: {s['compiles']} compiling calls, steady from step "
                  f"{s['steady_first']}, mean {s['steady_avg']:.2f} ms, warm-up {s['warmup_ms'] / 1e3:.2f} s, "
                  f"floor is {s['floor_over_measured']:.0%} of it")
        print(f"published: StaticCache {STATIC_AVG_MS} ms (steps 2-20), DynamicCache {DYNAMIC_AVG_MS} ms (4-20)")
        return 0

    print("\n".join(worksheet()))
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

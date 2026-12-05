#!/usr/bin/env python3
"""Validated `sglang.launch_server` command lines for SGLang-TorchTPU (book chapter 19).

The profiles below reproduce the flags of SGLang-TorchTPU recipes, and every flag and environment
variable the builder accepts is one those sources use. The builder refuses anything else, so a
command it prints is one you can trace back to a page. Paths are in the sglang-torchtpu repository
(https://github.com/sgl-project/sglang-torchtpu) unless a URL is given:

* README.md                                  install, the gpt_oss_20b launch, port 30000, 4 chips and
                                             8 TensorCores per host, TP up to 8, 2 hosts at TP 16
* benchmark/tpu/recipe/README.md and         how a recipe's server_args render to flags (True -> bare
  benchmark/tpu/recipe/configs/config_eval.py  switch, None/False -> omitted, list -> flag then values)
* benchmark/tpu/recipe/configs/ base.py,     gpt-oss-20b-server, gpt-oss-20b-prefix-cache-offload,
  gpt_oss_20b/server.py,                     qwen3.8-27b-mtp-gate (rendered with the repository's
  gpt_oss_20b/prefix_cache_kv_offload.py,    `launch_server --dry-run`)
  qwen3_8_27b/mtp_gate.py, muse_spark/agentic.py
* sglang_tpu/ (tpu_platform.py, envs.py and  the TPU platform defaults, TPU-only flags and
  the attention backends and KV pools)       environment variables, and the four minimal launches
                                             (TP8 with explicit ladders, SEQ_ALONG_LANE KV, a Raiden
                                             prefill and decode pair)
* SUPPORT.md                                 tiers; PCP needs the dynamo tracer; DP attention with
                                             attn-TP > 1 needs --enable-dp-lm-head
* sglang_tpu/experimental/speculative/README.md   MTP and EAGLE3 need --speculative-eagle-topk 1
* docs/docs/advanced_features/server_arguments.mdx   upstream flag meanings, --enable-cache-report,
                                             --enable-metrics, --attn-dp-size
* https://llm-d.ai/docs/architecture/model-servers/sglang   --enable-metrics, KV events, HiCache
* code/samples/sample_02_vllm_sglang_agentic_serving_and_raiden.py (https://github.com/ainaomotayo/torchtpu-sprint-26h4, Apache 2.0;
  see NOTICE): the validated-profile idea and the KV-layout checks, adapted

Usage (from the repository root):
  python code/ch19_sglang/launch_profiles.py --cpu-smoke
  python code/ch19_sglang/launch_profiles.py --list
  python code/ch19_sglang/launch_profiles.py --profile gpt-oss-20b-agentic
  python code/ch19_sglang/launch_profiles.py --profile gpt-oss-20b-server \
      --set=--enable-cache-report --set=--enable-metrics
  python code/ch19_sglang/launch_profiles.py --launch gpt-oss-20b-server
      on a TPU7x host with sglang and sglang-tpu installed: replaces this process with the server
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import shutil
import sys
from typing import Any, Mapping, Sequence

# ----------------------------------------------------------------------------------------------- #
# Slices                                                                                           #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class Slice:
    name: str
    hosts: int
    tensorcores: int         # SGLang's --tp-size counts TensorCores: one process per core


SLICES: dict[str, Slice] = {
    # README "Supported hardware": single host, 4 chips, 8 TensorCores, TP up to 8;
    # multi-host, 2 hosts, TP 16.
    "v7x-8": Slice("v7x-8", 1, 8),
    "v7x-16": Slice("v7x-16", 2, 16),
}

# ----------------------------------------------------------------------------------------------- #
# What the sources document                                                                        #
# ----------------------------------------------------------------------------------------------- #

# Flag -> kind ("bool" takes no value, "list" takes one or more values, anything else one value).
FLAGS: dict[str, str] = {
    # Rendered by the recipes (launch_server --dry-run of server.py, prefix_cache_kv_offload.py,
    # mtp_gate.py) and the server arguments reference.
    "--model-path": "str", "--served-model-name": "str", "--device": "str", "--dtype": "str",
    "--host": "str", "--port": "int", "--grammar-backend": "str",
    "--attention-backend": "str", "--page-size": "int", "--kv-cache-dtype": "str",
    "--max-running-requests": "int", "--chunked-prefill-size": "int",
    "--max-prefill-tokens": "int", "--max-total-tokens": "int", "--context-length": "int",
    "--mem-fraction-static": "float", "--quantization": "str",
    "--enable-torch-compile": "bool", "--torch-compile-max-bs": "int",
    "--tpu-compile-tracer": "str", "--tpu-compile-tokens": "list", "--tpu-compile-bs": "list",
    "--tp-size": "int", "--ep-size": "int",
    "--disable-radix-cache": "bool", "--radix-eviction-policy": "str",
    "--enable-hierarchical-cache": "bool", "--hicache-io-backend": "str",
    "--hicache-mem-layout": "str", "--hicache-ratio": "float", "--hicache-write-policy": "str",
    "--enable-cache-report": "bool", "--enable-metrics": "bool",
    "--reasoning-parser": "str", "--tool-call-parser": "str",
    "--max-mamba-cache-size": "int", "--watchdog-timeout": "int", "--language-only": "bool",
    "--trust-remote-code": "bool",
    "--speculative-algorithm": "str", "--speculative-draft-model-path": "str",
    "--speculative-num-steps": "int", "--speculative-eagle-topk": "int",
    "--speculative-num-draft-tokens": "int",
    # Parallelism: server arguments reference and SUPPORT.md. --dp-size with --enable-dp-attention
    # is the deprecated spelling of --attn-dp-size (fields/parallel.py, removal after 2026-12-31).
    "--attn-dp-size": "int", "--dp-size": "int", "--enable-dp-attention": "bool",
    "--enable-dp-lm-head": "bool",
    # TPU-only flags of the sglang_tpu plugin (context parallelism, MoE, disaggregation).
    "--sampling-backend": "str", "--moe-runner-backend": "str", "--tpu-fp8-runtime": "str",
    "--attn-cp-size": "int", "--enable-prefill-cp": "bool", "--cp-strategy": "str",
    "--moe-dp-size": "int", "--dcp-size": "int", "--dcp-comm-backend": "str",
    "--disaggregation-mode": "str", "--disaggregation-transfer-backend": "str",
    "--disaggregation-bootstrap-port": "int",
    # llm-d SGLang page: KV events for prefix-cache-aware routing.
    "--enable-kv-cache-events": "bool", "--kv-events-config": "json",
}

ATTENTION_BACKENDS = ("pallas_tpu_rpa_v3", "pallas_tpu_rpa_batched", "pallas_tpu_flash",
                      "pallas_tpu_mla", "pallas_tpu_mla_sparse", "dsv4", "torch_native")
KV_CACHE_DTYPES = ("auto", "bf16", "bfloat16", "fp8_e4m3", "fp8_e5m2")
TRACERS = ("dynamo", "direct")
TPU_SPEC_ALGORITHMS = ("EAGLE3", "NEXTN", "DFLASH", "DSPARK")   # launch post; DFlash2 runs as DFLASH
SPEC_NEEDS_TOPK1 = ("EAGLE3", "NEXTN")          # spec worker README: "need --speculative-eagle-topk 1"
SPEC_NEEDS_DRAFT = ("EAGLE3", "DFLASH", "DSPARK")
DISAGG_MODES = ("prefill", "decode")
DISAGG_BACKENDS_TPU = ("raiden", "tpu")         # the transfer backends on TPU
HICACHE_IO_BACKENDS_TPU = ("torch_tpu", "raiden")
HICACHE_WRITE_POLICIES = ("write_back", "write_through", "write_through_selective")
RADIX_EVICTION_POLICIES = ("lru", "lfu", "slru", "priority")
BATCHED_RPA_MIN_PAGE = 256                      # tpu_platform.py: batched RPA needs page_size >= 256

ENV_VARS: dict[str, str] = {
    "SGLANG_PLATFORM": "tpu (in-tree TpuSRTPlatform) or tpu_oot (out-of-tree plugin)",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "persistent PJRT executables (TorchTPU compile cache)",
    "SGLANG_TPU_CHECK_RECOMPILATION": "log programs compiled after warmup (mtp_gate recipe)",
    "SGLANG_TPU_CHECK_RECOMPILATION_SITES": "attribute recompiles to source lines",
    "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": "TPU spec worker, on by default (spec README)",
    "SGLANG_TPU_HOST_PADDING_NO_D2H": "speculative metadata on host",
    "SGLANG_SPEC_TP_SYNC": "set to rng by the MTP and agentic recipes",
    "SGLANG_RAGGED_VERIFY_MODE": "set to static by the MTP recipe",
    "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "SEQ_ALONG_LANE KV pool for batched RPA",
    "SGLANG_TPU_USE_BLOCK_MAJOR_KV": "block-major KV pool for one-DMA Raiden pages",
    "SGLANG_TPU_FUSED_MOE_SC_GATHER": "SparseCore MoE gather; 0 for GPT-OSS (server.py)",
    "SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS": "HiCache write_back copy-ahead",
    "TORCH_LOGS": "PyTorch logging; the recipes set +recompiles or -dynamo",
}

_TRUE = ("1", "true", "yes", "on")


class ProfileError(ValueError):
    """The configuration uses an undocumented flag or a combination the sources rule out."""


# ----------------------------------------------------------------------------------------------- #
# Profiles                                                                                         #
# ----------------------------------------------------------------------------------------------- #

Args = tuple[tuple[str, Any], ...]


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    slice: str
    args: Args                       # (flag, value); value None for a switch, a list for list flags
    env: tuple[tuple[str, str], ...] = ()
    source: str = ""
    note: str = ""


def _a(*pairs: str | tuple[str, Any]) -> Args:
    return tuple((p, None) if isinstance(p, str) else p for p in pairs)


# The three recipe profiles are what `python -m benchmark.tpu.launch_server --config ... --dry-run`
# prints for each recipe, in the same order. base.py's runtime_env adds telemetry, LIBTPU_INIT_ARGS
# and logging variables; only the ones that change serving behavior are kept here.
_GPT_OSS_20B = _a(
    ("--device", "tpu"), ("--dtype", "bfloat16"), ("--host", "127.0.0.1"), ("--port", 30000),
    ("--grammar-backend", "none"), ("--attention-backend", "pallas_tpu_rpa_v3"),
    ("--page-size", 64), ("--max-running-requests", 64), ("--chunked-prefill-size", 4096),
    ("--max-prefill-tokens", 4096), ("--context-length", 9236), ("--torch-compile-max-bs", 64),
    "--enable-torch-compile", ("--kv-cache-dtype", "fp8_e4m3"),
    ("--model-path", "openai/gpt-oss-20b"), ("--served-model-name", "gpt-oss-20b"),
    ("--tp-size", 8), ("--ep-size", 8), ("--mem-fraction-static", 0.6),
    ("--tpu-compile-tracer", "direct"))

PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile("gpt-oss-20b-server", "v7x-8", _GPT_OSS_20B,
            env=(("SGLANG_PLATFORM", "tpu"), ("SGLANG_TPU_FUSED_MOE_SC_GATHER", "0")),
            source="recipe/configs/gpt_oss_20b/server.py (the README's first server)",
            note="TP8 with EP8 over one host; radix cache on; fp8 KV; page 64"),
    Profile("gpt-oss-20b-prefix-cache-offload", "v7x-8", _GPT_OSS_20B[:6] + _a(
        ("--page-size", 64), ("--max-running-requests", 8), ("--chunked-prefill-size", 2048),
        ("--max-prefill-tokens", 2048), ("--context-length", 4096), ("--torch-compile-max-bs", 8),
        "--enable-torch-compile", ("--kv-cache-dtype", "fp8_e4m3"),
        ("--model-path", "openai/gpt-oss-20b"), ("--served-model-name", "gpt-oss-20b"),
        ("--tp-size", 8), ("--ep-size", 8), ("--mem-fraction-static", 0.6),
        ("--tpu-compile-tracer", "direct"), ("--tpu-compile-bs", [1, 2, 4, 8]),
        ("--tpu-compile-tokens", [512, 1024, 2048]), ("--max-total-tokens", 8192),
        "--enable-hierarchical-cache", ("--hicache-io-backend", "raiden"),
        ("--hicache-mem-layout", "page_first_fused"), ("--hicache-ratio", 3.0),
        ("--hicache-write-policy", "write_through"), "--enable-cache-report",
        ("--reasoning-parser", "gpt-oss")),
            env=(("SGLANG_PLATFORM", "tpu"), ("SGLANG_TPU_FUSED_MOE_SC_GATHER", "0")),
            source="recipe/configs/gpt_oss_20b/prefix_cache_kv_offload.py (the PR gate)",
            note="an 8,192-token device pool and a host pool 3x larger, so a few prompts evict"),
    Profile("gpt-oss-20b-agentic", "v7x-8", _GPT_OSS_20B + _a(
        "--enable-cache-report", "--enable-metrics",
        ("--tool-call-parser", "gpt-oss"), ("--reasoning-parser", "gpt-oss")),
            env=(("SGLANG_PLATFORM", "tpu"), ("SGLANG_TPU_FUSED_MOE_SC_GATHER", "0")),
            source="derived: server.py plus the observability flags muse_spark/agentic.py sets "
                   "(enable_cache_report, enable_metrics) and the gpt-oss parsers",
            note="what this chapter's agentic client expects: cached_tokens in usage, /metrics"),
    Profile("qwen3.8-27b-mtp-gate", "v7x-8", _a(
        ("--device", "tpu"), ("--dtype", "bfloat16"), ("--host", "127.0.0.1"), ("--port", 30000),
        ("--grammar-backend", "none"), ("--attention-backend", "pallas_tpu_rpa_v3"),
        ("--page-size", 128), ("--max-running-requests", 16), ("--chunked-prefill-size", 2048),
        ("--max-prefill-tokens", 2048), ("--context-length", 4096), ("--torch-compile-max-bs", 16),
        "--enable-torch-compile", ("--quantization", "unquant"), ("--kv-cache-dtype", "bfloat16"),
        "--disable-radix-cache", ("--model-path", "/weights/Qwen3.8-27B"),
        ("--served-model-name", "Qwen/Qwen3.8-27B"), ("--tp-size", 8),
        ("--tpu-compile-tokens", [512, 2048]), ("--max-total-tokens", 65536),
        ("--max-mamba-cache-size", 16), ("--mem-fraction-static", 0.75),
        ("--watchdog-timeout", 3600), "--language-only", "--trust-remote-code",
        ("--tpu-compile-tracer", "direct"), ("--speculative-algorithm", "NEXTN"),
        ("--speculative-num-steps", 3), ("--speculative-eagle-topk", 1),
        ("--speculative-num-draft-tokens", 4)),
            env=(("SGLANG_PLATFORM", "tpu"), ("SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER", "1"),
                 ("SGLANG_SPEC_TP_SYNC", "rng"), ("SGLANG_RAGGED_VERIFY_MODE", "static"),
                 ("SGLANG_TPU_CHECK_RECOMPILATION", "1"), ("TORCH_LOGS", "-dynamo")),
            source="recipe/configs/qwen3_8_27b/mtp_gate.py",
            note="MTP 3/1/4 on the experimental spec worker; recompilation logging on"),
    Profile("qwen3-30b-a3b-tp8", "v7x-8", _a(
        ("--model-path", "Qwen/Qwen3-30B-A3B-FP8"), ("--tp-size", 8),
        ("--attention-backend", "pallas_tpu_rpa_v3"), ("--page-size", 64),
        ("--kv-cache-dtype", "fp8_e4m3"), "--enable-torch-compile", ("--tpu-compile-tracer", "dynamo"),
        ("--tpu-compile-bs", [1, 2, 4, 8, 16, 32, 64]),
        ("--tpu-compile-tokens", [128, 256, 512, 1024, 2048, 4096])),
            env=(("SGLANG_PLATFORM", "tpu_oot"),),
            source="sglang_tpu TPU flags: out-of-tree mode with explicit ladders",
            note="out-of-tree plugin mode with explicit token and batch-size ladders"),
    Profile("gpt-oss-120b-seq-along-lane", "v7x-8", _a(
        ("--model-path", "openai/gpt-oss-120b"), ("--tp-size", 8),
        ("--attention-backend", "pallas_tpu_rpa_batched"), ("--page-size", 256),
        ("--kv-cache-dtype", "fp8_e4m3"), "--enable-torch-compile"),
            env=(("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV", "1"),),
            source="sglang_tpu KV layouts: SEQ_ALONG_LANE with batched RPA",
            note="halves fp8 KV at one KV head per rank: 256 B per token per layer against 512"),
    Profile("gpt-oss-120b-pd-prefill", "v7x-8", _a(
        ("--model-path", "openai/gpt-oss-120b"), ("--tp-size", 8),
        ("--attention-backend", "pallas_tpu_rpa_v3"), ("--page-size", 64),
        ("--disaggregation-mode", "prefill"), ("--disaggregation-transfer-backend", "raiden"),
        ("--host", "0.0.0.0"), ("--port", 30001), ("--disaggregation-bootstrap-port", 8998)),
            source="sglang_tpu disaggregation over Raiden, prefill server",
            note="registers its KV pages with TPU Sync; decode pulls them"),
    Profile("gpt-oss-120b-pd-decode", "v7x-8", _a(
        ("--model-path", "openai/gpt-oss-120b"), ("--tp-size", 8),
        ("--attention-backend", "pallas_tpu_rpa_v3"), ("--page-size", 64),
        ("--disaggregation-mode", "decode"), ("--disaggregation-transfer-backend", "raiden"),
        ("--host", "0.0.0.0"), ("--port", 30002)),
            source="sglang_tpu disaggregation over Raiden, decode server",
            note="consumer-pull; pages already in its own radix cache are not sent"),
)}

# ----------------------------------------------------------------------------------------------- #
# Recipe rendering and radix arithmetic                                                            #
# ----------------------------------------------------------------------------------------------- #


def server_args_to_cli(settings: Mapping[str, Any]) -> list[str]:
    """Render a recipe's `server_args` dict to flags, by the recipe README's rules.

    True emits the bare switch, False and None omit the flag, a list emits the flag then each value,
    a dict emits the flag and compact JSON, anything else the flag and str(value). Same behavior as
    benchmark/tpu/recipe/configs/config_eval.py, so a recipe you paste renders identically.
    """
    out: list[str] = []
    for name, value in settings.items():
        flag = "--" + name.replace("_", "-")
        if value is None or value is False:
            continue
        if value is True:
            out.append(flag)
        elif isinstance(value, list):
            out.extend([flag, *map(str, value)])
        elif isinstance(value, dict):
            out.extend([flag, json.dumps(value, allow_nan=False)])
        else:
            out.extend([flag, str(value)])
    return out


def cli_to_args(argv: Sequence[str]) -> Args:
    """Inverse of rendering: group a flat flag list into (flag, value) pairs."""
    pairs: list[tuple[str, Any]] = []
    i = 0
    while i < len(argv):
        flag = argv[i]
        if not flag.startswith("--"):
            raise ProfileError(f"expected a flag at position {i}, got {flag!r}")
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--"):
            j += 1
        vals = list(argv[i + 1:j])
        kind = FLAGS.get(flag, "str")
        if not vals:
            pairs.append((flag, None))
        elif kind == "list":
            pairs.append((flag, vals))
        elif len(vals) == 1:
            pairs.append((flag, vals[0]))
        else:
            raise ProfileError(f"{flag} takes one value, got {vals}")
        i = j
    return tuple(pairs)


def radix_reusable_tokens(matched_tokens: int, page_size: int) -> int:
    """Tokens of a prefix match the engine can reuse: the match floored to a whole page.

    The gpt_oss_20b recipe's comment on --page-size: "the granularity a radix prefix match is
    floored to". A 1,000-token match at page 64 reuses 960 tokens and prefills the rest.
    """
    if page_size <= 0 or matched_tokens < 0:
        raise ValueError("page_size must be positive and matched_tokens non-negative")
    return (matched_tokens // page_size) * page_size


def prefill_tokens(prompt_tokens: int, matched_tokens: int, page_size: int) -> int:
    """Tokens a request must prefill after a radix hit of `matched_tokens`."""
    if matched_tokens > prompt_tokens:
        raise ValueError("a match cannot be longer than the prompt")
    return prompt_tokens - radix_reusable_tokens(matched_tokens, page_size)


# ----------------------------------------------------------------------------------------------- #
# Validation and building                                                                          #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass
class Launch:
    name: str
    slice: Slice
    args: Args
    env: dict[str, str]
    warnings: list[str]

    def get(self, flag: str, default: Any = None) -> Any:
        for f, v in self.args:
            if f == flag:
                return True if v is None else v
        return default

    def command(self) -> list[str]:
        cmd = ["python", "-m", "sglang.launch_server"]
        for f, v in self.args:
            cmd.append(f)
            if isinstance(v, (list, tuple)):
                cmd.extend(str(x) for x in v)
            elif v is not None:
                cmd.append(str(v))
        return cmd

    def shell(self) -> str:
        lines = [f"export {k}={shlex.quote(v)}" for k, v in self.env.items()]
        lines.append(shell_join(self.command()))
        return "\n".join(lines)


def shell_join(cmd: Sequence[str]) -> str:
    """One flag per line, values quoted, ready to paste."""
    head = " ".join(shlex.quote(c) for c in cmd[:3])
    parts, i = [head], 3
    while i < len(cmd):
        j = i + 1
        while j < len(cmd) and not cmd[j].startswith("--"):
            j += 1
        parts.append(" ".join(shlex.quote(c) for c in cmd[i:j]))
        i = j
    return " \\\n  ".join(parts)


def _on(env: Mapping[str, str], key: str) -> bool:
    return env.get(key, "0").strip().lower() in _TRUE


def _int(v: Any, flag: str) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ProfileError(f"{flag} needs an integer, got {v!r}") from None


def validate(args: Args, env: Mapping[str, str], slice_: Slice) -> list[str]:
    """Raise ProfileError for what the sources rule out; return warnings for what they advise."""
    errs: list[str] = []
    warn: list[str] = []
    seen: dict[str, Any] = {}
    for flag, val in args:
        if flag not in FLAGS:
            errs.append(f"{flag} is not a flag the SGLang-TorchTPU sources use")
            continue
        if flag in seen:
            errs.append(f"{flag} given twice")
        kind = FLAGS[flag]
        if kind == "bool" and val is not None:
            errs.append(f"{flag} is a switch and takes no value")
        if kind != "bool" and val is None:
            errs.append(f"{flag} needs a value")
        if kind == "json" and val is not None:
            try:
                json.loads(val)
            except (TypeError, ValueError):
                errs.append(f"{flag} needs JSON, got {val!r}")
        seen[flag] = True if val is None else val
    for key in env:
        if key not in ENV_VARS:
            errs.append(f"environment variable {key} is not one the sources use")
    if errs:
        raise ProfileError("; ".join(errs))

    g = seen.get
    if not g("--model-path"):
        errs.append("--model-path is required")
    backend = g("--attention-backend", "pallas_tpu_rpa_v3")     # TPU default (tpu_platform.py)
    page = _int(g("--page-size", 256 if backend == "pallas_tpu_rpa_batched" else 64), "--page-size")
    if backend not in ATTENTION_BACKENDS:
        errs.append(f"--attention-backend {backend!r} is not a TPU backend {ATTENTION_BACKENDS}")
    if backend == "pallas_tpu_rpa_batched" and page < BATCHED_RPA_MIN_PAGE:
        errs.append(f"pallas_tpu_rpa_batched needs --page-size >= {BATCHED_RPA_MIN_PAGE}, got {page}")
    kv = g("--kv-cache-dtype")
    if kv is not None and kv not in KV_CACHE_DTYPES:
        errs.append(f"--kv-cache-dtype {kv!r} is not one of {KV_CACHE_DTYPES}")
    tracer = g("--tpu-compile-tracer")
    if tracer is not None and tracer not in TRACERS:
        errs.append(f"--tpu-compile-tracer must be dynamo or direct, got {tracer!r}")

    # Devices: SGLang counts TP over the whole engine; DP attention splits it.
    tp = _int(g("--tp-size", 1), "--tp-size")
    if tp > slice_.tensorcores:
        errs.append(f"--tp-size {tp} needs {tp} TensorCores, {slice_.name} has {slice_.tensorcores}")
    ep = g("--ep-size")
    if ep is not None and tp % _int(ep, "--ep-size"):
        errs.append(f"--ep-size {ep} must divide --tp-size {tp}")
    if g("--enable-dp-attention") or (g("--dp-size") and not g("--attn-dp-size")):
        warn.append("--dp-size N --enable-dp-attention is the deprecated spelling; "
                    "the server arguments reference says use --attn-dp-size N")
    for f in ("--attn-dp-size", "--dp-size"):
        if g(f) is not None and tp % _int(g(f), f):
            errs.append(f"{f} {g(f)} must divide --tp-size {tp}")

    # Context parallelism (plugin: batched RPA and torch.compile required; SUPPORT.md: dynamo).
    cp = _int(g("--attn-cp-size", 1), "--attn-cp-size")
    dcp = _int(g("--dcp-size", 1), "--dcp-size")
    if cp > 1 or dcp > 1:
        if backend != "pallas_tpu_rpa_batched":
            errs.append("prefill or decode context parallelism needs pallas_tpu_rpa_batched")
        if not g("--enable-torch-compile"):
            errs.append("context parallelism needs --enable-torch-compile")
    if cp > 1 and tracer == "direct":
        errs.append("prefill context parallelism needs the dynamo tracer (SUPPORT.md)")

    # KV layouts (plugin KV pools; the KV-layout checks of sample_02's validator).
    sal, bm = _on(env, "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV"), _on(env, "SGLANG_TPU_USE_BLOCK_MAJOR_KV")
    spec = g("--speculative-algorithm")
    mode = g("--disaggregation-mode")
    xfer = g("--disaggregation-transfer-backend")
    if sal and (backend != "pallas_tpu_rpa_batched" or page < BATCHED_RPA_MIN_PAGE):
        errs.append("SGLANG_TPU_USE_SEQ_ALONG_LANE_KV needs pallas_tpu_rpa_batched and --page-size >= 256")
    if bm:
        if backend != "pallas_tpu_rpa_v3":
            errs.append("SGLANG_TPU_USE_BLOCK_MAJOR_KV needs pallas_tpu_rpa_v3")
        if spec:
            errs.append("SGLANG_TPU_USE_BLOCK_MAJOR_KV does not support speculative decoding")
        if mode and xfer != "raiden":
            errs.append("SGLANG_TPU_USE_BLOCK_MAJOR_KV supports P/D over raiden only")
    if sal and bm:
        errs.append("pick one KV layout: SEQ_ALONG_LANE or block-major")

    # Speculative decoding on TPU.
    if spec is not None:
        if spec not in TPU_SPEC_ALGORITHMS:
            errs.append(f"--speculative-algorithm {spec!r}: the TPU launch lists {TPU_SPEC_ALGORITHMS}")
        if spec in SPEC_NEEDS_TOPK1 and str(g("--speculative-eagle-topk", "")) != "1":
            errs.append(f"{spec} on the TPU spec worker needs --speculative-eagle-topk 1 (no draft trees)")
        if spec in SPEC_NEEDS_DRAFT and not g("--speculative-draft-model-path"):
            errs.append(f"{spec} needs --speculative-draft-model-path")

    # Disaggregation and HiCache.
    if mode is not None and mode not in DISAGG_MODES:
        errs.append(f"--disaggregation-mode must be prefill or decode, got {mode!r}")
    if xfer is not None and xfer not in DISAGG_BACKENDS_TPU:
        errs.append(f"--disaggregation-transfer-backend on TPU is raiden or tpu, got {xfer!r}")
    if mode is not None and xfer is None:
        errs.append("--disaggregation-mode needs --disaggregation-transfer-backend raiden or tpu on TPU")
    hio = g("--hicache-io-backend")
    if hio is not None:
        if hio not in HICACHE_IO_BACKENDS_TPU:
            errs.append(f"--hicache-io-backend on TPU is torch_tpu or raiden, got {hio!r}")
        if not g("--enable-hierarchical-cache"):
            errs.append("--hicache-io-backend needs --enable-hierarchical-cache")
        if hio == "raiden" and (backend != "pallas_tpu_rpa_v3"
                                or g("--hicache-mem-layout") != "page_first_fused"):
            errs.append("raiden HiCache reloads need pallas_tpu_rpa_v3 and "
                        "--hicache-mem-layout page_first_fused")
    pol = g("--hicache-write-policy")
    if pol is not None and pol not in HICACHE_WRITE_POLICIES:
        errs.append(f"--hicache-write-policy must be one of {HICACHE_WRITE_POLICIES}")
    ev = g("--radix-eviction-policy")
    if ev is not None and ev not in RADIX_EVICTION_POLICIES:
        errs.append(f"--radix-eviction-policy must be one of {RADIX_EVICTION_POLICIES}")
    if g("--disable-radix-cache") and (g("--enable-hierarchical-cache") or g("--enable-cache-report")):
        warn.append("--disable-radix-cache turns prefix caching off: nothing will be cached or reported")

    # Compile ladders: the recipes end them at the chunk size and the running-request cap.
    toks = [_int(x, "--tpu-compile-tokens") for x in g("--tpu-compile-tokens", [])]
    bss = [_int(x, "--tpu-compile-bs") for x in g("--tpu-compile-bs", [])]
    if (toks or bss) and not g("--enable-torch-compile"):
        warn.append("--tpu-compile-tokens and --tpu-compile-bs are the ladders --enable-torch-compile warms")
    if toks != sorted(set(toks)) or bss != sorted(set(bss)):
        errs.append("compile ladders must be strictly increasing")
    chunk = g("--chunked-prefill-size")
    if toks and chunk is not None and max(toks) < _int(chunk, "--chunked-prefill-size"):
        warn.append(f"largest --tpu-compile-tokens {max(toks)} is below --chunked-prefill-size {chunk}; "
                    "the recipes end the token ladder at the chunk size")
    mrr = g("--max-running-requests")
    if bss and mrr is not None and max(bss) < _int(mrr, "--max-running-requests"):
        warn.append(f"largest --tpu-compile-bs {max(bss)} is below --max-running-requests {mrr}; "
                    "the recipes end the batch ladder at the running-request cap")

    plat = env.get("SGLANG_PLATFORM")
    if plat is not None and plat not in ("tpu", "tpu_oot"):
        errs.append("SGLANG_PLATFORM must be tpu or tpu_oot")
    if errs:
        raise ProfileError("; ".join(errs))
    return warn


def build(name: str, *, slice_name: str | None = None,
          overrides: Sequence[tuple[str, Any]] = (), env: Mapping[str, str] | None = None,
          cache_root: str | None = None, check_recompilation: bool = False) -> Launch:
    """Start from a profile, apply overrides, validate, and return the launch.

    An override is (flag, value): value None adds a switch, False removes the flag, a list sets a
    list flag. `cache_root` sets TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT; `check_recompilation`
    sets SGLANG_TPU_CHECK_RECOMPILATION=1 (log programs compiled after warmup).
    """
    if name not in PROFILES:
        raise ProfileError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
    prof = PROFILES[name]
    sl = SLICES[slice_name or prof.slice] if (slice_name or prof.slice) in SLICES else None
    if sl is None:
        raise ProfileError(f"unknown slice {slice_name!r}; choose from {sorted(SLICES)}")
    args = list(prof.args)
    for flag, val in overrides:
        idx = next((i for i, (f, _) in enumerate(args) if f == flag), None)
        if val is False:
            if idx is not None:
                args.pop(idx)
            continue
        if idx is None:
            args.append((flag, val))
        else:
            args[idx] = (flag, val)
    e = dict(prof.env)
    e.update(env or {})
    if cache_root:
        e["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = os.path.join(cache_root, "torch_tpu")
    if check_recompilation:
        e["SGLANG_TPU_CHECK_RECOMPILATION"] = "1"
    warnings = validate(tuple(args), e, sl)
    return Launch(name, sl, tuple(args), e, warnings)


# ----------------------------------------------------------------------------------------------- #
# CLI                                                                                              #
# ----------------------------------------------------------------------------------------------- #


def _parse_set(items: Sequence[str]) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for it in items:
        if it.startswith("!"):
            out.append((it[1:], False))
            continue
        flag, sep, val = it.partition("=")
        if not sep:
            out.append((flag, None))
        elif FLAGS.get(flag) == "list":
            out.append((flag, val.split(",")))
        else:
            out.append((flag, val))
    return out


def cpu_smoke() -> int:
    ok = True
    for name, prof in PROFILES.items():
        launch = build(name)
        cmd = launch.command()
        print(f"[{name}] {launch.slice.name}, {prof.source}")
        print(f"  {len(cmd) - 3} argv items; " + (f"warnings: {launch.warnings}" if launch.warnings
                                                   else "no warnings"))
    # The recipe renderer reproduces the dry-run of gpt_oss_20b/server.py.
    recipe = {"device": "tpu", "dtype": "bfloat16", "host": "127.0.0.1", "port": 30000,
              "grammar_backend": "none", "attention_backend": "pallas_tpu_rpa_v3", "page_size": 64,
              "max_running_requests": 64, "chunked_prefill_size": 4096, "max_prefill_tokens": 4096,
              "context_length": 9236, "torch_compile_max_bs": 64, "enable_torch_compile": True,
              "quantization": None, "kv_cache_dtype": "fp8_e4m3", "disable_radix_cache": False,
              "model_path": "openai/gpt-oss-20b", "served_model_name": "gpt-oss-20b", "tp_size": 8,
              "ep_size": 8, "mem_fraction_static": 0.6, "tpu_compile_tracer": "direct"}
    same = cli_to_args(server_args_to_cli(recipe)) == tuple(
        (f, None if v is None else (v if isinstance(v, list) else str(v))) for f, v in _GPT_OSS_20B)
    print(f"recipe dict renders to the gpt-oss-20b-server profile: {same}")
    ok &= same
    print(f"radix reuse at page 64: a 1,000-token match reuses {radix_reusable_tokens(1000, 64)} "
          f"tokens; a 3,300-token prompt then prefills {prefill_tokens(3300, 1000, 64)}")
    bad = [("gpt-oss-120b-seq-along-lane", {"overrides": [("--page-size", 128)]}),
           ("qwen3.8-27b-mtp-gate", {"overrides": [("--speculative-eagle-topk", 4)]}),
           ("gpt-oss-20b-server", {"slice_name": "v7x-8", "overrides": [("--tp-size", 16)]}),
           ("gpt-oss-20b-server", {"overrides": [("--enable-prefix-caching", None)]})]
    for name, kw in bad:
        try:
            build(name, **kw)
            print(f"  NOT rejected: {name} {kw}")
            ok = False
        except ProfileError as e:
            print(f"  rejected: {name} {kw['overrides']}: {e}")
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--profile")
    ap.add_argument("--launch", metavar="NAME", help="exec the server (TPU host only)")
    ap.add_argument("--slice", choices=sorted(SLICES))
    ap.add_argument("--set", action="append", default=[], metavar="FLAG[=VALUE]",
                    help="override: --set=--max-running-requests=32, --set=--enable-metrics, "
                         "--set=!--disable-radix-cache, lists comma separated")
    ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--cache-root")
    ap.add_argument("--ci", action="store_true", help="SGLANG_TPU_CHECK_RECOMPILATION=1")
    a = ap.parse_args(argv)
    if a.cpu_smoke:
        return cpu_smoke()
    if a.list:
        for name, p in PROFILES.items():
            print(f"{name:34s} {p.slice:7s} {p.note}")
        return 0
    name = a.profile or a.launch
    if not name:
        ap.print_help()
        return 2
    env = dict(kv.split("=", 1) for kv in a.env)
    try:
        launch = build(name, slice_name=a.slice, overrides=_parse_set(a.set), env=env,
                       cache_root=a.cache_root, check_recompilation=a.ci)
    except ProfileError as e:
        print(f"error: {name}: {e}", file=sys.stderr)
        return 1
    for w in launch.warnings:
        print(f"# warning: {w}")
    if a.launch:
        exe = shutil.which("python") or sys.executable
        os.environ.update(launch.env)
        cmd = launch.command()
        os.execv(exe, [exe, *cmd[1:]])
    print(launch.shell())
    return 0


if __name__ == "__main__":
    sys.exit(main())

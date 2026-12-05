#!/usr/bin/env python3
"""Validated `vllm serve` command lines for vLLM-TorchTPU (book chapter 18).

Every profile below reproduces the flags of a recipe from the vLLM-TorchTPU documentation, and
every flag and environment variable the builder accepts is one those documents use. The builder
refuses anything else, so a command it prints is one you can trace back to a page. The pages are
under https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/:

* getting_started/quickstart/           quickstart-tp1, quickstart-tp8-ep
* deployment/v6e_recipes/               v6e-1-qwen3-8b, v6e-4-qwen3.5-35b, v6e-8-llama3.3-70b;
                                        v6e HBM; fp8 KV tip
* deployment/v7x_recipes/               v7x-8-qwen3.5-397b-dp8-ep, v7x-8-qwen3-coder-30b-guard;
                                        v7x HBM
* user_guide/parallelism/               pp-llama3.1-70b; device count DP * TP * PP * PCP
* user_guide/speculative_decoding/      spec-eagle3-qwen3-32b, spec-mtp-qwen3.5-35b,
                                        spec-ngram-llama3.1-8b
* user_guide/quantization/              --quantization methods
* user_guide/compilation_cache/         cache roots, VLLM_XLA_CHECK_RECOMPILATION
* reference/env_vars/                   VLLM_XLA_CACHE_PATH, precompile variables
* developers_guide/benchmarking/        the `vllm bench serve` client recipe

The token bucket rule (sizes double from 16, the last bucket is exactly --max-num-batched-tokens)
mirrors `_get_token_paddings` in vllm_torchtpu/platforms/tpu_platform.py
(https://github.com/vllm-project/vllm-torchtpu); with
`--compilation-config '{"compile_sizes": [...]}'` the engine pads to those sizes instead.
Parts of this module derive from code/samples/sample_02_vllm_sglang_agentic_serving_and_raiden.py
(Apache 2.0; see NOTICE).

Usage (from the repository root):
  python code/ch18_vllm/launch_profiles.py --cpu-smoke
      builds and validates every profile, shows two rejected configurations, ends "cpu-smoke: OK"
  python code/ch18_vllm/launch_profiles.py --list
  python code/ch18_vllm/launch_profiles.py --profile quickstart-tp1 --cache-root /mnt/cache
  python code/ch18_vllm/launch_profiles.py --profile v7x-8-qwen3-coder-30b-guard \
      --set=--max-num-batched-tokens=4096 --ci
  python code/ch18_vllm/launch_profiles.py --bench v7x-8-qwen3-coder-30b-guard \
      --input-len 1024 --output-len 1024 --concurrency 64
  python code/ch18_vllm/launch_profiles.py --launch quickstart-tp1
      on a TPU VM with vllm-torchtpu installed: replaces this process with `vllm serve ...`
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shlex
import shutil
import sys
from typing import Iterable, Sequence

GB = 10**9

# ----------------------------------------------------------------------------------------------- #
# Slices                                                                                           #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class Slice:
    name: str
    generation: str          # "v6e" or "v7x"
    hosts: int
    devices: int             # logical PyTorch devices (a v7x chip is two)
    hbm_gb_per_device: float


SLICES: dict[str, Slice] = {
    # TPU v6e serving recipes (deployment/v6e_recipes/): 1 TensorCore and 32 GB of HBM per chip.
    "v6e-1": Slice("v6e-1", "v6e", 1, 1, 32),
    "v6e-4": Slice("v6e-4", "v6e", 1, 4, 32),
    "v6e-8": Slice("v6e-8", "v6e", 1, 8, 32),
    "v6e-16": Slice("v6e-16", "v6e", 2, 16, 32),
    # TPU v7x serving recipes (deployment/v7x_recipes/): 2 logical devices per chip, 96 GB per device,
    # 8 devices per 4-chip host; v7x-16 is 2 hosts, v7x-32 is 4 hosts.
    "v7x-8": Slice("v7x-8", "v7x", 1, 8, 96),
    "v7x-16": Slice("v7x-16", "v7x", 2, 16, 96),
    "v7x-32": Slice("v7x-32", "v7x", 4, 32, 96),
}

# ----------------------------------------------------------------------------------------------- #
# What the sources document                                                                        #
# ----------------------------------------------------------------------------------------------- #

# flag -> value kind. "bool" flags take no value. Every flag appears in at least one of the files
# named in the module docstring.
FLAGS: dict[str, str] = {
    "--tensor-parallel-size": "int",            # parallelism guide
    "--data-parallel-size": "int",              # parallelism guide
    "--pipeline-parallel-size": "int",          # parallelism guide
    "--prefill-context-parallel-size": "int",   # parallelism guide
    "--decode-context-parallel-size": "int",    # parallelism guide
    "--enable-expert-parallel": "bool",         # parallelism guide
    "--max-model-len": "int",                   # quickstart, every recipe
    "--max-num-batched-tokens": "int",          # quickstart, recipes; chunked prefill (supported models)
    "--max-num-seqs": "int",                    # v7x recipes, parallelism guide
    "--gpu-memory-utilization": "float",        # parallelism guide, quantization guide, recipes
    "--kv-cache-dtype": "str",                  # quantization guide, recipes
    "--quantization": "str",                    # quantization guide
    "--block-size": "int",                      # parallelism guide, v7x recipes
    "--attention-backend": "str",               # v6e and v7x recipes, supported models (RPA v3)
    "--async-scheduling": "bool",               # quickstart, recipes
    "--enable-prefix-caching": "bool",          # supported models (automatic prefix caching)
    "--no-enable-prefix-caching": "bool",       # v7x recipes
    "--compilation-config": "json",             # supported models, v7x Kimi-K3 recipe
    "--speculative-config": "json",             # speculative decoding guide
    "--language-model-only": "bool",            # v7x recipes, supported models
    "--limit-mm-per-prompt": "json",            # v7x recipes, supported models
    "--default-chat-template-kwargs": "json",   # v7x recipes
    "--trust-remote-code": "bool",              # v7x recipes
    "--enable-lora": "bool",                    # quickstart, supported models
    "--max-lora-rank": "int",                   # quickstart, supported models
    "--port": "int",                            # quickstart
}

KV_CACHE_DTYPES = ("fp8", "fp8_e4m3")           # quantization guide and recipes; omit for bf16
QUANTIZATION_METHODS = ("fp8", "compressed-tensors", "mxfp4", "nvfp4", "awq", "gptq",
                        "deepseek_v4_fp8", "online_fp8")            # quantization guide, section 1
ATTENTION_BACKENDS = ("CUSTOM",)                # recipes and supported models
SPEC_METHODS = ("eagle3", "mtp", "qwen3_next_mtp", "dflash", "dspark", "ngram", "suffix")
SPEC_NEEDS_DRAFT = ("eagle3", "dflash", "dspark")                 # "Requires Draft Checkpoint? Yes"
DFLASH_MAX_K = 16                               # "proposing up to 16 tokens in a single forward pass"

# Environment variables the builder accepts, with the documented meaning.
ENV_VARS: dict[str, str] = {
    "VLLM_XLA_CACHE_PATH": "persistent XLA/PJRT compilation cache (env vars reference, quickstart)",
    "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "native PJRT executables (compilation cache guide)",
    "VLLM_CACHE_ROOT": "vLLM Dynamo, guard and AOT artifacts (compilation cache guide)",
    "VLLM_XLA_CHECK_RECOMPILATION": "log graphs compiled after warmup; 1 in CI, 0 in production",
    "TPU_PARALLEL_PRECOMPILE": "parallel compilation during warmup",
    "TPU_PRECOMPILE_PEER_REPLAY": "one rank per host compiles each range, the others replay it",
    "TPU_PRECOMPILE_PEER_WAIT_S": "seconds a rank waits for a range's owner (default 600)",
    "VLLM_DISABLE_COMPILE_CACHE": "disables vLLM's compile cache (breaks peer replay)",
    "TPU_TOKEN_BUCKET_EXTRA": "extra token bucket sizes to precompile",
    "TPU_TOKEN_BUCKET_LINEAR": "linearly spaced token buckets",
    "USE_MOE_SPARSE_CORE": "SparseCore offload for MoE routing (default on)",
    "ONEHOT_MOE_PERMUTE_THRESHOLD": "one-hot versus SparseCore MoE permute threshold",
    "TPU_FP8_LINEAR_W8A16_MAX_ROWS": "bf16 activations against fp8 weights for small buckets",
    "TPU_MULTIHOST_BACKEND": "mp (default) or ray",
}

_TRUE = ("1", "true", "yes", "on")             # env vars reference: accepted boolean spellings


class ProfileError(ValueError):
    """The configuration uses an undocumented flag or a combination the sources rule out."""


# ----------------------------------------------------------------------------------------------- #
# Profiles                                                                                         #
# ----------------------------------------------------------------------------------------------- #

Args = tuple[tuple[str, str | None], ...]


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    model: str
    slice: str
    args: Args
    env: tuple[tuple[str, str], ...] = ()
    source: str = ""
    note: str = ""


def _a(*pairs: str | tuple[str, str]) -> Args:
    return tuple((p, None) if isinstance(p, str) else p for p in pairs)


PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile("quickstart-tp1", "meta-llama/Llama-3.2-1B-Instruct", "v7x-8",
            _a(("--tensor-parallel-size", "1"), ("--max-model-len", "4096"), ("--port", "8000")),
            source="getting_started/quickstart.md, Single-Chip (TP=1)",
            note="the first server: one device, bf16 KV cache"),
    Profile("quickstart-tp8-ep", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", "v7x-8",
            _a(("--tensor-parallel-size", "8"), "--enable-expert-parallel",
               ("--kv-cache-dtype", "fp8"), ("--max-model-len", "16384"),
               ("--max-num-batched-tokens", "8192"), "--async-scheduling", ("--port", "8000")),
            source="getting_started/quickstart.md, 8-Device TPU Host (TP=8 + Expert Parallelism)",
            note="an fp8 MoE checkpoint over a whole v7x host"),
    Profile("v6e-1-qwen3-8b", "Qwen/Qwen3-8B", "v6e-1",
            _a(("--tensor-parallel-size", "1"), ("--kv-cache-dtype", "fp8"),
               ("--max-model-len", "8192"), ("--max-num-batched-tokens", "2048"),
               ("--gpu-memory-utilization", "0.90"), "--async-scheduling", ("--port", "8000")),
            source="deployment/v6e_recipes.md, v6e-1",
            note="1B to 8B dense models on one 32 GB chip"),
    Profile("v6e-4-qwen3.5-35b", "Qwen/Qwen3.5-35B-A3B-FP8", "v6e-4",
            _a(("--tensor-parallel-size", "4"), "--enable-expert-parallel",
               ("--quantization", "fp8"), ("--kv-cache-dtype", "fp8"),
               ("--attention-backend", "CUSTOM"), ("--max-model-len", "16384"),
               ("--max-num-batched-tokens", "4096"), ("--gpu-memory-utilization", "0.92"),
               "--async-scheduling", ("--port", "8000")),
            source="deployment/v6e_recipes.md, v6e-4",
            note="30B to 35B dense and MoE checkpoints"),
    Profile("v6e-8-llama3.3-70b", "meta-llama/Llama-3.3-70B-Instruct", "v6e-8",
            _a(("--tensor-parallel-size", "8"), ("--kv-cache-dtype", "fp8"),
               ("--max-model-len", "16384"), ("--max-num-batched-tokens", "4096"),
               ("--gpu-memory-utilization", "0.92"), "--async-scheduling", ("--port", "8000")),
            source="deployment/v6e_recipes.md, v6e-8",
            note="70B dense on one host without multi-host networking"),
    Profile("v7x-8-qwen3.5-397b-dp8-ep", "Qwen/Qwen3.5-397B-A17B-FP8", "v7x-8",
            _a(("--tensor-parallel-size", "1"), ("--data-parallel-size", "8"),
               "--enable-expert-parallel", ("--quantization", "fp8"), ("--kv-cache-dtype", "fp8"),
               ("--attention-backend", "CUSTOM"), ("--max-model-len", "10240"),
               ("--max-num-batched-tokens", "1024"), ("--max-num-seqs", "64"),
               ("--gpu-memory-utilization", "0.92"), ("--block-size", "256"), "--async-scheduling",
               "--no-enable-prefix-caching", "--language-model-only",
               ("--limit-mm-per-prompt", '{"image":0,"video":0}'),
               ("--default-chat-template-kwargs", '{"enable_thinking":false}'), ("--port", "8000")),
            env=(("USE_MOE_SPARSE_CORE", "1"), ("ONEHOT_MOE_PERMUTE_THRESHOLD", "32768")),
            source="deployment/v7x_recipes.md, qwen3.5-397b-fp8-tp1-dp8-ep.sh",
            note="reference throughput recipe: data-parallel attention plus expert parallelism"),
    Profile("v7x-8-qwen3-coder-30b-guard", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", "v7x-8",
            _a(("--tensor-parallel-size", "8"), "--enable-expert-parallel",
               ("--quantization", "fp8"), ("--kv-cache-dtype", "fp8"),
               ("--attention-backend", "CUSTOM"), ("--max-model-len", "16384"),
               ("--max-num-batched-tokens", "8192"), ("--max-num-seqs", "512"),
               ("--gpu-memory-utilization", "0.95"), "--async-scheduling",
               "--no-enable-prefix-caching", ("--port", "8000")),
            source="deployment/v7x_recipes.md, qwen3-coder-30b-fp8-tp8-ep.sh",
            note="the PR-time performance guard configuration"),
    Profile("pp-llama3.1-70b", "meta-llama/Llama-3.1-70B-Instruct", "v7x-8",
            _a(("--tensor-parallel-size", "4"), ("--pipeline-parallel-size", "2"),
               ("--max-model-len", "8192")),
            source="user_guide/parallelism.md, section 4",
            note="pipeline parallelism composed with TP"),
    Profile("spec-eagle3-qwen3-32b", "Qwen/Qwen3-32B", "v7x-8",
            _a(("--tensor-parallel-size", "8"), ("--max-model-len", "8192"),
               ("--speculative-config", '{"method": "eagle3", '
                '"model": "RedHatAI/Qwen3-32B-speculator.eagle3", "num_speculative_tokens": 3}')),
            source="user_guide/speculative_decoding.md, section 1",
            note="EAGLE-3 draft checkpoint, 3 speculative tokens"),
    Profile("spec-mtp-qwen3.5-35b", "Qwen/Qwen3.5-35B-A3B-FP8", "v7x-8",
            _a(("--tensor-parallel-size", "4"), "--enable-expert-parallel",
               ("--kv-cache-dtype", "fp8"),
               ("--speculative-config", '{"method": "mtp", "num_speculative_tokens": 1}')),
            source="user_guide/speculative_decoding.md, section 2",
            note="MTP heads built into the checkpoint"),
    Profile("spec-ngram-llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct", "v7x-8",
            _a(("--tensor-parallel-size", "2"),
               ("--speculative-config", '{"method": "ngram", "num_speculative_tokens": 5, '
                '"prompt_lookup_max": 4}')),
            source="user_guide/speculative_decoding.md, section 4",
            note="no draft model: n-gram lookup in the prompt"),
)}

# ----------------------------------------------------------------------------------------------- #
# Engine arithmetic                                                                                #
# ----------------------------------------------------------------------------------------------- #


def token_buckets(max_num_batched_tokens: int, min_token_size: int = 16,
                  extra: Iterable[int] = ()) -> list[int]:
    """Token sizes vLLM-TorchTPU precompiles when `compile_sizes` is not set.

    Sizes double from 16 and the last one is exactly `--max-num-batched-tokens`; `extra` plays the
    role of TPU_TOKEN_BUCKET_EXTRA.
    """
    if max_num_batched_tokens < 1:
        raise ValueError("max_num_batched_tokens must be positive")
    sizes, n = [], min_token_size
    while n < max_num_batched_tokens:
        sizes.append(n)
        n *= 2
    sizes.append(max_num_batched_tokens)
    return sorted(set(sizes) | {e for e in extra if 0 < e <= max_num_batched_tokens})


def padded_len(buckets: Sequence[int], n: int) -> int:
    """The compiled size a step of `n` scheduled tokens runs at: the first bucket >= n."""
    for b in sorted(buckets):
        if b >= n:
            return b
    raise ValueError(f"{n} tokens exceed the largest compiled size {max(buckets)}")


def padding_fraction(buckets: Sequence[int], n: int) -> float:
    """Share of the step's MXU work spent on padding tokens."""
    p = padded_len(buckets, n)
    return (p - n) / p


def kv_bytes_per_token(layers: int, kv_heads_per_device: int, head_dim: int,
                       bytes_per_el: int = 2) -> int:
    """Chapter 17's KV formula for one token on one device: 2 (K and V) x L x K x H x bytes."""
    return 2 * layers * kv_heads_per_device * head_dim * bytes_per_el


def kv_capacity(hbm_gb_per_device: float, gpu_memory_utilization: float,
                weight_gb_per_device: float, kv_bytes_per_token_per_device: int,
                max_model_len: int, overhead_gb: float = 0.0) -> int:
    """Full-length sequences whose KV cache fits on one device.

    The engine reserves `gpu_memory_utilization` of HBM, loads the weights, sets aside working
    memory (`overhead_gb`, buffers reserved before the KV cache is sized) and gives the rest to
    the KV cache. 0 means one `--max-model-len` sequence does not fit. An estimate in the style of
    chapter 17: page rounding and compiled programs resident in HBM are not counted.
    """
    free = hbm_gb_per_device * GB * gpu_memory_utilization - (weight_gb_per_device + overhead_gb) * GB
    per_seq = kv_bytes_per_token_per_device * max_model_len
    return max(0, int(free // per_seq))


# ----------------------------------------------------------------------------------------------- #
# Validation and building                                                                          #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class Launch:
    profile: str
    model: str
    slice: str
    args: Args
    env: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]

    def arg(self, flag: str) -> str | None:
        for f, v in self.args:
            if f == flag:
                return v if v is not None else ""
        return None

    def has(self, flag: str) -> bool:
        return any(f == flag for f, _ in self.args)

    def command(self) -> list[str]:
        out = ["vllm", "serve", self.model]
        for f, v in self.args:
            out.append(f)
            if v is not None:
                out.append(v)
        return out

    def to_shell(self) -> str:
        lines = [f"export {k}={shlex.quote(v)}" for k, v in self.env]
        parts = [f"vllm serve {self.model}"]
        parts += [f if v is None else f"{f} {shlex.quote(v)}" for f, v in self.args]
        lines.append(" \\\n  ".join(parts))
        return "\n".join(lines)

    def parallel_devices(self) -> int:
        """DP x TP x PP x PCP: the logical devices one engine group consumes (parallelism guide)."""
        n = 1
        for f in ("--data-parallel-size", "--tensor-parallel-size", "--pipeline-parallel-size",
                  "--prefill-context-parallel-size"):
            n *= int(self.arg(f) or 1)
        return n

    def compiled_token_sizes(self) -> list[int]:
        """compile_sizes if set, else the doubling ladder up to --max-num-batched-tokens, else []."""
        cc = self.arg("--compilation-config")
        if cc:
            sizes = json.loads(cc).get("compile_sizes")
            if sizes:
                return sorted(int(s) for s in sizes)
        budget = self.arg("--max-num-batched-tokens")
        if not budget:
            return []        # the engine picks the budget; the ladder is not visible from the command
        extra = [int(x) for x in dict(self.env).get("TPU_TOKEN_BUCKET_EXTRA", "").split(",") if x.strip()]
        return token_buckets(int(budget), extra=extra)


def validate(model: str, slice_name: str, args: Args,
             env: Sequence[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors are things the sources rule out; warnings are advice."""
    errors: list[str] = []
    warnings: list[str] = []
    if slice_name not in SLICES:
        return [f"unknown slice {slice_name!r}; known: {', '.join(SLICES)}"], []
    sl = SLICES[slice_name]
    seen: dict[str, str | None] = {}
    for flag, value in args:
        kind = FLAGS.get(flag)
        if kind is None:
            errors.append(f"{flag} is not documented in the vLLM-TorchTPU sources this builder uses")
            continue
        if flag in seen:
            errors.append(f"{flag} given twice")
        seen[flag] = value
        if kind == "bool":
            if value is not None:
                errors.append(f"{flag} takes no value")
            continue
        if value is None:
            errors.append(f"{flag} needs a value")
            continue
        try:
            if kind == "int" and int(value) < 1:
                errors.append(f"{flag} must be a positive integer")
            elif kind == "float":
                float(value)
            elif kind == "json":
                json.loads(value)
        except ValueError:
            errors.append(f"{flag} {value!r} is not a valid {kind}")
    if errors:
        return errors, warnings

    def val(flag: str) -> str | None:
        return seen.get(flag)

    # Devices: DP * TP * PP * PCP logical devices per engine group (parallelism guide).
    devices = 1
    for f in ("--data-parallel-size", "--tensor-parallel-size", "--pipeline-parallel-size",
              "--prefill-context-parallel-size"):
        devices *= int(val(f) or 1)
    if devices > sl.devices:
        errors.append(f"DP x TP x PP x PCP = {devices} devices, {slice_name} has {sl.devices}")

    if (u := val("--gpu-memory-utilization")) is not None and not 0 < float(u) <= 1:
        errors.append("--gpu-memory-utilization is a fraction of HBM in (0, 1]")
    if (d := val("--kv-cache-dtype")) is not None and d not in KV_CACHE_DTYPES:
        errors.append(f"--kv-cache-dtype {d!r}: the sources use {', '.join(KV_CACHE_DTYPES)}; omit it for bf16")
    if (q := val("--quantization")) is not None and q not in QUANTIZATION_METHODS:
        errors.append(f"--quantization {q!r} is not one of {', '.join(QUANTIZATION_METHODS)}")
    if (b := val("--attention-backend")) is not None and b not in ATTENTION_BACKENDS:
        errors.append(f"--attention-backend {b!r}: the recipes pass CUSTOM")
    if "--enable-prefix-caching" in seen and "--no-enable-prefix-caching" in seen:
        errors.append("--enable-prefix-caching and --no-enable-prefix-caching contradict each other")

    budget = val("--max-num-batched-tokens")
    if (cc := val("--compilation-config")) is not None:
        sizes = json.loads(cc).get("compile_sizes")
        if sizes and budget and max(int(s) for s in sizes) < int(budget):
            errors.append(f"--max-num-batched-tokens {budget} exceeds the largest compile_sizes entry "
                          f"{max(sizes)}: a full step would have no compiled program")

    if (spec := val("--speculative-config")) is not None:
        cfg = json.loads(spec)
        method = cfg.get("method")
        k = cfg.get("num_speculative_tokens")
        if method not in SPEC_METHODS:
            errors.append(f"speculative method {method!r} is not one of {', '.join(SPEC_METHODS)}")
        if not isinstance(k, int) or k < 1:
            errors.append("speculative config needs num_speculative_tokens >= 1")
        if method in SPEC_NEEDS_DRAFT and not cfg.get("model"):
            errors.append(f"method {method!r} needs a draft checkpoint in \"model\"")
        if method == "dflash" and isinstance(k, int) and k > DFLASH_MAX_K:
            errors.append(f"DFlash proposes up to {DFLASH_MAX_K} tokens per draft pass")

    envd = dict(env)
    for k in envd:
        if k not in ENV_VARS:
            errors.append(f"environment variable {k} is not one this builder documents")
    on = lambda k: envd.get(k, "0").lower() in _TRUE  # noqa: E731
    if on("TPU_PRECOMPILE_PEER_REPLAY") and not on("TPU_PARALLEL_PRECOMPILE"):
        errors.append("TPU_PRECOMPILE_PEER_REPLAY works with TPU_PARALLEL_PRECOMPILE=1")
    if on("TPU_PRECOMPILE_PEER_REPLAY") and on("VLLM_DISABLE_COMPILE_CACHE"):
        errors.append("TPU_PRECOMPILE_PEER_REPLAY needs vLLM's compile cache; startup fails with "
                      "VLLM_DISABLE_COMPILE_CACHE=1")

    if sl.generation == "v6e" and val("--kv-cache-dtype") not in KV_CACHE_DTYPES:
        warnings.append("v6e recipes: always pass --kv-cache-dtype fp8 on 32 GB chips to double KV "
                        "blocks and avoid preemption")
    if budget is None:
        warnings.append("no --max-num-batched-tokens: the engine picks the per-step token budget")
    return errors, warnings


def build(name: str, *, slice_name: str | None = None,
          overrides: Sequence[tuple[str, str | None | bool]] = (),
          env: Sequence[tuple[str, str]] = (), cache_root: str | None = None,
          ci: bool = False) -> Launch:
    """Build a profile, apply overrides, validate, and return the launch (or raise ProfileError).

    overrides: (flag, value) pairs. A string sets or replaces the flag's value, None adds a flag
    without a value, False removes the flag.
    cache_root: sets the three cache roots of the compilation cache guide under one directory.
    ci: sets VLLM_XLA_CHECK_RECOMPILATION=1, which the guide recommends for CI and test pipelines.
    """
    if name not in PROFILES:
        raise ProfileError(f"unknown profile {name!r}; known: {', '.join(PROFILES)}")
    p = PROFILES[name]
    args = list(p.args)
    for flag, value in overrides:
        idx = next((i for i, (f, _) in enumerate(args) if f == flag), None)
        if value is False:
            if idx is not None:
                args.pop(idx)
            continue
        entry = (flag, None if value is None or value is True else str(value))
        if idx is None:
            args.append(entry)
        else:
            args[idx] = entry
    envd = dict(p.env)
    if cache_root:
        root = cache_root.rstrip("/")
        envd.update({"VLLM_XLA_CACHE_PATH": f"{root}/xla",
                     "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": f"{root}/torch_tpu",
                     "VLLM_CACHE_ROOT": f"{root}/vllm"})
    if ci:
        envd["VLLM_XLA_CHECK_RECOMPILATION"] = "1"
    envd.update(dict(env))
    sl = slice_name or p.slice
    errors, warnings = validate(p.model, sl, tuple(args), tuple(envd.items()))
    if errors:
        raise ProfileError(f"{name}: " + "; ".join(errors))
    return Launch(name, p.model, sl, tuple(args), tuple(envd.items()), tuple(warnings))


def bench_command(model: str, *, input_len: int, output_len: int, num_prompts: int,
                  max_concurrency: int, host: str = "localhost", port: int = 8000,
                  range_ratio: float = 0.8, seed: int = 42,
                  result_filename: str | None = None) -> list[str]:
    """`vllm bench serve` exactly as the benchmarking guide's standalone client recipe runs it."""
    name = result_filename or f"isl{input_len}_osl{output_len}_c{max_concurrency}.json"
    return ["vllm", "bench", "serve", "--backend", "vllm", "--model", model, "--host", host,
            "--port", str(port), "--dataset-name", "random", "--random-input-len", str(input_len),
            "--random-output-len", str(output_len), "--random-range-ratio", str(range_ratio),
            "--num-prompts", str(num_prompts), "--max-concurrency", str(max_concurrency),
            "--request-rate", "inf", "--ignore-eos", "--save-result",
            "--result-filename", name, "--seed", str(seed)]


def shell_join(cmd: Sequence[str]) -> str:
    out, i = [shlex.quote(cmd[0])], 1
    while i < len(cmd):
        tok = cmd[i]
        if tok.startswith("--") and i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
            out.append(f"{tok} {shlex.quote(cmd[i + 1])}")
            i += 2
        else:
            out.append(shlex.quote(tok))
            i += 1
    head = " ".join(out[:3]) if cmd[:3] == ["vllm", "bench", "serve"] else out[0]
    rest = out[3:] if cmd[:3] == ["vllm", "bench", "serve"] else out[1:]
    return " \\\n  ".join([head, *rest])


# ----------------------------------------------------------------------------------------------- #
# CLI                                                                                              #
# ----------------------------------------------------------------------------------------------- #


def _parse_set(items: Sequence[str]) -> list[tuple[str, str | None | bool]]:
    out: list[tuple[str, str | None | bool]] = []
    for it in items:
        if it.startswith("!"):
            out.append((it[1:], False))
        elif "=" in it:
            f, v = it.split("=", 1)
            out.append((f, v))
        else:
            out.append((it, None))
    return out


def cpu_smoke() -> int:
    print(f"{'profile':30} {'slice':7} {'devices':>7}  token buckets compiled")
    for name in PROFILES:
        launch = build(name)
        sizes = launch.compiled_token_sizes()
        ladder = ", ".join(map(str, sizes if len(sizes) <= 6 else [*sizes[:3], "...", *sizes[-2:]]))
        shown = f"{len(sizes):2d}: [{ladder}]" if sizes else " -: engine default budget"
        print(f"{name:30} {launch.slice:7} {launch.parallel_devices():>7}  {shown}")
        for w in launch.warnings:
            print(f"{'':30}   warning: {w}")
    print()
    guard = build("v7x-8-qwen3-coder-30b-guard", cache_root="/mnt/cache", ci=True)
    print("CI variant of the PR guard config, with persistent caches:")
    print(guard.to_shell())
    print()
    b = token_buckets(8192)
    print(f"--max-num-batched-tokens 8192: a 4,097-token step runs the {padded_len(b, 4097)} program "
          f"({padding_fraction(b, 4097):.0%} padding)")
    print()
    print("Rejected on purpose:")
    for label, kw in (("TP=8 on v6e-4", dict(name="v6e-8-llama3.3-70b", slice_name="v6e-4")),
                      ("EAGLE-3 without a draft checkpoint",
                       dict(name="spec-eagle3-qwen3-32b",
                            overrides=[("--speculative-config", '{"method": "eagle3", "num_speculative_tokens": 3}')])),
                      ("an undocumented flag", dict(name="quickstart-tp1", overrides=[("--enforce-eager", None)]))):
        try:
            build(**kw)
            print(f"  {label}: NOT rejected")
            return 1
        except ProfileError as e:
            print(f"  {label}: {e}")
    print()
    print("Benchmark client for the guard config (benchmarking guide recipe):")
    print(shell_join(bench_command(guard.model, input_len=1024, output_len=1024, num_prompts=320,
                                   max_concurrency=64)))
    print("cpu-smoke: OK")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="validate every profile; no TPU needed")
    ap.add_argument("--list", action="store_true", help="list the profiles and their sources")
    ap.add_argument("--profile", help="print the shell command for one profile")
    ap.add_argument("--launch", help="exec `vllm serve` for one profile (TPU VM with vllm-torchtpu)")
    ap.add_argument("--bench", help="print the `vllm bench serve` command for one profile's model")
    ap.add_argument("--slice", help="override the profile's slice")
    ap.add_argument("--set", action="append", default=[], metavar="FLAG[=VALUE]",
                    help="add or replace a flag, written --set=--flag=value; --set=!--flag removes it")
    ap.add_argument("--cache-root", help="put the three compilation cache roots under this directory")
    ap.add_argument("--ci", action="store_true", help="set VLLM_XLA_CHECK_RECOMPILATION=1")
    ap.add_argument("--input-len", type=int, default=1024)
    ap.add_argument("--output-len", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--num-prompts", type=int, default=320)
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        return cpu_smoke()
    if args.list:
        for p in PROFILES.values():
            print(f"{p.name:30} {p.slice:7} {p.model}\n{'':30} {p.note} ({p.source})")
        return 0
    name = args.profile or args.launch or args.bench
    if not name:
        ap.print_help()
        return 2
    try:
        launch = build(name, slice_name=args.slice, overrides=_parse_set(args.set),
                       cache_root=args.cache_root, ci=args.ci)
    except ProfileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for w in launch.warnings:
        print(f"# warning: {w}")
    if args.bench:
        print(shell_join(bench_command(launch.model, input_len=args.input_len,
                                       output_len=args.output_len, num_prompts=args.num_prompts,
                                       max_concurrency=args.concurrency)))
        return 0
    if args.profile:
        print(launch.to_shell())
        return 0
    if shutil.which("vllm") is None:
        print("error: `vllm` is not on PATH. --launch needs a Cloud TPU VM with vllm-torchtpu installed "
              "(pip install vllm-torchtpu); use --profile to print the command instead.", file=sys.stderr)
        return 2
    os.execvpe("vllm", launch.command(), {**os.environ, **dict(launch.env)})
    return 0  # not reached


if __name__ == "__main__":
    sys.exit(main())

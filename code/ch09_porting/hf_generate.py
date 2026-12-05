#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face Transformers on TorchTPU: device_map="tpu", static-cache generation, MoE kernels.

Written against transformers 5.16.1, the version TorchTPU pins:

  load_causal_lm()                  AutoModelForCausalLM.from_pretrained(..., device_map="tpu")
                                    (https://huggingface.co/blog/hf-torchtpu). Needs
                                    `accelerate` for device_map.
  generate_static()                 generate(..., cache_implementation="static"): a StaticCache, and
                                    on a "tpu" device generate() compiles the decode step itself
                                    (backend "tpu", dynamic=False); prefill stays eager.
  count_decode_compilations()       eager prefill + a compiled one-token decode step, with a
                                    StaticCache or a DynamicCache; counts Dynamo graphs.
  greedy_logits_parity()            one forward on two copies of a model (CPU reference and the
                                    port): max |logit diff| and top-1 agreement.
  register_reference_experts()      registers a pure-PyTorch twin of the Hub kernel's experts_forward
                                    in ALL_EXPERTS_FUNCTIONS (CPU-testable registration path).
  register_hub_ragged_dot_experts() the Kernels Hub recipe: get_kernel("tengomucho/ragged-dot-tpu",
                                    version=1, trust_remote_code=[repo]); TPU only.

Usage:
  python code/ch09_porting/hf_generate.py --cpu-smoke
      Any machine. With `transformers` installed: a tiny random Llama (no download) generates with a
      DynamicCache and a StaticCache (same tokens), then the compile counts for static, dynamic and
      dynamic=None decode, then a tiny Qwen3-MoE runs with the reference experts registered by name.
      Without transformers it says so and exits 0.
  python code/ch09_porting/hf_generate.py --model Qwen/Qwen3.5-9B
      TPU VM: load with device_map="tpu", generate twice with a static cache, print both times.
  python code/ch09_porting/hf_generate.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 --hub-moe-kernel
      TPU VM: register the Kernels Hub ragged-dot kernel first, load with
      experts_implementation="tokamax_ragged_dot".

On a TPU VM: pip install torch-tpu "transformers>=5.16.1" accelerate kernels
    --extra-index-url https://download.pytorch.org/whl/cpu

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
from moe_tp import ragged_dot_reference  # noqa: E402
from port_model import CompileCounter, pick_device, synchronize, tpu_available  # noqa: E402

HUB_KERNEL_REPO = "tengomucho/ragged-dot-tpu"
HUB_EXPERTS_NAME = "tokamax_ragged_dot"
REFERENCE_EXPERTS_NAME = "book_ragged_dot_reference"


def have(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _require(name: str) -> None:
    if not have(name):
        raise ImportError(f"`{name}` is not installed. On a TPU VM: pip install torch-tpu {name}"
                          " --extra-index-url https://download.pytorch.org/whl/cpu")


def load_causal_lm(model_id: str, *, dtype: torch.dtype = torch.bfloat16, device_map: str | None = None,
                   experts_implementation: str | None = None, load_tokenizer: bool = True,
                   **kwargs: Any) -> tuple[nn.Module, Any]:
    """from_pretrained straight onto the TPU: device_map="tpu" ("cpu" when no TPU is present)."""
    _require("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs.update(dtype=dtype, device_map=device_map or ("tpu" if tpu_available() else "cpu"))
    if experts_implementation is not None:
        kwargs["experts_implementation"] = experts_implementation
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    tok = AutoTokenizer.from_pretrained(model_id) if load_tokenizer else None
    return model, tok


@torch.no_grad()
def generate_static(model: nn.Module, input_ids: torch.Tensor, max_new_tokens: int = 32,
                    attention_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
    """Greedy generate() with cache_implementation="static"."""
    kw = dict(do_sample=False, cache_implementation="static")
    kw.update(kwargs)
    if attention_mask is not None:
        kw["attention_mask"] = attention_mask
    return model.generate(input_ids, max_new_tokens=max_new_tokens, **kw)


def count_decode_compilations(model: nn.Module, input_ids: torch.Tensor, decode_steps: int = 12,
                              cache: str = "static", dynamic: bool | None = False) -> dict[str, Any]:
    """Eager prefill, then `decode_steps - 1` calls of a compiled one-token decode step.

    StaticCache: fixed (B, H_kv, max_cache_len, D) buffers and a fixed (B, max_cache_len) mask, so
    one graph. DynamicCache: keys and values grow by torch.cat and the mask grows with them, so
    one graph per step under dynamic=False, or two under dynamic=None (static, then a dynamic
    length). Position tensors are preallocated and contiguous: a view passed into a compiled
    function costs a copy on a TPU.
    """
    _require("transformers")
    from transformers.cache_utils import DynamicCache, StaticCache

    if cache not in ("static", "dynamic"):
        raise ValueError("cache must be 'static' or 'dynamic'")
    device = input_ids.device
    batch, prompt_len = input_ids.shape
    total = prompt_len + decode_steps
    torch._dynamo.reset()
    counter = CompileCounter("tpu" if device.type == "tpu" else "eager")
    kv = (StaticCache(config=model.config, max_cache_len=total) if cache == "static"
          else DynamicCache(config=model.config))
    with torch.no_grad():
        token = model(input_ids=input_ids, past_key_values=kv, use_cache=True).logits[:, -1:].argmax(-1)

    def decode_step(tok, cache_position, attention_mask):
        return model(input_ids=tok, past_key_values=kv, cache_position=cache_position,
                     position_ids=cache_position[None].expand(tok.shape[0], -1),
                     attention_mask=attention_mask, use_cache=True).logits

    step = torch.compile(decode_step, backend=counter, dynamic=dynamic)
    positions = [torch.tensor([p], device=device) for p in range(prompt_len, total)]
    full_mask = torch.ones(batch, total, dtype=torch.long, device=device)
    tokens = [token]
    with torch.no_grad(), torch._dynamo.config.patch(recompile_limit=max(64, decode_steps)):
        for i in range(decode_steps - 1):
            mask = full_mask if cache == "static" else full_mask[:, :prompt_len + i + 1]
            token = step(token, positions[i], mask)[:, -1:].argmax(-1)
            tokens.append(token)
    synchronize(device)
    return {"cache": cache, "dynamic": dynamic, "decode_calls": decode_steps - 1,
            "compilations": counter.count, "sequence": torch.cat([input_ids] + tokens, dim=1)}


@torch.no_grad()
def greedy_logits_parity(reference: nn.Module, port: nn.Module, input_ids: torch.Tensor) -> dict[str, float]:
    """One forward on each model (reference on its device, port on its device); compares the logits.

    Compare like with like: both bf16, or both float32 with the port under Precision.HIGHEST.
    Top-1 agreement is the number that matters for greedy decoding; a few disagreements where the
    top two logits are within rounding of each other are expected in bf16.
    """
    ref_dev = next(reference.parameters()).device
    port_dev = next(port.parameters()).device
    a = reference(input_ids=input_ids.to(ref_dev)).logits.float().cpu()
    b = port(input_ids=input_ids.to(port_dev)).logits.float().cpu()
    return {"max_abs_logit_diff": (a - b).abs().max().item(),
            "top1_agreement": (a.argmax(-1) == b.argmax(-1)).float().mean().item()}


def reference_experts_forward(self: nn.Module, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                              top_k_weights: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch twin of the Hub kernel's experts_forward: sort token-expert pairs by expert,
    group sizes, grouped matmul for gate+up, activation in float32, grouped matmul for down,
    routing weights, inverse-permutation gather, float32 sum over top-k. Gated, bias-free,
    [E, N, K] experts only (Qwen3-MoE layout)."""
    if getattr(self, "has_bias", False) or getattr(self, "is_transposed", False):
        raise NotImplementedError("reference supports gated, bias-free [E, N, K] experts")
    top_k = top_k_index.shape[-1]
    num_experts = self.gate_up_proj.shape[0]
    expert_ids = top_k_index.reshape(-1)
    perm = torch.argsort(expert_ids, stable=True)
    expert_ids = expert_ids[perm]
    group_sizes = (expert_ids[:, None] == torch.arange(num_experts, device=expert_ids.device)).sum(0)
    token_ids = perm // top_k
    gate, up = ragged_dot_reference(hidden_states[token_ids], self.gate_up_proj, group_sizes).chunk(2, dim=-1)
    act = self.act_fn(gate.float()).to(gate.dtype) * up
    out = ragged_dot_reference(act, self.down_proj, group_sizes)
    out = out * top_k_weights.reshape(-1)[perm][:, None].to(out.dtype)
    out = out[torch.argsort(perm)].float()
    return out.view(hidden_states.shape[0], top_k, -1).sum(dim=1).to(hidden_states.dtype)


def register_reference_experts(name: str = REFERENCE_EXPERTS_NAME) -> str:
    _require("transformers")
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    ALL_EXPERTS_FUNCTIONS.register(name, reference_experts_forward)
    return name


def register_hub_ragged_dot_experts(repo_id: str = HUB_KERNEL_REPO, version: int = 1,
                                    name: str = HUB_EXPERTS_NAME) -> str:
    """The Kernels Hub recipe (https://huggingface.co/blog/hf-torchtpu). The kernel imports
    torch_tpu, jax and tokamax, so it loads only on a TPU VM; this refuses to run elsewhere."""
    if not tpu_available():
        raise RuntimeError(f"{repo_id} is a TPU kernel; run on a TPU VM, or use"
                           " register_reference_experts() on the CPU")
    _require("kernels")
    _require("transformers")
    from kernels import get_kernel
    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    kernel = get_kernel(repo_id, version=version, trust_remote_code=[repo_id])
    ALL_EXPERTS_FUNCTIONS.register(name, kernel.experts_forward)
    return name


def tiny_llama(seed: int = 0) -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return LlamaForCausalLM(cfg).eval()


def tiny_qwen3_moe(seed: int = 0) -> nn.Module:
    """A randomly initialised 2-layer Qwen3-MoE (8 experts, top-2); no download."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    cfg = Qwen3MoeConfig(vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_experts=8,
                         num_experts_per_tok=2, max_position_embeddings=128, decoder_sparse_step=1,
                         mlp_only_layers=[])
    torch.manual_seed(seed)
    model = Qwen3MoeForCausalLM(cfg).eval()
    for p in model.parameters():
        if p.dim() == 3:          # stacked expert weights are allocated uninitialised
            torch.nn.init.normal_(p, std=0.05)
    return model


def cpu_smoke() -> int:
    if not have("transformers"):
        print("transformers is not installed: nothing to check on this machine.\n"
              "Install it (pip install 'transformers>=5.16.1' accelerate) to run the CPU checks.\n"
              "cpu-smoke: SKIPPED")
        return 0
    ok = True
    model = tiny_llama()
    ids = torch.randint(0, 128, (1, 8), generator=torch.Generator().manual_seed(0))
    dyn = model.generate(ids, max_new_tokens=12, do_sample=False)
    sta = generate_static(model, ids, max_new_tokens=12)
    same = torch.equal(dyn, sta)
    print(f"generate(): StaticCache tokens == DynamicCache tokens: {same}")
    ok &= same
    expected = {("static", False): 1, ("dynamic", False): 11, ("dynamic", None): 2}
    for (cache, flag), want in expected.items():
        r = count_decode_compilations(model, ids, decode_steps=12, cache=cache, dynamic=flag)
        print(f"{cache:7s} cache, dynamic={str(flag):5s}: {r['decode_calls']} decode calls ->"
              f" {r['compilations']} compilation(s)  (expected {want})")
        ok &= r["compilations"] == want and torch.equal(r["sequence"], dyn)
    par = greedy_logits_parity(model, tiny_llama(), ids)
    print(f"logits parity, two copies of the same weights: max|diff| {par['max_abs_logit_diff']:.1e},"
          f" top-1 agreement {par['top1_agreement']:.2f}")
    ok &= par["top1_agreement"] == 1.0
    try:
        from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS  # noqa: F401
        name = register_reference_experts()
        moe_ids = torch.randint(0, 128, (2, 6), generator=torch.Generator().manual_seed(1))
        moe = tiny_qwen3_moe()
        logits = {}
        for impl in ("eager", name):
            moe.set_experts_implementation(impl)
            with torch.no_grad():
                logits[impl] = moe(input_ids=moe_ids).logits
        d = (logits["eager"] - logits[name]).abs().max().item()
        print(f"tiny Qwen3-MoE, experts '{name}' vs 'eager': max|logit diff| {d:.1e}")
        ok &= d < 1e-4
    except ImportError as e:
        print(f"MoE check skipped: {e}")
    print("\ncpu-smoke: OK" if ok else "\ncpu-smoke: FAILED")
    return 0 if ok else 1


def tpu_generate(model_id: str, hub_moe_kernel: bool, max_new_tokens: int, prompt: str) -> int:
    if not tpu_available():
        print("No TPU found: --model needs a TPU VM with TorchTPU. Use --cpu-smoke here.")
        return 1
    impl = register_hub_ragged_dot_experts() if hub_moe_kernel else None
    model, tok = load_causal_lm(model_id, experts_implementation=impl)
    device = pick_device()
    print(f"loaded {model_id} on {model.device} (experts_implementation={impl})")
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = None
    for label in ("first call (compiles the decode step)", "second call (reuses it)"):
        t0 = time.perf_counter()
        out = generate_static(model, inputs["input_ids"], max_new_tokens=max_new_tokens,
                              attention_mask=inputs["attention_mask"])
        synchronize(device)
        print(f"{label}: {time.perf_counter() - t0:.2f} s")
    print(tok.decode(out[0], skip_special_tokens=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--model", default=None, help="Hub model id to load with device_map='tpu' (TPU only)")
    ap.add_argument("--hub-moe-kernel", action="store_true",
                    help="register tengomucho/ragged-dot-tpu and use it as experts_implementation")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--prompt", default="The future of AI is")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    if args.model:
        return tpu_generate(args.model, args.hub_moe_kernel, args.max_new_tokens, args.prompt)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

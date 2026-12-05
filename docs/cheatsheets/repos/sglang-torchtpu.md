---
title: "sglang-torchtpu"
---

# sglang-torchtpu

**What it is.** SGLang on Cloud TPU through TorchTPU. The repository holds two things: a fork of the SGLang engine in `python/` (its scheduler, RadixAttention prefix cache and API server, synced with upstream), and the out-of-tree plugin `sglang_tpu/`, which supplies the TPU platform, attention backends, KV cache pools, MoE kernels, megakernels and the graph runner. Development and testing focus on TPU7x (Ironwood), and every recipe targets a `tpu7x` host. SGLang-JAX, which the `hardware-platforms/tpu` page of the SGLang documentation describes, is a separate JAX engine; its commands do not apply here. Upstream: <https://github.com/sgl-project/sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco>. The book teaches it in [chapter 19](../../book/part5/ch19-sglang-torchtpu.md) and the [SGLang quickstart](../../guides/serving/sglang-quickstart.md).

## Layout

| Path | What lives there |
| :- | :- |
| [`sglang_tpu/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu?utm_campaign=deveco_gdemembers&utm_source=deveco) | The plugin, where all new TPU code goes: `platform.py` (`TpuOOTPlatform`), `tpu_platform.py` (`TpuSRTPlatform`), `envs.py`, `patches.py`, `kv_pool.py`, `allocator_tpu.py` |
| [`sglang_tpu/graph_runner/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/graph_runner?utm_campaign=deveco_gdemembers&utm_source=deveco), [`compilation/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/compilation?utm_campaign=deveco_gdemembers&utm_source=deveco) | `TpuGraphRunner` (precompiles the token and batch ladders), compile policies, the recompilation checker |
| `sglang_tpu/attention_pallas_*.py`, [`sglang_tpu/attention/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/attention?utm_campaign=deveco_gdemembers&utm_source=deveco), [`kernels/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/kernels?utm_campaign=deveco_gdemembers&utm_source=deveco) | Attention backends (RPA v3, batched RPA, MLA, sparse MLA, GDN, KDA) and Pallas kernels |
| [`sglang_tpu/moe/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/moe?utm_campaign=deveco_gdemembers&utm_source=deveco), `k3_megakernel/`, `glm_flash_megakernel/`, `muse_megakernel/` | MoE kernels (`moe/pallas/gmm_v2.py` and fused variants); whole-decoder megakernels |
| [`sglang_tpu/disaggregation/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/disaggregation?utm_campaign=deveco_gdemembers&utm_source=deveco) | Prefill and decode transfer: `raiden/` (TPU Sync DMA) and `tpu/` (host ZMQ push) |
| [`sglang_tpu/hooks/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/hooks?utm_campaign=deveco_gdemembers&utm_source=deveco) | `HookRegistry` hooks carried until an upstream seam merges |
| [`python/sglang/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/python/sglang?utm_campaign=deveco_gdemembers&utm_source=deveco) | The engine fork: `srt/server_args.py`, `srt/managers/` (scheduler), `srt/mem_cache/`, `srt/plugins/hook_registry.py`, `srt/models/` |
| [`benchmark/tpu/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/benchmark/tpu?utm_campaign=deveco_gdemembers&utm_source=deveco) | `launch_server.py` and the serving recipes in `recipe/configs/<model>/` |
| [`sgl-model-gateway/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sgl-model-gateway?utm_campaign=deveco_gdemembers&utm_source=deveco), [`rust/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/rust?utm_campaign=deveco_gdemembers&utm_source=deveco) | Rust router and gateway; Rust server components |
| [`tools/plugin/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/tools/plugin?utm_campaign=deveco_gdemembers&utm_source=deveco) | The migration ratchet: `check_tpu_branches.py`, `inventory.py`, `scoreboard.py`, `gate_audit.py` |
| [`test/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/test?utm_campaign=deveco_gdemembers&utm_source=deveco) | `run_suite.py`; TPU tests under `registered/tpu/` (`unit/`, `kernels/`, `e2e/`, nightly accuracy and performance) |
| [`SUPPORT.md`](https://github.com/sgl-project/sglang-torchtpu/blob/main/SUPPORT.md?utm_campaign=deveco_gdemembers&utm_source=deveco), [`SUPPORT_MATRIX.md`](https://github.com/sgl-project/sglang-torchtpu/blob/main/SUPPORT_MATRIX.md?utm_campaign=deveco_gdemembers&utm_source=deveco) | Feature tiers; the matrix generated from registered tests |

## Entry points

| Command, flag or variable | What it does | Source | Taught in |
| :- | :- | :- | :- |
| `pip install --extra-index-url https://download.pytorch.org/whl/cpu -e python/` then `pip install --no-deps -e .` | Source install: the engine fork (after `cp python/pyproject_tpu.toml python/pyproject.toml`), then the plugin | [`README.md`](https://github.com/sgl-project/sglang-torchtpu/blob/main/README.md?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `docker run ... -e SGLANG_PLATFORM=tpu_oot lmsysorg/sglang:v0.1.0-tpu` | Prebuilt image with engine and plugin | [`README.md`](https://github.com/sgl-project/sglang-torchtpu/blob/main/README.md?utm_campaign=deveco_gdemembers&utm_source=deveco) | [quickstart](../../guides/serving/sglang-quickstart.md) |
| `SGLANG_PLATFORM=tpu_oot` or `tpu` (or unset) | Selects `TpuOOTPlatform` through `sglang_tpu:activate`, or the in-tree `TpuSRTPlatform` | [`pyproject.toml`](https://github.com/sgl-project/sglang-torchtpu/blob/main/pyproject.toml?utm_campaign=deveco_gdemembers&utm_source=deveco), [`sglang_tpu/__init__.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/__init__.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md), [Ch 25](../../book/part7/ch25-extending-the-stack.md) |
| `python -m benchmark.tpu.launch_server --config recipe/configs/gpt_oss_20b/server.py` | Starts a server from a recipe (`server_args` and `runtime_env`); the recipe file is `benchmark/tpu/recipe/configs/gpt_oss_20b/server.py`, and `--config` resolves only under `recipe/`; `--dry-run` prints the command | [`benchmark/tpu/launch_server.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/benchmark/tpu/launch_server.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `python -m sglang.launch_server --model-path MODEL --tp-size 8 ...` | The server on port 30000 | [`python/sglang/srt/server_args.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/python/sglang/srt/server_args.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md), [serving flags](../quick/serving-flags.md) |
| `--attention-backend pallas_tpu_rpa_v3` (default) or `pallas_tpu_rpa_batched` | Attention kernel and KV pool; batched RPA needs `--page-size` of at least 256 | [`sglang_tpu/attention_pallas_rpa_v3.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/attention_pallas_rpa_v3.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `--enable-torch-compile`, `--tpu-compile-tokens`, `--tpu-compile-bs`, `--tpu-compile-tracer {dynamo,direct}` | The graph runner and its prefill and decode ladders | [`graph_runner/tpu_graph_runner.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/graph_runner/tpu_graph_runner.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `torch.compiler.set_stance("fail_on_recompile")` after warmup | A shape you did not warm becomes an error | [`sglang_tpu/tpu_platform.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/tpu_platform.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `SGLANG_TPU_CHECK_RECOMPILATION=1`, `SGLANG_TPU_CHECK_RECOMPILATION_SITES=1` | Log programs compiled after warmup, with source lines | [`sglang_tpu/envs.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/envs.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `--attn-dp-size N` | Data-parallel attention within the `--tp-size` group; `--dp-size N --enable-dp-attention` is the deprecated spelling | [`server_args.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/python/sglang/srt/server_args.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static`, `--page-size`, `--chunked-prefill-size`, `--max-running-requests` | KV dtype, HBM share, page, prefill chunk and decode batch | [`server_args.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/python/sglang/srt/server_args.py?utm_campaign=deveco_gdemembers&utm_source=deveco), `tpu_platform.py` defaults | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1`, `SGLANG_TPU_USE_BLOCK_MAJOR_KV=1` | KV pool layouts: tokens on the lane axis; all layers of a page contiguous | [`sglang_tpu/envs.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/envs.py?utm_campaign=deveco_gdemembers&utm_source=deveco), [`kv_pool.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/kv_pool.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `--disable-radix-cache`, `--enable-hierarchical-cache --hicache-io-backend raiden`, `--enable-cache-report`, `--enable-metrics` | Prefix cache off; host KV tier; cached-token counts and Prometheus metrics | `server_args.py` | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md), [agentic guide](../../guides/serving/sglang-agentic-serving.md) |
| `--speculative-algorithm {EAGLE3,NEXTN,DFLASH,DSPARK}` | Speculative decoding on the TPU spec worker (`--speculative-eagle-topk 1`) | `server_args.py` | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `--disaggregation-mode {prefill,decode} --disaggregation-transfer-backend raiden` | Prefill and decode on separate servers over TPU Sync | [`sglang_tpu/disaggregation/raiden/`](https://github.com/sgl-project/sglang-torchtpu/tree/main/sglang_tpu/disaggregation/raiden?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` | Persist compiled buckets across restarts; cold start is per-bucket compilation | [`SUPPORT.md`](https://github.com/sgl-project/sglang-torchtpu/blob/main/SUPPORT.md?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 19](../../book/part5/ch19-sglang-torchtpu.md) |
| `cpu_export_jax_op(name, function, ...)` | The plugin's bridge from a JAX or Pallas kernel to a PyTorch custom op | [`sglang_tpu/pallas_jax_op.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/pallas_jax_op.py?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Ch 12](../../book/part3/ch12-pallas-kernels.md) |

## Extension points

In order of preference, from the contributing guide ([chapter 25](../../book/part7/ch25-extending-the-stack.md)):

1. An existing `SRTPlatform` method or capability flag.
2. A registry filled from `init_backend()` (`register_attention_backend`, `register_oot_forward`, `get_quantization_config`).
3. Subclass and override through a factory.
4. A small upstream seam PR, carried meanwhile as a hook in [`sglang_tpu/hooks/__init__.py`](https://github.com/sgl-project/sglang-torchtpu/blob/main/sglang_tpu/hooks/__init__.py?utm_campaign=deveco_gdemembers&utm_source=deveco) through [`HookRegistry`](https://github.com/sgl-project/sglang-torchtpu/blob/main/python/sglang/srt/plugins/hook_registry.py?utm_campaign=deveco_gdemembers&utm_source=deveco) (`BEFORE`, `AFTER`, `AROUND`, `REPLACE`).

`tools/plugin/check_tpu_branches.py` rejects a change that raises the per-file count of `is_tpu()` branches or `sglang_tpu` imports in core code against `tools/plugin/tpu_debt_baseline.json`.

## Tests

```bash
python3 test/run_suite.py --hw cpu --suite base-a-test-cpu            # CPU unit tests
python3 test/run_suite.py --hw tpu --suite stage-a-test-tpu-unit      # kernel correctness, TPU
python3 test/run_suite.py --hw tpu --suite stage-b-test-tpu-4-v7      # end-to-end PR gate, 4-chip TPU7x host
python3 scripts/ci/tpu/support_matrix.py --strict --check SUPPORT_MATRIX.md
```

Every TPU test file starts with a `register_tpu_ci(...)` marker naming its suite; `SUPPORT_MATRIX.md` is generated from those markers, so a feature counts as supported only when a registered test backs it.

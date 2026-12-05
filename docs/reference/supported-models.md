---
title: "Supported models"
---

# Supported models

What each project in the stack says runs on TPU, with the page that says so and its date. Model support changes faster than anything else in this book, so treat every list as a snapshot and check the upstream page before you plan around it. A model missing from a list is untested there, not necessarily unsupported.

| List | Published in | Date |
| :- | :- | :- |
| [TorchTPU validated architectures](#torchtpu-validated-architectures) | [TorchTPU supported feature set](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md?utm_campaign=deveco_gdemembers&utm_source=deveco) | "As of the initial open-source release" (TorchTPU 0.2.0, October 2026) |
| [vLLM-TorchTPU validated models](#vllm-torchtpu-validated-models) | vLLM-TorchTPU [Supported Models & Features](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/?utm_campaign=deveco_gdemembers&utm_source=deveco) (`latest`) | No date on the page; the roadmap beside it was last updated October 19, 2026 |
| [SGLang-TorchTPU launch models](#sglang-torchtpu-launch-models) | [LMSYS launch post](https://www.lmsys.org/blog/2026-10-20-sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco) | October 20, 2026 |
| [TorchTitan TPU lane recipes](#torchtitan-tpu-lane-recipes) | [`torchtitan/experiments/tpu`](https://github.com/google-pytorch/torchtitan/tree/main/torchtitan/experiments/tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco) in the TorchTitan repository | Repository snapshot as of December 1, 2026 |
| [llm-d TPU guides](#llm-d-tpu-guides) | llm-d [Google Cloud TPU](https://llm-d.ai/docs/infrastructure/providers/gke/tpu?utm_campaign=deveco_gdemembers&utm_source=deveco) provider page | llm-d 1.0 documentation |
| [TorchTPU case studies](#torchtpu-case-studies) | TorchTPU case studies in [`docs/`](https://github.com/google-pytorch/torch_tpu/tree/main/docs?utm_campaign=deveco_gdemembers&utm_source=deveco) | TorchTPU 0.2.0 documentation |

## TorchTPU validated architectures

From TorchTPU's feature set. "Validated" means continuous end-to-end testing, CI coverage and benchmarks; "Experimental" means functional but subject to change.

| Kind | Validated | Experimental |
| :- | :- | :- |
| Transformers (dense and MoE) | Qwen, Llama, Muse Glimmer, Gemma | GLM, Kimi, DeepSeek, GPT OSS, "many more (hill climb)" |
| Diffusion | WAN, FLUX | |
| Other | CNN | Mamba, LSTM/GRU, DLRM |

Ecosystem integrations listed as validated: Hugging Face, Ray, vLLM and SGLang, TorchTitan, TorchRec. Hugging Face models are covered in [chapter 9](../book/part2/ch09-porting-models.md).

## vLLM-TorchTPU validated models

Validation levels: **CI** runs on every pull request on TPU v7x; **Nightly** in the nightly pipeline; **Tests** in unit, kernel or component tests only; **Example** has a script, config or recipe that is not scheduled. vLLM-TorchTPU's [Cloud TPU Setup](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/getting_started/tpu_setup/?utm_campaign=deveco_gdemembers&utm_source=deveco) guide recommends TPU v7x, tested in CI on every pull request, lists v6e as supported without CI, and lists v5e, v5p and v4 as experimental; [Introducing vLLM TorchTPU](https://vllm.ai/blog/2026-10-20-vllm-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco) groups v6e with the experimental generations. [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) covers serving these.

| Family | Checkpoints (level) | TPU-specific support |
| :- | :- | :- |
| Qwen3.5 (hybrid GDN plus full attention, MoE, MTP heads) | `Qwen/Qwen3.5-397B-A17B-FP8` (Nightly), `Qwen/Qwen3.5-35B-A3B-FP8` (CI), `Qwen/Qwen3.5-4B` (CI, MTP tests) | Gated DeltaNet Pallas kernels; unified KV block pool; native MTP drafting |
| Qwen4Exp (hybrid GDN, sparse MoE) | `Qwen/Qwen3.8-Flash-Next-FP8` (Tests) | Native TPU text model with hyper-connection residuals and n-gram PLE |
| Kimi-Linear (hybrid KDA plus MLA) | `Kimi-Linear-48B` (Tests) | Kimi Delta Attention kernels with pooled state |
| Qwen3 and Qwen3-Coder (dense and MoE) | `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8` (Nightly); `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8`, `nvidia/Qwen3-30B-A3B-NVFP4`, `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-4B` (CI); `nvidia/Qwen3-Coder-480B-A35B-Instruct-NVFP4` (Example) | Reference dense and MoE path: Ragged Paged Attention v3, fused EP MoE, FP8 and NVFP4 |
| DeepSeek-V2 and V4 (MLA, sparse attention, MoE) | `deepseek-ai/DeepSeek-V4-Pro-0813`, `deepseek-ai/DeepSeek-V4-Flash` (Nightly); `deepseek-ai/DeepSeek-V2` (CI) | Sparse MLA with SparseCore top-k; `deepseek_v4_fp8` FP8 plus W4A8 MoE; DSpark drafting |
| Kimi-K2.6 and K3 (MLA; K3 adds KDA and MoonViT) | `moonshotai/Kimi-K3` (CI, expert-pruned variant); `moonshotai/Kimi-K2.6` (Nightly) | Dedicated Kimi-K3 implementation; W4A16 Kimi-K2.6; DSpark drafting |
| GLM-5.2 (MLA, MoE) | `zai-org/GLM-5.2-FP8`, `nvidia/GLM-5.2-NVFP4` (Nightly) | Calibrated MLA kernel dispatch; NVFP4 MoE with host KV offload |
| Gemma 4 (dense 31B, MoE 26B-A4B, multimodal) | `RedHatAI/gemma-4-31B-it-FP8-Dynamic`, `RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic` (CI); `google/gemma-4-31B-it` (Tests) | Sliding-window and global hybrid attention page sizing; multimodal path |
| Llama 3.x (dense) | `meta-llama/Llama-3.1-8B-Instruct` (CI, EAGLE-3 tests); `meta-llama/Llama-3.2-1B-Instruct` (Example) | Reference dense path; EAGLE-3 drafting |
| Qwen2.5-VL and Qwen3-VL (vision-language) | `Qwen/Qwen2.5-VL-3B-Instruct` (CI); `Qwen/Qwen2.5-VL-7B-Instruct` (Example); `Qwen/Qwen3-VL-4B` (Tests) | 3D M-RoPE; video frame chunking |
| Embedding and safety classifiers | `Qwen/Qwen3-VL-Embedding-8B`, `meta-llama/Llama-Guard-4-12B` (Example) | On-device pooling with request bucketing |

The page's feature table (attention backends, parallelism, quantization formats, prefix caching, offloading, disaggregation, speculative decoding methods and more) is upstream: <https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/?utm_campaign=deveco_gdemembers&utm_source=deveco>. The [environment variables](environment-variables.md#vllm-torchtpu) page lists the switches it refers to.

## SGLang-TorchTPU launch models

From the launch post. "A few of the newest are still experimental while we test them thoroughly and add them to CI"; the full list with support tiers is the repository's `SUPPORT.md`. CI at launch covered 15 models on single-host and multi-host TPU v7x with 193 registered TPU tests. [Chapter 19](../book/part5/ch19-sglang-torchtpu.md) covers serving them.

| Model | Type |
| :- | :- |
| Muse Spark Open | LLM |
| GLM-5.3 Flash, GLM-5.3 | LLM |
| Kimi K3 | LLM |
| DeepSeek V4 | LLM |
| Ling 3.1 Flash, Ling 3.0 family | LLM |
| Qwen3.8 | LLM |
| Gemma 4 | LLM |
| MiniMax H3 | Diffusion |
| Wan2.2 | Diffusion |

Also supported, per the post: gpt-oss, Qwen3-Coder-480B, Qwen3.5, DeepSeek-V3.1 and R1, Kimi-K2.6, MiMo-V2.5-Pro and Qwen3-VL. Named as coming next: DeepSeek V4.1 Flash and Reflection Beam ([roadmap](roadmap.md)).

## TorchTitan TPU lane recipes

Recipe directories under [`torchtitan/experiments/tpu/recipes/`](https://github.com/google-pytorch/torchtitan/tree/main/torchtitan/experiments/tpu/recipes/?utm_campaign=deveco_gdemembers&utm_source=deveco) in the TorchTitan repository. Each has a README with its launch command; [chapter 14](../book/part4/ch14-fsdp-torchtitan.md) shows how to run one and checks the Llama 3 8B v6e-8 recipe's MFU.

| Generation | Model | Slice |
| :- | :- | :- |
| Trillium (v6e) | Conformer | v6e-8 |
| Trillium (v6e) | FLUX.1 | v6e-8, v6e-256 |
| Trillium (v6e) | Llama 3 8B | v6e-8, v6e-256 |
| Trillium (v6e) | Qwen3 8B | v6e-8, v6e-256 |
| Ironwood (TPU7x) | FLUX.1 | tpu7x-4x4x4 |
| Ironwood (TPU7x) | Llama 3 70B | tpu7x-2x2x4, tpu7x-64, tpu7x-128 |
| Ironwood (TPU7x) | Muse Glimmer 30B | tpu7x-4x4x4 |
| Ironwood (TPU7x) | Qwen3 30B-A3B | tpu7x-4x4x4 |
| Ironwood (TPU7x) | Qwen3 32B | tpu7x-4x4x4, tpu7x-4x8x8 |
| Ironwood (TPU7x) | Qwen3 8B | tpu7x-2x2x2, tpu7x-4x4x4 |

Model packages in the same tree, with their full-size config functions in `config_registry.py`: `llama3` (1B, 8B, 70B, 405B, and a float8 70B), `qwen3` (1.7B, 8B, 32B, MoE 30B and MoE 235B), `qwen3_5` (MoE 35B), `muse_glimmer` (30B), and `flux`, `deepseek_v3` and `conformer` with test or debug configs only. The TorchTitan integration post describes recipes for Llama 3 70B and 405B, Qwen 3 8B and 32B, Qwen 3 235B and FLUX.1 12B ([chapter 14](../book/part4/ch14-fsdp-torchtitan.md)); the 405B and 235B configurations exist as config functions but have no recipe directory in this snapshot.

## llm-d TPU guides

The model and slice each llm-d guide was validated with on TPU, from the llm-d Google Cloud TPU page ([chapter 20](../book/part5/ch20-llm-d-architecture.md)). All use vLLM on TorchTPU.

| Guide | TPU v6e | TPU7x |
| :- | :- | :- |
| Optimized baseline | `Qwen/Qwen3-32B`, `2x4`, TP=8 | `Qwen/Qwen3.5-397B-A17B-FP8`, `2x2x1`; dynamic slicing |
| P/D disaggregation | `Qwen/Qwen3-32B`, 1P + 1D | `Qwen/Qwen3.5-397B-A17B-FP8`, prefill PCP=8 to decode DP=8 over TPU Sync; dynamic slicing |
| Precise prefix-cache routing | `Qwen/Qwen3-32B` | `Qwen/Qwen3.5-397B-A17B-FP8` |
| Tiered prefix cache | `Qwen/Qwen3-32B`, host tier | `Qwen/Qwen3.5-397B-A17B-FP8`, host DRAM tier and a Managed Lustre tier |
| Multimodal serving | None | `Qwen/Qwen3-VL-32B-Instruct`, `google/gemma-4-31B-it`, `Qwen/Qwen3.5-397B-A17B-FP8` |
| Model guides | None | Qwen3.5-397B (agentic end-to-end recipe), GLM-5.2 |

## TorchTPU case studies

The worked examples in TorchTPU's documentation, each the subject of a chapter.

| Case study | Model | Hardware | Chapter |
| :- | :- | :- | :- |
| FLUX optimization | FLUX transformer blocks | A single TPU v6e chip | [9](../book/part2/ch09-porting-models.md), [11](../book/part3/ch11-optimization-playbook.md) |
| FSDP best practices | Example models for FSDPv2, SimpleFSDP and manual FSDP | 8 TPU cores, for example v6e-8 | [14](../book/part4/ch14-fsdp-torchtitan.md) |
| Muse Glimmer 30B training | Muse Glimmer 30B | One host with 4 Ironwood chips | [16](../book/part4/ch16-case-study-training.md) |
| Muse Glimmer 30B inference | Muse Glimmer 30B, `StaticCache` against `DynamicCache` | A single TPU v7x chip, as the case study states it | [22](../book/part5/ch22-case-study-inference.md) |

## See also

Recipes that run models from these lists:

- [vLLM-TorchTPU recipes for TPU v6e](../guides/serving/vllm-v6e-recipes.md) and [vLLM-TorchTPU recipes for TPU v7x](../guides/serving/vllm-v7x-recipes.md): launch commands per model and slice.
- [Serve a first model with SGLang-TorchTPU](../guides/serving/sglang-quickstart.md): one SGLang-TorchTPU server, end to end.
- [llm-d model recipes](../guides/llm-d/model-recipes.md): the llm-d TPU model guides as deployable recipes.
- [Run TorchTitan on TPU](../guides/run-torchtitan-on-tpu.md): training with the TorchTitan TPU lane.
- [Port a Hugging Face model](../guides/port-a-hugging-face-model.md): when your model is not on a list yet.

## References

- [TorchTPU supported feature set and future work](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md?utm_campaign=deveco_gdemembers&utm_source=deveco): validated and experimental architectures and integrations
- [Supported Models & Features](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/?utm_campaign=deveco_gdemembers&utm_source=deveco): vLLM-TorchTPU validation levels and validated models
- [Roadmap](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/roadmap/?utm_campaign=deveco_gdemembers&utm_source=deveco): vLLM-TorchTPU, last updated October 19, 2026
- [Introducing vLLM TorchTPU](https://vllm.ai/blog/2026-10-20-vllm-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco): recommended and experimental hardware
- [Cloud TPU Setup](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/getting_started/tpu_setup/?utm_campaign=deveco_gdemembers&utm_source=deveco): recommended, supported and experimental generations
- [SGLang-TorchTPU: PyTorch-Native Production Serving on TPUs](https://www.lmsys.org/blog/2026-10-20-sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco): launch models, models coming next and CI coverage
- [SGLang-torchtpu: supported models and features](https://github.com/sgl-project/sglang-torchtpu/blob/main/SUPPORT.md?utm_campaign=deveco_gdemembers&utm_source=deveco): the full list with support tiers
- [TorchTitan TPU recipes](https://github.com/google-pytorch/torchtitan/tree/main/torchtitan/experiments/tpu/recipes/?utm_campaign=deveco_gdemembers&utm_source=deveco): recipe directories and their model configs
- [Integrating TorchTPU into TorchTitan and Optimizing Models for TPU](https://developers.googleblog.com/integrating-torchtpu-into-torchtitan-and-optimizing-models-for-tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco): the recipes named in the post
- [Google Cloud TPU](https://llm-d.ai/docs/infrastructure/providers/gke/tpu?utm_campaign=deveco_gdemembers&utm_source=deveco): llm-d TPU guides and models
- TorchTPU case studies: [FLUX optimization](https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_flux.md?utm_campaign=deveco_gdemembers&utm_source=deveco), [FSDP best practices](https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_fsdp.md?utm_campaign=deveco_gdemembers&utm_source=deveco), [Muse Glimmer 30B: training](https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_muse_glimmer_30b_training.md?utm_campaign=deveco_gdemembers&utm_source=deveco), [Muse Glimmer 30B: autoregressive decoding](https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_muse_glimmer_30b_inference.md?utm_campaign=deveco_gdemembers&utm_source=deveco)

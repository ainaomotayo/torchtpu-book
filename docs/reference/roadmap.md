---
title: "Roadmap"
---

# Roadmap

Stated plans from the projects in this book, each with the published page it comes from and its date. Today is December 1, 2026; several October and November items below may have shipped or slipped since their pages were written.

!!! warning "Plans are not features"
    Nothing on this page is something you can use today unless the project's own support pages say so. The vLLM-TorchTPU roadmap calls its dates "planning targets rather than commitments"; TorchTPU's future-work list is "not a committed release schedule". For what works now, see [supported models](supported-models.md), the [API matrix](torch-tpu-api.md) and the chapters.

## vLLM-TorchTPU

From the [vLLM-TorchTPU roadmap](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/roadmap/?utm_campaign=deveco_gdemembers&utm_source=deveco), last updated **October 19, 2026**; the page is refreshed at least once a quarter. Platform items are shared with SGLang-TorchTPU through the common `torch_tpu` runtime, Tokamax and the TPU recipes.

### October 2026

| Milestone | Area | Plan |
| :- | :- | :- |
| vLLM TorchTPU launch | Core repositories | Public release of `vllm-project/vllm-torchtpu` and `google-pytorch/torch_tpu`, with a contributor TPU pool (256 v6e and 32 v7x chips) |
| Inferact co-maintainership | Governance | Inferact maintainers onboarded to `vllm-torchtpu`, delivering custom megakernels and price-performance on InferenceX and AgentX |
| Qwen 3.5 397B and Gemma 4 recipes | Recipes | Reproducible v7x FP8 W8A8 inference recipes in `AI-Hypercomputer/tpu-recipes` |
| TPU Agent Suite (experimental) and Ray | Tooling and orchestration | Launch of the TPU Agent Suite and native Ray integration |
| 100% Tokamax PyTorch interfaces | Kernels | PyTorch interfaces for every Tokamax kernel, shared with SGLang and TorchTitan |
| Multi-host disaggregation (xP-yD) | Distributed serving | Multi-host prefill and decode disaggregation with llm-d |
| TPU-Sync and Lustre KV cache offloading | Memory | Zero-copy TPU-Sync KV connectors across host RAM and Managed Lustre, for 128K to 1M+ token contexts |

### November 2026

| Milestone | Area | Plan |
| :- | :- | :- |
| 24-hour day-0 model onboarding | Community | Automated CI that benchmarks and publishes support matrices for new open-weight models within 24 hours of release |
| Qwen 3.5, Kimi K3 and GLM 5.2/5.3 benchmarks | Performance | Hill-climbing and AgentX submissions, including llm-d xP/yD runs |
| Speculative decoding and agentic traces | Latency | Speculative decoding including MTP, and AgentX submissions for multi-host speculative decoding |
| Native diffusion serving | Multimodal | Video and image diffusion models (for example Wan 2.2) through `vllm-omni` |
| Public nightly support matrix | Tooling | Nightly matrix of model status, quantization formats, features and evaluation scores |

### December 2026

| Milestone | Area | Plan |
| :- | :- | :- |
| DeepSeek V4 readiness | Models | Day-0 functional support, kernel optimization and AgentX submissions for DeepSeek V4 |
| Smart caching, routing and memory tiers | Serving | Prefix-, cache- and session-aware routing, dynamic length bucketing, llm-d TPU memory-tier routing |

The vLLM-TorchTPU [supported models page](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/?utm_campaign=deveco_gdemembers&utm_source=deveco) already lists several of these items as working (for example DeepSeek V4 checkpoints in the nightly pipeline and MTP speculative decoding in CI); trust that page over the roadmap for current status.

## TorchTPU

From TorchTPU's [supported feature set and future work](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md?utm_campaign=deveco_gdemembers&utm_source=deveco), "Future work", written for the initial open-source release (**October 2026**).

| Area | Near-term focus | Future exploration |
| :- | :- | :- |
| Community | More docs, tutorials, blogs | TPU Agent for kernel migration |
| TPU support | v8i, v8t | |
| Basic functionality | Streams; graph capture; eager mode with fast startup; dynamic ops without recompilation | |
| Models | Day 1 model support | |
| Quantization | Block-wise FP8/FP4 with torchao (peak performance on v8t) | |
| Distributed | FSDPv2 and MPMD with performance; training beyond 8K chips; multi-tier checkpointing; goodput | Training far beyond 8K chips |
| Ecosystem | VeRL | |
| Production solutions | RL | Pre-training |

The TorchTPU announcement ([Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/?utm_campaign=deveco_gdemembers&utm_source=deveco), **October 20, 2026**, updated October 21) gives a 6 to 12 month roadmap in four pillars, including: precompiled dynamic ATen kernels for "True Eager" and production-ready bounded dynamism; RL loops with vLLM or SGLang sampling under Ray and a consensus compilation handshake to replace `@spmd_safe` annotations; day-one support for new architectures with FP8 and FP4; and faster collectives, zero-copy DMA offload, a WebGPU Trace Viewer 2.0 and continuous "flight recorder" profiling. The same post says an API for customizing device meshes directly is future work.

## SGLang-TorchTPU and Miles

From the LMSYS launch post, [SGLang-TorchTPU: PyTorch-Native Production Serving on TPUs](https://www.lmsys.org/blog/2026-10-20-sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco), **October 20, 2026**.

- Models coming next: DeepSeek V4.1 Flash and Reflection Beam. From Q1 2027 the goal is day-0 TPU support for new open models.
- Miles RL training on TPU is in preview. Planned: more models (larger dense and MoE, such as Qwen3-30B-A3B with routing replay), multi-host training, weight sync over ICI instead of host shared memory, closing the step-time gap with GPU, longer parity runs, and bitwise-identical log-probs between training and inference ([chapter 15](../book/part4/ch15-rl-with-ray.md)).

## TorchTitan on TPU

From the TorchTitan integration post, [Integrating TorchTPU into TorchTitan and Optimizing Models for TPU](https://developers.googleblog.com/integrating-torchtpu-into-torchtitan-and-optimizing-models-for-tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco), **October 20, 2026**. Five lines: ML Goodput Measurement and Multi-Tier Checkpointing on GKE; the float8 recipe (today for Llama 3 70B) extended to the other models; TPU 8t and 8i support as they reach Google Cloud; expert parallelism for the MoE kernels, then long-context training; and larger models, Qwen3.8-Max and Kimi K3 ([chapter 14](../book/part4/ch14-fsdp-torchtitan.md)).

## llm-d

From the llm-d 1.0 [API reference](https://llm-d.ai/docs/api-reference?utm_campaign=deveco_gdemembers&utm_source=deveco) pages. These are announced deprecations and moves rather than features:

| Item | Plan |
| :- | :- |
| `InferenceObjective` `llm-d.ai/v1alpha2` | Deprecated; scheduled for removal in v1.2. Migrate to `v1` ([llm-d API](llm-d-api.md#inferenceobjective)) |
| Deprecated `x-gateway-*` and `x-slo-*` header aliases | Temporary; no removal release or date announced |
| Router Helm charts | To be published from the llm-d project rather than from GAIE in a future release |
| Latency predictor server images | To be released from `llm-d/llm-d-latency-predictor` in a future release |

## References

- [Roadmap](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/roadmap/?utm_campaign=deveco_gdemembers&utm_source=deveco): vLLM-TorchTPU, last updated October 19, 2026
- [Supported Models & Features](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/user_guide/supported_models/?utm_campaign=deveco_gdemembers&utm_source=deveco): vLLM-TorchTPU's current status, for comparison
- [TorchTPU supported feature set and future work](https://github.com/google-pytorch/torch_tpu/blob/main/docs/feature_set.md?utm_campaign=deveco_gdemembers&utm_source=deveco): TorchTPU's future work
- [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/?utm_campaign=deveco_gdemembers&utm_source=deveco): the Future Work section and the device mesh API as future work
- [SGLang-TorchTPU: PyTorch-Native Production Serving on TPUs](https://www.lmsys.org/blog/2026-10-20-sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco): models coming next, the day-0 goal and Miles plans
- [Integrating TorchTPU into TorchTitan and Optimizing Models for TPU](https://developers.googleblog.com/integrating-torchtpu-into-torchtitan-and-optimizing-models-for-tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco): the TorchTitan roadmap
- [InferenceObjective](https://llm-d.ai/docs/api-reference/inferenceobjective?utm_campaign=deveco_gdemembers&utm_source=deveco), [EPP HTTP Headers Reference](https://llm-d.ai/docs/api-reference/epp-http-headers?utm_campaign=deveco_gdemembers&utm_source=deveco) and [Artifacts](https://llm-d.ai/docs/api-reference/artifacts?utm_campaign=deveco_gdemembers&utm_source=deveco): llm-d deprecations and planned moves

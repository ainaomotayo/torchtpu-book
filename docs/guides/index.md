---
title: "Guides"
---

# Guides

Task pages for when you already know why and need the steps. Each guide says when to use it, lists prerequisites, gives numbered steps with exact commands and a check for most steps, and ends with a troubleshooting table and references. Each one links back to the chapter that explains the reasons; where a chapter already gives the recipe, the guide uses the same values.

## Setup

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Install TorchTPU on a TPU VM](install-on-a-vm.md) | You need TorchTPU on a v6e, v5p or v5e VM or on every worker of a multi-host slice, verified per host | [Chapter 8](../book/part2/ch08-capacity-and-install.md) |
| [Run TorchTPU on GKE](install-on-gke.md) | Your TPUs are GKE node pools (always for v7x) and you run `Job` or `JobSet` workloads | [Chapter 8](../book/part2/ch08-capacity-and-install.md) |

## Porting

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Port a Hugging Face model](port-a-hugging-face-model.md) | A Transformers causal LM (including MoE) or a Diffusers pipeline, on one chip or sharded | [Chapter 9](../book/part2/ch09-porting-models.md) |
| [Port a custom model](port-a-custom-model.md) | Your own PyTorch model and loop, written for CUDA or the CPU | [Chapter 9](../book/part2/ch09-porting-models.md) |

## Profiling

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Capture and read an XProf trace](capture-and-read-an-xprof-trace.md) | A correct step is slower than expected and you need to know where the time goes | [Chapter 10](../book/part3/ch10-profiling-xprof.md) |

## Kernels

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Write a Pallas kernel](write-a-pallas-kernel.md) | One memory-bound op dominates the profile and no existing kernel covers it | [Chapter 12](../book/part3/ch12-pallas-kernels.md) |

## Training

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Run TorchTitan on TPU](run-torchtitan-on-tpu.md) | Training an LLM with TorchTitan's TPU recipes, on one VM or a GKE slice | [Chapter 14](../book/part4/ch14-fsdp-torchtitan.md) |
| [FSDP on TorchTPU](fsdp-on-torchtpu.md) | Your own training loop needs its parameters and optimizer state sharded | [Chapter 14](../book/part4/ch14-fsdp-torchtitan.md) |
| [Ray on TPU](ray-on-tpu.md) | Ray actors, Ray Train, Ray Serve LLM or an RL loop on TPU | [Chapter 15](../book/part4/ch15-rl-with-ray.md) |

## Serving

vLLM-TorchTPU:

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Serve a first model with vLLM-TorchTPU](serving/vllm-quickstart.md) | You need a first `vllm serve` endpoint and offline batch on a TPU VM, verified with a request | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Recipes for TPU v6e](serving/vllm-v6e-recipes.md) | You serve on v6e and want a configuration sized for 32 GB chips | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Recipes for TPU v7x](serving/vllm-v7x-recipes.md) | You serve on v7x and want the CI benchmark configuration for your model | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Run vLLM-TorchTPU on GKE](serving/vllm-kubernetes.md) | A multi-host slice or disaggregated pools run as JobSets on GKE | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md), [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Offline inference](serving/vllm-offline-inference.md) | Batch outputs, a LoRA adapter or a vision-language model without a server | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Choose a parallelism layout](serving/vllm-parallelism.md) | A model needs several devices and you must pick TP, DP plus EP, PP or context parallelism | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Quantize weights and KV cache](serving/vllm-quantization.md) | The model does not fit, KV runs out, or decode sits at the bandwidth floor | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Speculative decoding](serving/vllm-speculative-decoding.md) | Decode latency matters more than peak throughput | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Serve across several TPU hosts](serving/vllm-multihost.md) | A layout needs more devices than one host has | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Disaggregate prefill and decode](serving/vllm-disaggregated-serving.md) | Long prompts stall decodes, or prefill and decode want different layouts | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md), [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Keep compiled programs across restarts](serving/vllm-compilation-cache.md) | Every start compiles for minutes, or you must prove nothing compiles after warmup | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [Benchmark vLLM-TorchTPU](serving/vllm-benchmarking.md) | You need TTFT, TPOT, throughput or accuracy numbers someone else can trust | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md), [Chapter 24](../book/part6/ch24-performance-evidence.md) |

Profiling serving:

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Profile vLLM-TorchTPU serving](serving/vllm-profiling.md) | A server is correct but slow: one shape offline, a serving window, one trace per phase, or a disaggregated request | [Chapter 10](../book/part3/ch10-profiling-xprof.md), [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |

SGLang-TorchTPU:

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Serve a first model with SGLang-TorchTPU](serving/sglang-quickstart.md) | You want SGLang's server and radix cache on a TPU7x host from a recipe | [Chapter 19](../book/part5/ch19-sglang-torchtpu.md) |
| [Serve agents with SGLang-TorchTPU](serving/sglang-agentic-serving.md) | Agent or multi-turn traffic, where prefix reuse decides TTFT | [Chapter 19](../book/part5/ch19-sglang-torchtpu.md) |

## llm-d

Start with the quickstart, then add the well-lit paths your traffic needs. Pages that cover paths with no TPU configuration in llm-d 1.0 say so in their opening paragraph and point to the TPU alternative.

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [llm-d quickstart on GKE TPU](llm-d/quickstart-gke-tpu.md) | Your first router plus vLLM-TorchTPU pool on v6e or TPU7x, then a GKE Gateway | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |

Well-lit paths:

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Optimized baseline](llm-d/optimized-baseline.md) | Any new deployment: prefix-cache affinity plus token-load balancing, static or dynamic TPU7x slices | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Precise prefix-cache routing](llm-d/precise-prefix-cache-routing.md) | Long shared prefixes and the approximate index is not enough | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [P2P prefix-cache sharing](llm-d/p2p-prefix-cache-sharing.md) | Pods should pull prefixes from peers (GPU only; TPU alternative named) | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Tiered prefix cache](llm-d/tiered-prefix-cache.md) | Hit rate limited by HBM: host DRAM and Lustre tiers through TPU Sync | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [P/D disaggregation](llm-d/pd-disaggregation.md) | Prefill and decode must scale separately; v6e `TPUConnector`, TPU7x `TPURaidenConnector` | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Wide expert parallelism](llm-d/wide-expert-parallelism.md) | Large MoE across nodes (GPU only; TPU EP lives in the model recipes) | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Predicted-latency routing](llm-d/predicted-latency.md) | Output lengths vary widely, or requests carry latency SLOs | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Multimodal and omni models](llm-d/multimodal-and-omni.md) | Image inputs on TPU7x; speech or image outputs (GPU only) | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Stateful Responses API](llm-d/responses-api.md) | Agents and coding harnesses that need `previous_response_id` and tool loops | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |
| [Model recipes](llm-d/model-recipes.md) | Qwen3.5-397B or GLM-5.2 on TPU7x; DeepSeek-V4 and Nemotron 3 Ultra on GPU | [Chapter 20](../book/part5/ch20-llm-d-architecture.md) |

Operations:

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Autoscale an llm-d pool](llm-d/autoscaling.md) | Replicas should follow demand: in-flight, queue, tokens or SLO, with KEDA | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Batch and async serving](llm-d/batch-serving.md) | Offline or background work should fill slack TPU capacity | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Roll out changes](llm-d/rollouts.md) | You change an image, flag, model, adapter or slice without dropping requests | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Cut pod startup](llm-d/startup.md) | New TPU pods take minutes to become Ready | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Manage traffic and tenants](llm-d/traffic.md) | Priorities, fairness, several models or adapters share pools | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Observe a deployment](llm-d/observability.md) | Metrics, TPU exporter, PromQL, dashboards, alerts, traces and cost | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Validate a deployment](llm-d/validation.md) | Smoke test after every change; benchmark against the SLO | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |
| [Put an AI gateway in front](llm-d/integrations.md) | One entry point for llm-d and external APIs (LiteLLM, Kong) | [Chapter 21](../book/part5/ch21-operating-llm-d.md) |

## Correctness and evidence

| Guide | Use it when | Why, in the Book |
| :- | :- | :- |
| [Parity-check a port](parity-check-a-port.md) | You need evidence a TPU result is correct, or to find the layer where it is not | [Chapter 23](../book/part6/ch23-correctness.md) |
| [Benchmark a training run](benchmark-a-training-run.md) | You need a step time, throughput or MFU figure someone else can trust | [Chapter 24](../book/part6/ch24-performance-evidence.md) |

## Using a guide

Run the companion code's `--cpu-smoke` path on a laptop first where a guide offers one: it checks the method without a TPU, and every such command ends with a line you can compare (`cpu-smoke: OK`). Then run the TPU path. The references at the end of each guide name the public documentation behind its commands.

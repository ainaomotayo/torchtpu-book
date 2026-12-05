---
title: "Conclusions and further reading"
---

# Conclusions and further reading

The book set out to take a PyTorch engineer from a first tensor on a TPU to a model that trains or serves at scale, with numbers someone else can check. This page puts the 26 chapters back together as one picture, names the few ideas that kept coming back, records where the projects say they are heading, and points to what to read next. For a list of the capabilities to check before you call a TorchTPU deployment ready for production, see the [production readiness checklist](production-readiness-checklist.md).

## The book as one picture

The book follows one arc of seven stages: run, profile, optimize, train, serve, trust, extend. Each reading order takes the stages its job needs. Each stage ends in a check, and the check is what you carry into the next stage.

![Seven grey boxes in one column joined by arrows from top to bottom, in book order. Each box names a stage, its chapters in a dark tag, and one check that ends it. Run, Chapters 1 to 9: Port matches CPU reference. Profile, Chapter 10: Trace has the steps asked for. Optimize, Chapters 11, 12: Targeted signature is gone. Train, Chapters 13 to 16: Loss parity, MFU by hand. Serve, Chapters 17 to 22: SLO met under stated load. Trust, Chapters 23, 24: Parity report fails on injected bug. Extend, Chapters 25, 26: Each gate shown to fail.](../../assets/appendix/book-arc.png)

*The book's seven stages in order, each ending in a check you carry into the next. Each reading order walks the stages its job needs: porting goes from optimize to trust, and serving skips optimize.*

| Stage | Chapters | Capability | How to confirm it |
| :- | :- | :- | :- |
| Run | [1 to 7](../part1/index.md), [8 and 9](../part2/index.md) | Predict costs from the hardware, get capacity, install TorchTPU, port a model | Every host passes the same preflight with the same versions and device count; the port matches a CPU reference, its compile count stops growing after warm-up, and its warm step time beats a stated baseline |
| Profile | [10](../part3/ch10-profiling-xprof.md) | Capture a steady-state trace and split a step into device time and host-caused gaps | The trace holds the steps you asked for, and its median step is within the profiler's overhead of an unprofiled run |
| Optimize | [11 and 12](../part3/index.md) | Name the signature that bounds a step, fix it in a valid order, write a kernel when nothing else works | Parity holds, the step time fell measured the same way, and the targeted signature is gone from the next trace |
| Train | [13 to 16](../part4/index.md) | Shard a model over a mesh, train it with FSDP and TorchTitan, post-train it with GRPO on Ray | Loss parity against an unsharded reference, MFU computed by hand on a stated convention, weak-scaling efficiency |
| Serve | [17 to 22](../part5/index.md) | Predict prefill and decode floors, run vLLM-TorchTPU and SGLang-TorchTPU, route and operate a fleet with llm-d | The measured TPOT sits above its floor by a ratio you can explain, a greedy parity gate passes, and the SLO percentile is met under a stated load |
| Trust | [23 and 24](../part6/index.md) | Write a parity report and a benchmark report another engineer can audit | The parity report fails on an injected bug; every benchmark field names its source and every gap is listed |
| Extend | [25 and 26](../part7/index.md) | Add a lowering, a patch or a scheduler plugin; hand a gated workflow to an agent | The extension is parity-tested, shown to run on the TPU, and never falls back to the CPU; each gate in the agent pipeline is shown to fail |

The order is a dependency order, as [chapter 0](../ch00-how-to-read.md) promised. Trust comes after train and serve because judging a result needs a result to judge, but its checks were present from chapter 1 onward, in every "Verifying the result" section.

## Five ideas that recur

![A table read as five bands, one per idea, under a header of the seven Parts in reading order: Part I Foundations, Part II Run, Part III Profile and optimize, Part IV Train at scale, Part V Serve at scale, Part VI Trust your results, Part VII Extending the stack. Each band is a gray strip with the idea's name over a row of seven cells, one per Part, holding the chapters of that Part that use the idea as dark numbered discs. Rooflines: I 2; II none; III 10, 11, 12; IV 13, 14, 16; V 17, 18, 22; VI 24; VII 26. Deferred execution and compiles: I 3, 4, 7; II 9; III 10, 11; IV 14; V 18, 19, 22; VI 24; VII none. Tiles and memory: I 1, 5; II none; III 11, 12; IV 14, 16; V 17, 18, 20; VI and VII none. Collectives: I 1, 2; II 9; III 10, 11; IV 13, 14, 16; V 18; VI and VII none. Parity and evidence: I 4, 6; II 8, 9; III 10, 11, 12; IV 14, 15, 16; V 18, 19, 22; VI 23, 24; VII 25, 26. A note below reads: Each number is a chapter that uses the idea.](../../assets/appendix/recurring-ideas.png)

*Read the rows, not the columns. Parity and evidence is the only idea present in every Part, and rooflines skip only Part II, where the job is to get a model running at all. The empty cells in Parts VI and VII are not gaps: those Parts reuse the earlier ideas as checks rather than teaching them again.*

### Rooflines

An operation takes at least the larger of its compute time and its memory time, and arithmetic intensity against the ridge point says which one wins ([chapter 2](../part1/ch02-rooflines.md)). The bf16 ridge is about 560 FLOPs per byte on v6e and about 313 on v7x, so a linear layer needs roughly that many tokens per device before it is compute-bound. The same test recurs in the per-op bounds of XProf ([chapter 10](../part3/ch10-profiling-xprof.md)), in the ring cost of a collective ([chapter 13](../part4/ch13-sharding-collectives.md)), in the reason decode is memory-bound ([chapter 17](../part5/ch17-inference-math.md)), and in the floor placed beside every benchmark ([chapter 24](../part6/ch24-performance-evidence.md)). Its two rules held throughout: a measurement below the floor means an input is wrong, and one far above it means time is going somewhere the roofline does not model.

### Deferred execution and compiles

TorchTPU turns each op into a deferred op on a host queue, and a background thread compiles and launches the work; the Python thread waits only when it asks for a value. How much is fused into one program before launch depends on the eager mode or on `torch.compile` ([chapter 4](../part1/ch04-execution-model.md)). Because XLA compiles for fixed shapes, a new shape is a new program ([chapter 7](../part1/ch07-dynamic-shapes.md)). Most of the practical advice in the book follows from those two facts: count compiles and confirm they stop after warm-up ([chapter 9](../part2/ch09-porting-models.md)), remove host syncs and recompiles before anything else ([chapter 11](../part3/ch11-optimization-playbook.md)), bucket tokens and warm every bucket before serving ([chapter 18](../part5/ch18-vllm-torchtpu.md)), and exclude compilation by rule when you report a number ([chapter 24](../part6/ch24-performance-evidence.md)).

### Tiles and memory

Arrays are padded to tiles in their last two dimensions, views can cost a relayout copy, and a partial in-place write can copy a whole storage ([chapter 5](../part1/ch05-memory-model.md)). On TPU, views can cost and copies can be free, which is the reverse of a GPU habit. Memory came back as the VMEM budget of a Pallas kernel ([chapter 12](../part3/ch12-pallas-kernels.md)), the per-device bytes of parameters, gradients and optimizer state under FSDP ([chapter 14](../part4/ch14-fsdp-torchtitan.md)), and the KV cache that limits a server's batch and its context ([chapters 17](../part5/ch17-inference-math.md) and [20](../part5/ch20-llm-d-architecture.md)).

### Collectives

Every move between DTensor placements is a collective, TorchTPU compiles collectives into the TPU program rather than calling a separate library, and every rank has to run the same ones or the job hangs ([chapter 13](../part4/ch13-sharding-collectives.md)). Skinny collectives are safe by default and not overlapped; overlap needs a compiled step and either a promise that the ranks agree (`@spmd_safe`) or a handshake that checks it. The mesh decides which collectives cross DCN instead of ICI. FSDP is this idea applied to training ([chapter 14](../part4/ch14-fsdp-torchtitan.md)), and an exposed collective is one of the seven signatures of the playbook ([chapter 11](../part3/ch11-optimization-playbook.md)).

### Parity and evidence

A faster step with a different answer is a regression. Each applied chapter compared against an independent reference, at a tolerance taken from the dtype, the matmul precision and the operation ([chapter 6](../part1/ch06-numerical-precision.md)), and Part VI made the rule explicit: a gate that cannot fail proves nothing, so every parity test carries a negative control ([chapter 23](../part6/ch23-correctness.md)), and a number is defensible only when it states its workload, hardware, versions, warm-up rule, window, repetitions and units, each with a source ([chapter 24](../part6/ch24-performance-evidence.md)). Part VII applies the same gates to the code you write ([chapter 25](../part7/ch25-extending-the-stack.md)) and to what an agent hands back ([chapter 26](../part7/ch26-agent-workflows.md)).

### The ideas together, on one run

The Muse Glimmer 30B decode run shows all five at once. The step reads 53.02 GB of weights, so at one device's bandwidth, the reading chapter 17 argues is the likely one, its floor is 14.37 ms per token (rooflines, memory); the case study measured 23.58 ms, so the loop ran at 61% of that bandwidth ([chapter 17](../part5/ch17-inference-math.md)). The static KV cache reached that time after two compiles, against 24.17 ms after four for the growing cache (compiles, [chapter 7](../part1/ch07-dynamic-shapes.md)). And the remaining 9.21 ms per token stays a list of hypotheses until a trace attributes it ([chapter 22](../part5/ch22-case-study-inference.md)): evidence before explanation.

## Where the ecosystem is heading

The projects published their plans with the October 2026 launch. Plans are not features: the vLLM-TorchTPU roadmap says its dates are planning targets rather than commitments, and this book does not track which items have since landed. Before relying on one, check the project's own supported-features page. The last column says which chapters to reread when an item ships, because their numbers or advice depend on the current behaviour.

| Source | What it says comes next | Chapters to recheck |
| :- | :- | :- |
| TorchTPU team, *Introducing TorchTPU* (future work, next 6 to 12 months) | A library of precompiled dynamic kernels for ATen ops for the "True Eager" experience; bounded dynamism made production-ready so `torch.compile` handles SymInts without extra recompilation; nested compiler regions to cut compile time; FP8 and FP4 for next-generation TPUs | [4](../part1/ch04-execution-model.md), [6](../part1/ch06-numerical-precision.md), [7](../part1/ch07-dynamic-shapes.md) |
| Same post | A consensus-based compilation handshake to overlap collectives with compute without `@spmd_safe` annotations; skinny collectives on a separate stream pinned to SparseCore, expected to recover most of their overhead; collective optimization within and across slices; zero-copy DMA for memory offloading | [13](../part4/ch13-sharding-collectives.md), [14](../part4/ch14-fsdp-torchtitan.md) |
| Same post | End-to-end RL loops coupling training with vLLM or SGLang sampling through Ray Core; a WebGPU-based Trace Viewer 2.0 and "flight recorder" continuous profiling (XProfz) | [10](../part3/ch10-profiling-xprof.md), [15](../part4/ch15-rl-with-ray.md) |
| vLLM-TorchTPU roadmap (last updated October 19, 2026; platform items shared with SGLang-TorchTPU) | October: production PyTorch interfaces for all Tokamax kernels, multi-host prefill/decode disaggregation with llm-d, TPU Sync and Managed Lustre KV-cache offloading, the TPU Agent Suite as an experimental release, native Ray integration. November: a 24-hour day-0 model onboarding pipeline, speculative decoding including multi-token prediction, diffusion model serving through `vllm-omni`, a public nightly CI support matrix. December: DeepSeek V4 readiness; prefix-, cache- and session-aware routing with dynamic length bucketing and llm-d memory-tier routing | [12](../part3/ch12-pallas-kernels.md), [18](../part5/ch18-vllm-torchtpu.md), [20](../part5/ch20-llm-d-architecture.md), [26](../part7/ch26-agent-workflows.md) |
| SGLang-TorchTPU announcement | DeepSeek V4.1 Flash and Reflection Beam next, Day 0 TPU support for new open models as the goal from Q1 2027; for the Miles RL preview, multi-host training, weight sync over ICI instead of host shared memory, and parity checks on longer runs | [15](../part4/ch15-rl-with-ray.md), [19](../part5/ch19-sglang-torchtpu.md) |
| TorchTitan integration post (roadmap) | ML Goodput Measurement and Multi-Tier Checkpointing on GKE; the float8 recipe extended beyond Llama 3 70B; TPU 8t and 8i support as they reach Google Cloud; expert parallelism for the MoE kernels, then long-context training; larger MoE targets | [14](../part4/ch14-fsdp-torchtitan.md), [16](../part4/ch16-case-study-training.md), [24](../part6/ch24-performance-evidence.md) |
| llm-d 1.0 announcement | Already shipped, not a plan: 1.0 adds flow control for multi-tenant quality of service, v1 APIs, router high availability, DisaggregatedSet for prefill/decode-aware rolling updates, agent-aware serving (session-aware routing, turn-priority scheduling) and TorchTPU co-operative time-slicing. What comes next is its suggested adoption order: prefix-aware routing in front of an existing vLLM deployment, then flow control, KV cache offload and disaggregation, compared on Prism | [20](../part5/ch20-llm-d-architecture.md), [21](../part5/ch21-operating-llm-d.md) |

Read these the way Part VI reads any claim. A roadmap line tells you what to retest, not what to expect: when bounded dynamism changes, rerun chapter 7's compile counts; when skinny collectives move to SparseCore, retake chapter 13's trace before trusting an old scaling efficiency.

## Further reading

### How to Scale Your Model

Google DeepMind's [How to Scale Your Model](https://jax-ml.github.io/scaling-book/?utm_campaign=deveco_gdemembers&utm_source=deveco) is the JAX-side companion to this book: the same machine, explained from first principles, with worked problems. Several chapters here build on its ideas, and each links the relevant section. One pointer per part:

| Part | Read it for | Pairs with |
| :- | :- | :- |
| [0. Introduction](https://jax-ml.github.io/scaling-book/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Why scaling is a systems problem, and how that book is organized | [Chapter 0](../ch00-how-to-read.md) |
| [1. Rooflines](https://jax-ml.github.io/scaling-book/roofline/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Compute, memory and communication bounds from first principles, with more exercises than chapter 2 has room for | [Chapter 2](../part1/ch02-rooflines.md) |
| [2. TPUs](https://jax-ml.github.io/scaling-book/tpus/?utm_campaign=deveco_gdemembers&utm_source=deveco) | The TensorCore, the systolic array, the memory hierarchy and the ICI topology in more depth | [Chapter 1](../part1/ch01-tpu-hardware.md) |
| [3. Sharded matrices](https://jax-ml.github.io/scaling-book/sharding/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Sharding notation and the cost of each collective in a sharded matmul | [Chapter 13](../part4/ch13-sharding-collectives.md) |
| [4. Transformer math](https://jax-ml.github.io/scaling-book/transformers/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Parameter, FLOP and KV-cache counts for a transformer | [Chapters 16](../part4/ch16-case-study-training.md) and [17](../part5/ch17-inference-math.md) |
| [5. Training parallelism](https://jax-ml.github.io/scaling-book/training/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Data, FSDP, tensor and pipeline parallelism and when each becomes communication-bound | [Chapters 13](../part4/ch13-sharding-collectives.md) and [14](../part4/ch14-fsdp-torchtitan.md) |
| [6. Training LLaMA 3](https://jax-ml.github.io/scaling-book/applied-training/?utm_campaign=deveco_gdemembers&utm_source=deveco) | A worked plan for a real training run | [Chapter 16](../part4/ch16-case-study-training.md) |
| [7. Inference](https://jax-ml.github.io/scaling-book/inference/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Prefill, decode, batching and the latency and throughput trade-off | [Chapter 17](../part5/ch17-inference-math.md) |
| [8. Serving LLaMA 3-70B](https://jax-ml.github.io/scaling-book/applied-inference/?utm_campaign=deveco_gdemembers&utm_source=deveco) | A worked plan for a real serving deployment | [Chapter 22](../part5/ch22-case-study-inference.md) |
| [9. Profiling](https://jax-ml.github.io/scaling-book/profiling/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Reading XLA programs and TPU traces | [Chapter 10](../part3/ch10-profiling-xprof.md) |
| [10. JAX](https://jax-ml.github.io/scaling-book/jax-stuff/?utm_campaign=deveco_gdemembers&utm_source=deveco) | JAX's automatic, explicit and manual sharding modes, useful when you compare them with DTensor or read a JAX recipe | [Chapter 13](../part4/ch13-sharding-collectives.md) |
| [11. Conclusions](https://jax-ml.github.io/scaling-book/conclusion/?utm_campaign=deveco_gdemembers&utm_source=deveco) | Its authors' own reading list, on TPU architecture, kernel writing, inference arithmetic and the GPU side | This page |
| [12. GPUs](https://jax-ml.github.io/scaling-book/gpus/?utm_campaign=deveco_gdemembers&utm_source=deveco) | How GPUs differ from TPUs at the chip, node and collective level | [Chapters 1](../part1/ch01-tpu-hardware.md) and [3](../part1/ch03-torchtpu-stack.md) |

That book is written for JAX and does not cover TorchTPU. Read its derivations; take the TorchTPU APIs from the chapters here.

### Upstream projects and documentation

| Project | Code | Documentation and guides |
| :- | :- | :- |
| TorchTPU | [google-pytorch/torch_tpu](https://github.com/google-pytorch/torch_tpu?utm_campaign=deveco_gdemembers&utm_source=deveco) | [TorchTPU documentation (0.2.0)](https://torchtpu.readthedocs.io/en/0.2.0/?utm_campaign=deveco_gdemembers&utm_source=deveco), [PyTorch on Cloud TPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu?utm_campaign=deveco_gdemembers&utm_source=deveco) |
| vLLM-TorchTPU | [vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco) | [vLLM-TorchTPU documentation](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/?utm_campaign=deveco_gdemembers&utm_source=deveco), including the [roadmap](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/roadmap/?utm_campaign=deveco_gdemembers&utm_source=deveco) and the [developer guide](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/tpu_patch_mechanism/?utm_campaign=deveco_gdemembers&utm_source=deveco) |
| SGLang-TorchTPU | [sgl-project/sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco) | The repository's README and recipes |
| TorchTitan | [google-pytorch/torchtitan](https://github.com/google-pytorch/torchtitan?utm_campaign=deveco_gdemembers&utm_source=deveco) | The [TPU optimization guide](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/docs/torch-tpu-optimization-guide.md?utm_campaign=deveco_gdemembers&utm_source=deveco) |
| llm-d | [llm-d/llm-d](https://github.com/llm-d/llm-d?utm_campaign=deveco_gdemembers&utm_source=deveco), [llm-d-benchmark](https://github.com/llm-d/llm-d-benchmark?utm_campaign=deveco_gdemembers&utm_source=deveco) | [llm-d architecture](https://llm-d.ai/docs/architecture?utm_campaign=deveco_gdemembers&utm_source=deveco), [operations](https://llm-d.ai/docs/operations?utm_campaign=deveco_gdemembers&utm_source=deveco), [GKE provider guide](https://llm-d.ai/docs/infrastructure/providers/gke?utm_campaign=deveco_gdemembers&utm_source=deveco), [Prism](https://prism.llm-d.ai/?utm_campaign=deveco_gdemembers&utm_source=deveco) |
| XProf | [openxla/xprof](https://github.com/openxla/xprof?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Kernel profiling](https://openxla.org/xprof/kernel-profiling?utm_campaign=deveco_gdemembers&utm_source=deveco) |
| Pallas and Tokamax | [openxla/tokamax](https://github.com/openxla/tokamax?utm_campaign=deveco_gdemembers&utm_source=deveco) | [Pallas](https://docs.jax.dev/en/latest/pallas/index.html?utm_campaign=deveco_gdemembers&utm_source=deveco), [Pallas on TPU](https://docs.jax.dev/en/latest/pallas/tpu/details.html?utm_campaign=deveco_gdemembers&utm_source=deveco) |
| TPU Sync | [google/tpu-sync](https://github.com/google/tpu-sync?utm_campaign=deveco_gdemembers&utm_source=deveco) | The repository's README |
| Recipes | [AI-Hypercomputer/tpu-recipes](https://github.com/AI-Hypercomputer/tpu-recipes?utm_campaign=deveco_gdemembers&utm_source=deveco) | Reproducible TPU recipes referenced by the vLLM-TorchTPU roadmap |
| GKE | | [TPUs in GKE](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/tpus?utm_campaign=deveco_gdemembers&utm_source=deveco), [training with Ray and TorchTPU](https://docs.cloud.google.com/kubernetes-engine/docs/tutorials/train-models-tpu-ray-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco), [serving with Ray and TorchTPU](https://cloud.google.com/kubernetes-engine/docs/tutorials/serve-llm-tpu-ray-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco) |

### Launch posts and talks

- [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/?utm_campaign=deveco_gdemembers&utm_source=deveco) (PyTorch blog): the design, the execution and memory models, the distributed backend and the future work quoted above.
- [Announcing new vLLM and SGLang inference engines on TPU](https://developers.googleblog.com/announcing-new-vllm-and-sglang-inference-engines-on-tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco), with the engine teams' own posts from [vLLM](https://vllm.ai/blog/2026-10-20-vllm-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco) and [LMSYS](https://www.lmsys.org/blog/2026-10-20-sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco).
- [Integrating TorchTPU into TorchTitan and optimizing models for TPU](https://developers.googleblog.com/integrating-torchtpu-into-torchtitan-and-optimizing-models-for-tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco): the recipes, the optimization levers and the TorchTitan roadmap.
- [Announcing Ray support for PyTorch on Google TPUs](https://www.anyscale.com/blog/announcing-ray-support-native-pytorch-google-tpu?utm_campaign=deveco_gdemembers&utm_source=deveco) (Anyscale).
- [Announcing llm-d 1.0](https://cloud.google.com/blog/topics/ai-infrastructure/llm-d-1-0-an-open-source-stack-for-distributed-inference?utm_campaign=deveco_gdemembers&utm_source=deveco) (Google Cloud blog).
- [Introducing TorchTPU](https://www.youtube.com/watch?v=u4n558Ul6w0&utm_campaign=deveco_gdemembers&utm_source=deveco) and [Introducing the TPU Agent Suite](https://www.youtube.com/watch?v=hK3xqW_HrP0&utm_campaign=deveco_gdemembers&utm_source=deveco) (Google Cloud Tech videos).
- [Hugging Face and TorchTPU: TPUs, natively](https://huggingface.co/blog/hf-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco) (Hugging Face blog).

### The author's TorchTPU posts

Five blog posts by the author cover related ground, each with a single running example.

| Post | What it adds | Related chapters |
| :- | :- | :- |
| [1. TorchTPU performance: execution modes, XProf and Pallas kernels](https://dev.to/gde/torchtpu-performance-execution-modes-xprof-and-pallas-kernels-5995?utm_campaign=deveco_gdemembers&utm_source=deveco) | The TPU mental model applied to one FLUX block, from copies and syncs to a Pallas kernel | [4](../part1/ch04-execution-model.md), [10](../part3/ch10-profiling-xprof.md), [12](../part3/ch12-pallas-kernels.md) |
| [2. Hugging Face on TPU: Transformers v5, MoE kernels and Diffusers](https://dev.to/gde/hugging-face-on-tpu-transformers-v5-moe-kernels-and-diffusers-20i8?utm_campaign=deveco_gdemembers&utm_source=deveco) | `device_map="tpu"`, static caches, a Kernels Hub MoE kernel and tensor-parallel Diffusers | [9](../part2/ch09-porting-models.md) |
| [3. vLLM and SGLang on TPU: production serving with llm-d 1.0](https://dev.to/gde/vllm-and-sglang-on-tpu-production-serving-with-llm-d-10-57li?utm_campaign=deveco_gdemembers&utm_source=deveco) | Token buckets, KV layouts, speculative decoding and disaggregated KV transfer | [17](../part5/ch17-inference-math.md) to [20](../part5/ch20-llm-d-architecture.md) |
| [4. TorchTitan on Cloud TPU: SimpleFSDP, Graph Trainer, Ray and GRPO](https://dev.to/gde/torchtitan-on-cloud-tpu-simplefsdp-graph-trainer-ray-and-grpo-3gg4?utm_campaign=deveco_gdemembers&utm_source=deveco) | Whole-step graph training and GRPO post-training, judged lever by lever | [14](../part4/ch14-fsdp-torchtitan.md), [15](../part4/ch15-rl-with-ray.md) |
| [5. TPU Agent Suite: onboard, profile and tune PyTorch on Cloud TPU](https://dev.to/gde/tpu-agent-suite-onboard-profile-and-tune-pytorch-on-cloud-tpu-49ih?utm_campaign=deveco_gdemembers&utm_source=deveco) | Specialist agents for onboarding, XProf triage and Pallas tuning, and the checks that decide whether to believe them | [26](../part7/ch26-agent-workflows.md) |

The companion code for every chapter lives in the repository's `code/` directory, listed in the [Code](../../code/index.md) tab; the [Reference](../../reference/index.md) tab collects the tables and flags for lookup.

## References

- [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/?utm_campaign=deveco_gdemembers&utm_source=deveco): PyTorch blog; future work and the skinny-collectives note
- [vLLM-TorchTPU roadmap](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/roadmap/?utm_campaign=deveco_gdemembers&utm_source=deveco): last updated October 19, 2026
- [SGLang-TorchTPU: PyTorch-Native Production Serving on TPUs](https://www.lmsys.org/blog/2026-10-20-sglang-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco): LMSYS blog; models coming next, the Day 0 goal and Miles RL next steps
- [Integrating TorchTPU into TorchTitan and Optimizing Models for TPU](https://developers.googleblog.com/integrating-torchtpu-into-torchtitan-and-optimizing-models-for-tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco): Google Developers blog; TorchTitan roadmap
- [Announcing llm-d 1.0: Open distributed inference for agents on Google Cloud TPUs and GPUs](https://cloud.google.com/blog/topics/ai-infrastructure/llm-d-1-0-an-open-source-stack-for-distributed-inference?utm_campaign=deveco_gdemembers&utm_source=deveco): Google Cloud blog; what 1.0 provides and the suggested adoption order
- [Announcing New vLLM and SGLang Inference Engines on TPU](https://developers.googleblog.com/announcing-new-vllm-and-sglang-inference-engines-on-tpu/?utm_campaign=deveco_gdemembers&utm_source=deveco): Google Developers blog; roadmap and getting started
- [Announcing Ray support for PyTorch on Google TPUs](https://www.anyscale.com/blog/announcing-ray-support-native-pytorch-google-tpu?utm_campaign=deveco_gdemembers&utm_source=deveco): Anyscale blog
- [Hugging Face and TorchTPU: TPUs, Natively](https://huggingface.co/blog/hf-torchtpu?utm_campaign=deveco_gdemembers&utm_source=deveco): Hugging Face blog
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/?utm_campaign=deveco_gdemembers&utm_source=deveco): Google DeepMind; its [Conclusions and Further Reading](https://jax-ml.github.io/scaling-book/conclusion/?utm_campaign=deveco_gdemembers&utm_source=deveco) chapter has the authors' own reading list

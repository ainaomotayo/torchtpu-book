---
title: "Home"
---

# TorchTPU Book

**Move a real PyTorch model to Cloud TPU with TorchTPU: run it, profile it, optimize it, serve it and train it at scale, and know when the numbers you get are correct and real.**

## Who this is for

You write PyTorch for a living, probably on CUDA, and you now have to make a model work on Cloud TPU. You already know:

- PyTorch modules, autograd, `torch.compile` at the user level, and `torch.distributed` basics (DDP or FSDP).
- How a Transformer is put together: attention, MLP blocks, the KV cache at a sketch level.
- Your way around a Linux shell and a cloud console.

You are not expected to know TPU hardware, XLA, StableHLO, or the TorchTPU projects (`torch_tpu`, vLLM-TorchTPU, SGLang-TorchTPU, TorchTitan, llm-d, the TPU Agent Suite). The book builds that up from the chip outward.

## Map of the book

![Seven cards in one column, joined by arrows from top to bottom in reading order. Each card has a gray bar on the left, the Part name, a dark tag with its chapters, and its topics below. I Foundations, Chapters 1 to 7: Hardware, rooflines, TorchTPU stack, execution, memory, precision, shapes. II Run, Chapters 8 and 9: Capacity, install, porting models. III Profile and optimize, Chapters 10 to 12: XProf, tuning, Pallas kernels. IV Train at scale, Chapters 13 to 16: Sharding, FSDP, RL with Ray, 30B training. V Serve at scale, Chapters 17 to 22: Inference math, vLLM, SGLang, llm-d. VI Trust your results, Chapters 23 and 24: Parity, benchmarks, MFU, SLOs. VII Extending the stack, Chapters 25 and 26: Lowerings, patches, plugins, agents.](assets/ch00/book-map.png)

*The seven Parts in reading order, each with its chapters and the topics it covers. Trust your results comes after training and serving: you can judge a result only once you can produce it.*

## Parts of the book

<div class="grid cards" markdown>

-   __Part 0: How to read this book__

    ---

    What TorchTPU is, reading orders by goal, notation and units, and how the companion code runs.

    [Start with chapter 0](book/ch00-how-to-read.md)

-   __Part I: Foundations__

    ---

    TPU hardware, rooflines, the TorchTPU stack, execution and memory models, precision, dynamic shapes.

    [Open Part I](book/part1/index.md)

-   __Part II: Run__

    ---

    Get TPU capacity on a VM or GKE, install TorchTPU, and port a model, including Hugging Face models.

    [Open Part II](book/part2/index.md)

-   __Part III: Profile and optimize__

    ---

    Read XProf traces, work through the optimization playbook, and write Pallas kernels when XLA is not enough.

    [Open Part III](book/part3/index.md)

-   __Part IV: Train at scale__

    ---

    Meshes and collectives, FSDP and TorchTitan, reinforcement learning with Ray, and a 30B training case study.

    [Open Part IV](book/part4/index.md)

-   __Part V: Serve at scale__

    ---

    Prefill, decode and KV cache math, vLLM-TorchTPU, SGLang-TorchTPU, and llm-d on GKE.

    [Open Part V](book/part5/index.md)

-   __Part VI: Trust your results__

    ---

    Numerical parity gates, and benchmarks, MFU and SLO measurements you can defend.

    [Open Part VI](book/part6/index.md)

-   __Part VII: Extending the stack__

    ---

    Extend the stack with ATen lowerings and plugins, and build agent workflows with the TPU Agent Suite.

    [Open Part VII](book/part7/index.md)

-   __Guides__

    ---

    Task pages for vLLM-TorchTPU, llm-d operations and profiling recipes, each linked to the chapter that explains why.

    [Open Guides](guides/index.md)

-   __Reference__

    ---

    API matrix, environment variables, llm-d resources, hardware generations, glossary, CUDA translation table, FAQ.

    [Open Reference](reference/index.md)

-   __Cheatsheets__

    ---

    The Golden cheatsheet (a dense quick reference to the whole stack, by topic), one sheet per repository, and printable one-page references.

    [Open Cheatsheets](cheatsheets/index.md)

-   __Code__

    ---

    Companion examples with a `--cpu-smoke` path for your laptop and a TPU path, plus exercise solutions.

    [Open Code](code/index.md)

</div>

## Where to start

Every reading order begins with the same core: [chapter 0](book/ch00-how-to-read.md), Part I ([chapters 1 to 7](book/part1/index.md)) and [chapter 8](book/part2/ch08-capacity-and-install.md) to get a TPU and install TorchTPU. After the core, follow the order that matches the job in front of you.

=== "I am porting a model"

    You have a PyTorch model that runs on GPU and you need it to run, correctly and at a reasonable speed, on TPU.

    1. [Ch 9: Porting a model](book/part2/ch09-porting-models.md)
    2. [Ch 10: Profiling with XProf](book/part3/ch10-profiling-xprof.md)
    3. [Ch 11: The optimization playbook](book/part3/ch11-optimization-playbook.md)
    4. [Ch 23: Correctness: parity gates and numerical checks](book/part6/ch23-correctness.md)

    Done when the port passes a parity check against your GPU or CPU baseline and you can name the top item in its profile.

=== "I am serving a model"

    You need an LLM behind an endpoint on TPU, with latency and throughput you can state.

    1. [Ch 10: Profiling with XProf](book/part3/ch10-profiling-xprof.md) and [Ch 13: Sharding, meshes and collectives](book/part4/ch13-sharding-collectives.md), whose collective costs chapter 17 uses for tensor parallelism
    2. [Ch 17: Inference math](book/part5/ch17-inference-math.md)
    3. [Ch 18: vLLM-TorchTPU](book/part5/ch18-vllm-torchtpu.md), then [Ch 19: SGLang-TorchTPU](book/part5/ch19-sglang-torchtpu.md), whose radix cache llm-d's routing builds on
    4. [Ch 20: llm-d architecture](book/part5/ch20-llm-d-architecture.md) and [Ch 21: Operating llm-d](book/part5/ch21-operating-llm-d.md)
    5. [Ch 23: Correctness](book/part6/ch23-correctness.md) and [Ch 24: Performance you can defend](book/part6/ch24-performance-evidence.md)
    6. [Ch 22: Muse Glimmer 30B inference case study](book/part5/ch22-case-study-inference.md)

    Done when you can report latency and throughput from a benchmark method you can defend, against a stated SLO.

=== "I am training a model"

    You need to train or fine-tune on one host or many slices and get utilization worth paying for.

    1. [Ch 9: Porting a model](book/part2/ch09-porting-models.md) and [Ch 10: Profiling with XProf](book/part3/ch10-profiling-xprof.md)
    2. [Ch 11: The optimization playbook](book/part3/ch11-optimization-playbook.md)
    3. [Ch 13: Sharding, meshes and collectives](book/part4/ch13-sharding-collectives.md)
    4. [Ch 14: FSDP and TorchTitan](book/part4/ch14-fsdp-torchtitan.md), then [Ch 15: RL with Ray](book/part4/ch15-rl-with-ray.md) if you post-train with RL
    5. [Ch 16: Muse Glimmer 30B training case study](book/part4/ch16-case-study-training.md)
    6. [Ch 23: Correctness](book/part6/ch23-correctness.md) and [Ch 24: Performance you can defend](book/part6/ch24-performance-evidence.md)

    Done when you can compute the MFU of your run yourself and show that the loss matches a reference.

[Chapter 0](book/ch00-how-to-read.md) explains these reading orders in more detail, including what to skim when time is short.

## How this site is organized

| Tab | Use it when | What is in it |
| :- | :- | :- |
| [Book](book/index.md) | You want the full explanation, in order | 26 chapters in seven Parts, plus chapter 0 and an appendix; every chapter shows how to check its results and cites its sources |
| [Guides](guides/index.md) | You know what you want to do and need the steps | Task pages that link back to the chapter explaining the reason |
| [Reference](reference/index.md) | You need one fact: an API, a flag, a hardware number | Tables and a glossary, each row tied to a source |
| [Cheatsheets](cheatsheets/index.md) | You want a dense summary to review or print | The Golden cheatsheet (a dense quick reference by topic), per-repository sheets and printable one-page references |
| [Code](code/index.md) | You want to run something | Companion scripts with CPU and TPU paths, tests and solutions |

## Conventions and companion code

The book uses decimal GB and TB, counts work in FLOPs and rates in FLOP/s, writes TPU generations as v5e, v5p, v6e and v7x, and keeps "chip" (the physical package) apart from "device" (what PyTorch sees as one `"tpu"` device); a v7x chip exposes two devices. [Chapter 0](book/ch00-how-to-read.md#notation-and-conventions) has the full notation table.

Chapters that include code have a folder under `code/` in the [book's repository](https://github.com/ainaomotayo/torchtpu-book?utm_campaign=deveco_gdemembers&utm_source=deveco). Every script has a `--cpu-smoke` path that runs on a laptop and checks logic and shapes, and a TPU path for a Cloud TPU VM; tests run the CPU path with `pytest`. The [Code](code/index.md) tab lists them all.

Every technical claim on this site cites the public document it rests on, in the References section of the page that makes it. The concepts in Parts I, IV and V follow Google DeepMind's [How to Scale Your Model](https://jax-ml.github.io/scaling-book/?utm_campaign=deveco_gdemembers&utm_source=deveco), which is written for JAX; the chapters translate them to PyTorch and TorchTPU and link the original sections.

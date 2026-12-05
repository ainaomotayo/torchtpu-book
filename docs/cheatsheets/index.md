---
title: "Cheatsheets"
---

# Cheatsheets

Chapters explain; these pages remind. Keep one open next to the code you are writing. Every page links back to the chapter or guide that explains each item.

## Golden cheatsheet

A dense quick reference to the TorchTPU ecosystem, from TPU silicon to TorchTPU, TorchTitan, vLLM-TorchTPU, SGLang-TorchTPU and llm-d, organised by topic. Start at the [Golden cheatsheet](golden/index.md) or the [overview](golden/overview.md) of the stack.

| Page | What it covers |
| :- | :- |
| [Fundamentals](golden/fundamentals.md) | TPU hardware, the ecosystem map, glossary, CUDA to TorchTPU translation |
| [How it works](golden/how-it-works.md) | Execution modes, memory, precision, dynamic shapes, collectives, disaggregated serving |
| [Recipes](golden/recipes.md) | Setup, idioms and Hugging Face, training, serving, llm-d, model blueprints |
| [Diagnosis and evaluation](golden/diagnosis-and-evaluation.md) | Profiling, diagnostics, observability, trade-offs, validation gates |
| [Extending the stack](golden/extending-the-stack.md) | Custom kernels, compiler passes, plugins, end-to-end blueprints |
| [Reference tables](golden/reference-tables.md) | Environment variables, API matrix, llm-d API |

## Repositories

One page per repository: what it is, where things live, the entry points and commands you use, where to extend it and how to run its tests. File links go to the upstream repository.

| Page | Repository | Taught in |
| :- | :- | :- |
| [torch_tpu](repos/torch-tpu.md) | The PyTorch backend for Cloud TPU | [Part I](../book/part1/index.md), [API matrix](../reference/torch-tpu-api.md) |
| [vllm-torchtpu](repos/vllm-torchtpu.md) | vLLM platform plugin | [Chapter 18](../book/part5/ch18-vllm-torchtpu.md) |
| [sglang-torchtpu](repos/sglang-torchtpu.md) | SGLang engine fork and TPU plugin | [Chapter 19](../book/part5/ch19-sglang-torchtpu.md) |
| [torchtitan](repos/torchtitan.md) | TorchTitan with its TPU lane | [Chapter 14](../book/part4/ch14-fsdp-torchtitan.md) |
| [tpu-agent-suite](repos/tpu-agent-suite.md) | Agent skills, runtime and evals for TPU work | [Chapter 26](../book/part7/ch26-agent-workflows.md) |

## Quick reference

Printable pages, about one sheet each: dense tables and short rules. Print from the browser; navigation and the table of contents are left out.

| Page | What it covers | From |
| :- | :- | :- |
| [Execution and recompiles](quick/execution-and-recompiles.md) | Eager modes, host syncs, `dynamic`, buckets, catching recompiles | Chapters [4](../book/part1/ch04-execution-model.md), [7](../book/part1/ch07-dynamic-shapes.md) |
| [Precision](quick/precision.md) | Matmul precision modes, excess precision, mixed precision, tolerances | Chapter [6](../book/part1/ch06-numerical-precision.md) |
| [Collectives](quick/collectives.md) | Placements, ring cost formulas, mesh layout, `tpu_dist` launch and fusion modes | Chapter [13](../book/part4/ch13-sharding-collectives.md) |
| [Serving flags](quick/serving-flags.md) | vLLM-TorchTPU and SGLang-TorchTPU flags side by side, cache variables, sizing rules | Chapters [18](../book/part5/ch18-vllm-torchtpu.md), [19](../book/part5/ch19-sglang-torchtpu.md) |
| [Profiling steps](quick/profiling-steps.md) | Capturing a trustworthy XProf trace and reading it in order | Chapter [10](../book/part3/ch10-profiling-xprof.md) |

For runnable code, see [Code](../code/index.md); for complete tables of APIs and variables, see [Reference](../reference/index.md).

---
title: "Golden cheatsheet"
---

# Golden cheatsheet

A dense quick reference to the TorchTPU ecosystem, organised by topic. It covers the whole stack, from TPU silicon to TorchTPU, TorchTitan, vLLM-TorchTPU, SGLang-TorchTPU and llm-d. Keep a page open next to the chapter you are reading; the chapters carry the full explanations.

## Pages by topic

| Page | Topics | Related chapters |
| :- | :- | :- |
| [Overview](overview.md) | The stack at a glance: layers, recommended defaults, canonical repositories and documentation | [How to read this book](../../book/ch00-how-to-read.md), [The TorchTPU stack](../../book/part1/ch03-torchtpu-stack.md) |
| [Fundamentals](fundamentals.md) | TPU hardware, the ecosystem map, glossary, CUDA to TorchTPU translation | [Chapter 1](../../book/part1/ch01-tpu-hardware.md), [Chapter 2](../../book/part1/ch02-rooflines.md), [Chapter 3](../../book/part1/ch03-torchtpu-stack.md), [Hardware](../../reference/hardware.md), [Glossary](../../reference/glossary.md), [CUDA to TorchTPU](../../reference/cuda-to-torchtpu.md) |
| [How it works](how-it-works.md) | Execution modes, memory, precision, dynamic shapes, collectives, disaggregated serving | [Chapters 4 to 7](../../book/part1/index.md), [Chapter 13](../../book/part4/ch13-sharding-collectives.md), [Chapter 20](../../book/part5/ch20-llm-d-architecture.md) |
| [Recipes](recipes.md) | Setup, idioms and Hugging Face, training, serving, llm-d, model blueprints | [Part II](../../book/part2/index.md), [Part IV](../../book/part4/index.md), [Part V](../../book/part5/index.md), [Guides](../../guides/index.md) |
| [Diagnosis and evaluation](diagnosis-and-evaluation.md) | Profiling, diagnostics, observability, trade-offs, validation gates | [Part III](../../book/part3/index.md), [Part VI](../../book/part6/index.md) |
| [Extending the stack](extending-the-stack.md) | Custom kernels, compiler passes, plugins, end-to-end blueprints | [Chapter 12](../../book/part3/ch12-pallas-kernels.md), [Part VII](../../book/part7/index.md) |
| [Reference tables](reference-tables.md) | Environment variables, API matrix, llm-d API | [Reference](../../reference/index.md), [Production readiness checklist](../../book/appendix/production-readiness-checklist.md) |

The verified tables for environment variables, APIs, hardware and supported models live in the [Reference](../../reference/index.md) section.

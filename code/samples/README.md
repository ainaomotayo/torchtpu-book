# Companion code for the TorchTPU in Production series

The sample scripts of the five-part series "TorchTPU in Production: From First Tensor to Pod
Scale", published at [torchtpu-sprint-26h4](https://github.com/ainaomotayo/torchtpu-sprint-26h4)
under the Apache License 2.0. Each Python file carries the Apache 2.0 header, and `NOTICE` at the
repository root lists the files and their license. Their tests are in `tests/samples/`.

Several book chapters build smaller scripts under `code/chNN_*/` from pieces of this code. Read the
chapter's own script first; come here for the full version that accompanies each post.

| File | Post | What it shows |
| :- | :- | :- |
| `sample_01_torchtpu_execution_xprof_and_pallas.py` | [Part 1: execution modes, XProf and Pallas](https://dev.to/gde/torchtpu-performance-execution-modes-xprof-and-pallas-kernels-5995) | Environment and roofline ridge points, `(8, 128)` tile padding, the execution and precision mode benchmark, a FLUX double-stream block before and after the milestone 1 and 2 rewrites with exact parity, a fused RMSNorm + SwiGLU Pallas kernel registered through `jax_op`, a static-cache decoder with zero decode recompiles, an XProf trace, and the reusable `cpu_vs_tpu_parity()` check. |
| `sample_01_...py` (section "Part 2: Hugging Face on TorchTPU") | [Part 2: Hugging Face Transformers v5 and Diffusers](https://dev.to/gde/hugging-face-on-tpu-transformers-v5-moe-kernels-and-diffusers-20i8) | `from_pretrained(device_map="tpu")`, `generate(cache_implementation="static")`, StaticCache versus DynamicCache recompile counts, the Kernels Hub ragged-dot MoE kernel and its pure-PyTorch twin, the MoE decode weight-traffic model, column and row tensor-parallel parity, and a tensor-parallel Diffusers pipeline. |
| `sample_02_vllm_sglang_agentic_serving_and_raiden.py` | [Part 3: vLLM and SGLang serving with llm-d](https://dev.to/gde/vllm-and-sglang-on-tpu-production-serving-with-llm-d-10-57li) | Launch profiles for vllm-torchtpu and sglang-torchtpu, bucket and KV-layout arithmetic, llm-d GKE manifests, a multi-turn agentic client against a mock OpenAI-compatible server, and a CPU-versus-TPU serving parity gate. |
| `sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py` | [Part 4: TorchTitan, SimpleFSDP, Graph Trainer, Ray and GRPO](https://dev.to/gde/torchtitan-on-cloud-tpu-simplefsdp-graph-trainer-ray-and-grpo-3gg4) | Distributed setup, a compiler-visible FSDP linear, a toy decoder layer, a chunked fused soft-capped cross-entropy loss, a single-trace training step, MFU arithmetic and a Ray GRPO loop. |
| `agent_suite/` | [Part 5: TPU Agent Suite](https://dev.to/gde/tpu-agent-suite-onboard-profile-and-tune-pytorch-on-cloud-tpu-49ih) | The onboard, parity, profile, roofline and kernel ladder: request payloads validated against the vendored tpu-agent-suite 0.7.0 schemas (`schemas/NOTICE.md`), and a driver that runs the CPU-checkable half of each step by importing the three samples. |

## Run on a CPU

From the repository root, with the book's virtual environment:

```bash
python code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py --cpu-smoke
python code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py --hf-cpu-smoke
python code/samples/sample_02_vllm_sglang_agentic_serving_and_raiden.py --cpu-smoke
python code/samples/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py --cpu-smoke
python code/samples/agent_suite/run_workflow.py --cpu-smoke
python code/samples/agent_suite/base_kernel.py

pytest tests/samples -q
```

Optional libraries: tests that need `jax` (the Pallas kernel in interpret mode) or `transformers`
skip when the library is missing; the schema tests need `jsonschema`, which is in
`requirements.txt`. The TPU paths (`--all`, `--hf-generate MODEL_ID`, `--tpu`) need a TPU VM with
TorchTPU installed; each script's docstring lists them.

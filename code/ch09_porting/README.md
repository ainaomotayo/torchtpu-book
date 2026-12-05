# Chapter 9 companion code: porting a model

Code for [chapter 9](../../docs/book/part2/ch09-porting-models.md). Every script has a `--cpu-smoke`
mode that runs on a laptop and says what it does and does not check there.

| File | What it does |
| :- | :- |
| `port_checklist.py` | Static scanner for porting hazards: `.cuda()` and `"cuda"` devices, `torch.cuda.*` calls (with their `torch.accelerator` / `torch.tpu` replacements), `"nccl"`, CUDA environment variables, `torch.compile` without `backend="tpu"` or with `dynamic=True`, host syncs in loops, `if` on a tensor reduction, data-dependent shapes, tensors grown by `torch.cat` in a loop, `num_workers > 0`, `"high"` / `"highest"` matmul precision, and `einops.rearrange` QKV splits. Pure Python (`ast`), never imports the code it scans or torch. |
| `port_model.py` | Ports a small transformer block and runs the three checks from the chapter: parity of outputs and gradients against a CPU float32 reference (and proof that the gate fails on a 1% weight bug), no recompiles after warm-up (a counting backend plus `torch.compiler.set_stance("fail_on_recompile")`), and warm step time against a baseline. |
| `hf_generate.py` | Hugging Face Transformers: `from_pretrained(device_map="tpu")`, `generate(cache_implementation="static")`, StaticCache versus DynamicCache compile counts, logits parity, and the Kernels Hub MoE kernel (`tengomucho/ragged-dot-tpu`) with a pure-PyTorch twin registered through the same `ALL_EXPERTS_FUNCTIONS` path. |
| `moe_tp.py` | The arithmetic: a ragged dot (grouped matmul) reference that compiles once for every routing, the MoE decode weight-traffic model, and colwise + rowwise tensor parallelism with one all-reduce. |
| `diffusers_tp.py` | Diffusers on one chip (eager, then `pipe.transformer.compile(backend="tpu", fullgraph=True, dynamic=False)`) and across chips with `TensorParallelConfig`; the CPU path checks the TP pre-flight rules. |
| `fixtures/` | `before_port.py` (one of each hazard) and `after_port.py` (the same script ported) for the scanner. They are not meant to run. |

```bash
# Anywhere (laptop, CI)
python code/ch09_porting/port_checklist.py --cpu-smoke
python code/ch09_porting/port_checklist.py path/to/your_model/          # your own code
python code/ch09_porting/port_model.py --cpu-smoke
python code/ch09_porting/moe_tp.py --cpu-smoke
python code/ch09_porting/hf_generate.py --cpu-smoke     # needs transformers>=5.16.1, else it skips
python code/ch09_porting/diffusers_tp.py --cpu-smoke
pytest tests/ch09 -q

# On a TPU VM with TorchTPU (and: pip install "transformers>=5.16.1" accelerate kernels diffusers
#   --extra-index-url https://download.pytorch.org/whl/cpu)
python code/ch09_porting/port_model.py --json port_report.json
python code/ch09_porting/hf_generate.py --model Qwen/Qwen3.5-9B
python code/ch09_porting/hf_generate.py --model Qwen/Qwen3-30B-A3B-Instruct-2507 --hub-moe-kernel
python code/ch09_porting/diffusers_tp.py --model stabilityai/stable-diffusion-3.5-medium --one-chip
eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
torchrun --nproc_per_node=$WORLD_SIZE code/ch09_porting/diffusers_tp.py \
    --model Qwen/Qwen-Image-2.1 --transformer-class QwenImage21Transformer2DModel --heads 32
```

Exit codes: `port_checklist.py` exits 1 when there is an error finding (or a warning, with
`--strict`) and 2 when a file does not parse; `port_model.py` exits 1 when a check fails. Put the
scanner in CI with `--strict` once a port is done, so CUDA-only calls do not creep back in. Silence
a reviewed line with a trailing `# port: ok` comment.

Notes:

- On a CPU, `port_model.py` compares the CPU with itself and compiles with the `"eager"` backend,
  so its parity is exact and its timings mean nothing. It checks that the gates work. The step-time
  check is enforced only on a TPU.
- Parts of `hf_generate.py`, `moe_tp.py` and `diffusers_tp.py` derive from the sample code in
  [`code/samples`](../samples/) (Apache 2.0; see `NOTICE`). They target transformers 5.16.1,
  diffusers 0.43.0 and kernels 0.19.1. `from_pretrained(..., device_map=...)` needs
  `accelerate` in transformers 5.16.1, and `TensorParallelConfig` needs a Diffusers release newer
  than 0.37.
- The TPU figures quoted in the chapter come from the documentation and posts it cites. Run the
  scripts on a TPU VM for your own numbers.

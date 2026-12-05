# Chapter 11 companion code: the optimization playbook

Code for [chapter 11](../../docs/book/part3/ch11-optimization-playbook.md): a small model in two
versions, and a script that walks the playbook's ladder one change at a time, checking parity before
it believes any measurement.

| File | What it does |
| :- | :- |
| `naive.py` | `ModelConfig`, `NaiveBlock`, `Model`, `naive_model`, `train_step`, `train`. A pre-norm transformer block (RMSNorm, fused QKV projection, rotary embedding, SDPA, GELU MLP) with three habits the playbook removes: a Q/K/V split that moves the Q/K/V axis to the front (a layout copy in backward), a rotary embedding built from 2x2 rotation matrices, and a loop that reads the loss with `.item()` every step. |
| `optimized.py` | `OptimizedBlock` (a `NaiveBlock` subclass, same parameters), `optimized_model`, `rope_table_compact`, `apply_rope_compact`, `compile_model`, `train`. The zero-copy split (`.view()` + `torch.unbind(dim=2)`) and the compact `[cos, sin]` rotary embedding, each behind its own switch; `torch.compile(..., backend="tpu", dynamic=False)`; a loop that reads the loss every N steps. |
| `compare.py` | The ladder: baseline, sync every 10, compile, zero-copy QKV, compact RoPE. Every rung starts from the baseline's weights and batches and must match its loss curve and final weights before its step time is reported. |

```bash
python code/ch11_optimize/compare.py --cpu-smoke     # any machine, a few seconds, ends "cpu-smoke: OK"
pytest tests/ch11 -q

# On a TPU VM with TorchTPU (bf16, hidden 1024, 8 heads, seq 1024 by default)
python code/ch11_optimize/compare.py
python code/ch11_optimize/compare.py --profile-dir /tmp/ch11_traces   # plus one XProf trace per rung
xprof --logdir=/tmp/ch11_traces --port=6006
```

What each path measures:

- **CPU smoke.** `torch.profiler` with the CPU activity counts, per training step, the aten ops
  dispatched, the layout copies (`aten::clone` called by `aten::reshape` or `aten::contiguous`) and
  the bytes they write, and the host reads of the loss (each wrapped in
  `torch.profiler.record_function("host_read:loss")`). A counting `torch.compile` backend runs the
  captured graph as is and counts compiles, so the compiled rungs can show that they compile once.
  Parity uses float32 `assert_close`; on a CPU every rung matches the baseline exactly.
- **TPU.** bf16 weights on `torch.device("tpu")`. Each rung's mean step time follows the FLUX case
  study's method: warm-up steps, then timed steps dispatched back to back, one
  `torch.accelerator.synchronize()` after the last, profiler off. Parity uses bf16 tolerances,
  because a compiled program may round in a different order from eager. `--profile-dir` captures a
  short trace per rung with `TpuProfilerConfig` (chapter 10) so you can confirm in XProf that the
  targeted signature (the `copy` op, the gap after each step) is gone.

Notes:

- **The CPU step times are not the result.** On a CPU every rung takes about the same time; there is
  no dispatch gap to close and no tiled layout to copy into. What carries over is the evidence that
  each change did what it claims: the host reads per step fall from 1 to 0.1, the compiled rungs
  compile once, the layout copies fall from one per block to none, the rotary table halves.
- **The compact rotary embedding dispatches more eager ops on a CPU, not fewer.** Its gain on a TPU
  comes from fusing the elementwise rotation into its neighbours under compilation; the FLUX case
  study measured it only in the compiled block (159.08 ms to 153.60 ms). The script prints the op
  counts anyway, as a reminder that a count is not a speedup.
- **Sources of the techniques.** The two rewrites are the FLUX case study's Milestones 1 and 2
  ([FLUX optimization](https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_flux.md)); `dynamic=False` and reading the loss every N steps are
  from the TorchTitan TPU optimization guide (sections 4 and 6). TorchTitan compiles per
  transformer block; for this two-block model, compiling the model is the same region.
- **Alignment and precision checks.** The script reports any `nn.Linear` dimension that is not a
  multiple of 128 (try `--hidden 192`), and the global float32 matmul precision (1, 3 or 6 bf16 MXU
  passes for `"medium"`, `"high"`, `"highest"`; book chapter 6).

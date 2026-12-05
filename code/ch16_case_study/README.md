# Chapter 16 companion code: Muse Glimmer 30B training case study

Code for [chapter 16](../../docs/book/part4/ch16-case-study-training.md): the back-of-envelope
worksheet for the Muse Glimmer 30B FSDP example on one v7x host, and the MFU arithmetic that
reproduces Google's published figures for it.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `mfu.py` | `mfu(tokens_per_s, params, peak_flops)`: the 6N approximation (6 FLOPs per parameter per token, attention and recomputation left out), wrapping `mfu` from `code/ch14_fsdp/fsdp_memory.py`; `mfu_forward_only` (2N, for prefill); `mfu_interval` and `consistent` for checking a figure quoted with rounding | `python mfu.py --cpu-smoke` reproduces the six MFU figures in the TorchTPU announcement post (training and prefill) from their throughputs; `python mfu.py --tps 5600` computes one | Pure arithmetic: feed it your measured tokens per second |
| `estimate.py` | `param_counts`, `memory_per_device`, `torchtitan_flops_per_token`, `matmul_flops_per_token_executed`, `comm_per_step` (chapter 13's ring model), `step_estimate`, the published figures (`PUBLISHED_6N`, `PUBLISHED_TT`, `RECIPE_README`) and `llama3_405b_mfu` | `python estimate.py` prints the chapter's worksheet: parameters, memory per device, FLOPs, collective time and step time, then every published MFU on both conventions; `--cpu-smoke` adds the consistency checks and ends `cpu-smoke: OK` | None needed |

```bash
python code/ch16_case_study/estimate.py --cpu-smoke
python code/ch16_case_study/mfu.py --cpu-smoke
pytest tests/ch16 -q
```

Notes:

- **Which parameters count.** `param_counts()["active"]` (26,509,949,440) is every parameter except
  the embedding table, which is a lookup, not a matmul; the LM head is not tied to it and does count.
  With that N, 6N reproduces every training figure in the announcement post and 2N every prefill
  figure. Counting the embedding (27.85B) gives 40.2 to 40.9% for the "38%" row, which does not.
- **Two conventions.** The announcement post's numbers fit 6N. TorchTitan's logged TFLOPS and MFU add
  attention: `6 * n_heads * (d_qk + d_v) * min(seq, window)` per layer, so the 39 sliding-window
  layers count 2,048 attended tokens and the 13 global layers the full sequence.
  `torchtitan_flops_per_token(seq_len=16384)` is 173.45 GFLOP and reproduces the TorchTitan recipe's
  562.8 TFLOPS and 48.8% per device. Compare runs only on one convention.
- **Per device or per chip.** The case study quotes TPS per rank (per device); the announcement post
  per chip. A v7x chip is two devices; divide by the matching peak (1,153.5 or 2,307 TFLOP/s).
- **What the memory estimate assumes.** bf16 weights, gradients and AdamW moments (8 bytes per
  parameter), because the example sets `torch.set_default_dtype(torch.bfloat16)`; fp32 layer norms;
  the embedding, LM head and norms replicated on every device (they are not in the example's list
  of FSDP-sharded weights). It counts the 52 checkpointed layer inputs, one gathered layer and one
  4,096-token logits chunk. It does not count the recomputed layer's intermediates, attention
  scores or allocator overhead; compare it with a memory profile, not with the HBM size.
- **What the collective estimate assumes.** A one-way ring over the 8 devices at 90 GB/s per link
  (a 2x2x1 host has no wraparound), and the same with the two chiplets of a chip sharing their
  links (45 GB/s). Both are pessimistic: they ignore the faster die-to-die link inside a chip.

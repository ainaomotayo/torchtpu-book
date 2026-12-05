# Chapter 17 companion code: inference math

Code for [chapter 17](../../docs/book/part5/ch17-inference-math.md): parameter counts, KV cache
bytes, and floors for prefill and decode time on a TPU device, from the roofline model of the
scaling book's Parts 4 and 7.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `kv_cache.py` | `kv_bytes(layers, kv_heads, head_dim, seq, batch, bytes_per_el=2)`, `model_kv_bytes` (sliding-window layers capped at the window), `kv_heads_per_device`; `param_counts`, `weight_bytes_per_step`, `weight_bytes_resident`; `decode_step_time(params_bytes, kv_bytes, hbm_bw)`, `decode_step_time_general`, `prefill_time`, `prefill_attention_flops`; `max_batch`, `activation_bytes`; `tp_allreduce_time`, `tp_decode_step`; LLaMA 2-13B and Muse Glimmer 30B configs | `python kv_cache.py --cpu-smoke` prints the chapter's numbers and checks them, ending `cpu-smoke: OK`; `--model muse-glimmer-30b --batch 1 --context 27 --measured-tpot-ms 23.58` predicts one configuration and compares a measurement | `python kv_cache.py --tpu` streams 16 bf16 `[8192, 8192]` weights through a small token batch on the attached device and reports the fraction of peak HBM bandwidth reached |

```bash
python code/ch17_inference_math/kv_cache.py --cpu-smoke
pytest tests/ch17 -q
```

Notes:

- **K and V are both counted.** `kv_bytes` is `2 * layers * kv_heads * head_dim * seq * batch * bytes_per_el`;
  the 2 is K plus V. Pass the number of KV heads (GQA and MQA have fewer than query heads) and
  `bytes_per_el=1` for an fp8 cache. No page rounding, padding or layout overhead is included, so an
  engine's pool holds a little less than this predicts.
- **Which weights a step reads.** Every parameter except the embedding table, which is a lookup of
  one row per token (`param_counts(m)["active"]`). The table still occupies HBM
  (`weight_bytes_resident`). With tied embeddings the table is the LM head and is read.
- **What the time functions are.** Lower bounds with perfect overlap of HBM reads and compute.
  `decode_step_time` is the memory-bound floor (weights plus the batch's KV, over bandwidth), the TPOT
  floor for small batches; `decode_step_time_general` lets the weight matmuls become compute-bound at
  large batches; `prefill_time` is the TTFT floor of a request that waits for nothing. A measured
  step belongs above them. Below them means a wrong input: per chip mixed with per device on v7x
  (two devices per chip), or the wrong dtype.
- **Device figures** are per PyTorch device and match chapter 2 (`code/ch02_rooflines/roofline.py`);
  the tests check that they agree. HBM capacity is chapter 1's (96 GiB per v7x device).
- **Hand-checked numbers** in `tests/ch17/test_kv_cache.py`: LLaMA 2-13B at 819,200 bytes per token and
  6,710,886,400 bytes per 8,192-token sequence; all six rows of the scaling book's LLaMA 2-13B
  step-time table (4.98 ms to 249.09 ms); Muse Glimmer 30B at 53,248 bytes per token, 136,314,880
  bytes per 4,096-token sequence with its windowed layers, 27,854,780,928 parameters (chapter 16) and
  a 14.37 ms decode floor on one v7x device against the case study's measured 23.58 ms.
- **The TPU path** times eager matmuls after a warm-up, synchronizing with
  `torch.accelerator.synchronize()` as chapter 2 does. It picks the bandwidth from
  `torch.tpu.get_device_properties(0).name` (experimental in TorchTPU 0.2.0) and stops on a chip it
  has no figure for.

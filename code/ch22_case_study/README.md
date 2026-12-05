# Chapter 22 companion code: Muse Glimmer 30B inference case study

Code for [chapter 22](../../docs/book/part5/ch22-case-study-inference.md): the estimates the
chapter makes before reading the case study's measurements, and the ratios it derives from the
case study's published benchmark table, each checked against the source's own rounding.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `analysis.py` | Estimates from the model's shape on one v7x device, built on chapter 17's helpers (`code/ch17_inference_math/kv_cache.py`): `resident_weight_bytes`, `state_dict_tensors`, `static_cache_bytes`, `dynamic_cache_bytes`, `decode_floor_s`, `prefill_floor_s`, `tp2_decode_floor_s`. The published table (`STATIC_DECODE_MS`, `DYNAMIC_DECODE_MS`, the prefill times and the quoted averages) and `ratios()`, `checks()`, `steady_first_step`, `warmup_steps`, `parse_log`, `summarize_run` | `python analysis.py --cpu-smoke` prints the worksheet and every check, ending `cpu-smoke: OK` | Run the case study notebook on a TPU, save what it prints, then `python analysis.py --log run.txt` computes the same ratios for your run |

```bash
python code/ch22_case_study/analysis.py --cpu-smoke
pytest tests/ch22 -q
```

Notes:

- **What is reproduced.** The table's two averages (23.58 ms over steps 2 to 20, 24.17 ms over
  steps 4 to 20), the steady windows and the number of compiling calls (found from the data: any
  call slower than 10 times the median step), the six rounded figures in the prose under the table,
  "~55.7 GB" and "~9.3 GB" of weights, "627 tensors" and "~2.7 GB" for the embedding and LM head.
  The companion tests (`tests/ch22/test_analysis.py`) assert each of these figures.
- **What is estimated.** Floors, not predictions: the decode floor is the weight read plus the KV
  read over peak HBM bandwidth (14.37 ms on one device), the prefill floor of the 7-token prompt is
  the same weight read (its intensity is 7 FLOPs per byte, far below the ridge), and the TP=2 floor
  uses chapter 17's ICI ring model for the all-reduces, which is pessimistic for the die-to-die link
  inside a chip.
- **Per device or per chip.** The source says "a single TPU v7x chip"; the notebook allocates on one
  `torch.device("tpu")`. The estimates use one device's bandwidth, as chapter 17 does, and report
  the per-chip reading next to it.
- **StaticCache length.** `max_cache_len` is `prefill_seq_len + num_decode_steps` and the notebook
  sets `prefill_seq_len` to the prompt's length, 7, so the cache holds 27 positions (1.4 MB). The
  `Config` default of 128 would give 148; the floor is 14.37 ms at either length.
- **Log format.** `parse_log` reads the lines `model_generate` prints:
  `{prefix}Prefill done in {ms:.2f} ms` and `{prefix}Decode Step {k}/{n}: {ms:.2f} ms`, grouped by
  prefix (`[StaticCache, dynamic=False] `, `[DynamicCache, dynamic=None] `).

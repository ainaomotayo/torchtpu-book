# Chapter 24 companion code: performance evidence

Code for [chapter 24](../../docs/book/part6/ch24-performance-evidence.md): the statistics that turn
step timings into a steady-state number, a fair comparison of two configurations, goodput, and a
benchmark report that refuses to print a number without its provenance. It reuses earlier
chapters' helpers instead of restating them: nearest-rank percentiles and the SLO verdict from
chapter 21 (`code/ch21_operating/slo_check.py`), MFU from chapter 16 (`code/ch16_case_study/mfu.py`)
and chapter 14 (`code/ch14_fsdp/fsdp_memory.py`), the roofline estimate from chapter 2
(`code/ch02_rooflines/roofline.py`), and device detection and synchronization from chapter 10
(`code/ch10_profiling/capture.py`).

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `bench.py` | `steady_state(times, warmup)` (n, mean, std, p50, p90, p99, min, max, cv; `ValueError` if `warmup >= len(times)`); `warmup_steps(compile_counts)` and `warmup_overhead(times, n)` (TorchTPU perflab's rules); `slow_prefix(times)`; `naive_throughput` and `steady_throughput`; `compare(baseline_runs, candidate_runs, tolerance=0.05)`; `goodput(records, duration_s, ttft_slo_ms, tpot_slo_ms)`; `time_steps(step, steps, sync)` | `--cpu-smoke` applies them to published timings (the Muse Glimmer 30B training log and decode table, the FLUX step means) and times a small CPU matmul; ends `cpu-smoke: OK` | No flag: times a compiled bf16 matmul per step on the TPU, finds the warm-up, prints the steady-state statistics and the ratio to chapter 2's roofline bound. Exits 2 if no TPU is found |
| `report.py` | Renders a Markdown benchmark report from a JSON spec in which every field is `{"value", "source"}`; refuses a spec with a missing field or an unsourced one; lists unknown values as gaps and flags short windows, single runs, MFU above 1 and stopwatch throughput | `--cpu-smoke` renders `examples/glimmer_training.json` (every field sourced) and `examples/serving_synthetic.json` (chapter 21's synthetic fixture), then shows a broken spec refused | Pure arithmetic on a spec you fill from your own run |
| `examples/` | The two specs above | used by the smoke path and tests | copy one and replace every value and source |

```bash
python code/ch24_evidence/bench.py --cpu-smoke
python code/ch24_evidence/report.py --cpu-smoke
pytest tests/ch24 -q

# Your own run:
python code/ch24_evidence/report.py my_run.json -o my_run.md
# On a TPU VM with TorchTPU installed:
python code/ch24_evidence/bench.py --m 4096 --k 4096 --n 4096 --steps 50
```

Notes:

- **Percentiles are nearest-rank.** p99 of 19 values is the largest one. That is chapter 18's and
  chapter 21's rule, and the reason a p99 from a short window is not a tail estimate: it is the worst
  step you happened to see. Report n next to every percentile.
- **Throughput uses the mean, latency the percentiles.** Tokens per second over a window is total
  work over total time, which is tokens per step over the mean step time. A median step time gives
  a different number whenever the window has slow steps; the report prints both the mean and the
  percentiles so a reader can see the difference.
- **`compare` combines two vLLM-TorchTPU gates.** vLLM-TorchTPU's performance gate
  (`check_regression.py --mode perf`, described in the
  [Benchmarking & Evaluation Guide](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/benchmarking/)) compares a run with a baseline at a flat 5% tolerance. Its
  accuracy gate widens the tolerance to `1.645 * hypot(se_baseline, se_run)` when standard errors are
  known. `compare` applies that second form to repeated performance runs, so that a speedup must
  clear both 5% and the measured run-to-run noise. With one run per side it falls back to the flat
  tolerance and says the variance is unknown.
- **Goodput.** `goodput()` counts completed requests per second whose TTFT and TPOT both meet
  their SLOs. Google's ML Goodput Measurement library, named in the TorchTitan integration
  post, measures something else: how much of a training job's chip time becomes preserved progress.
- **The serving example is synthetic.** Its records are chapter 21's fixture and its duration is a
  fixture value. It shows the shape of a serving report, not a measurement.
- **Older Python.** The code uses `X | None` annotations under `from __future__ import annotations`,
  like the rest of the book's code; it was run with Python 3.12.

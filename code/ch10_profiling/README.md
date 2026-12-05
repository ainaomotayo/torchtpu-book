# Chapter 10 companion code: profiling with XProf

Code for [chapter 10](../../docs/book/part3/ch10-profiling-xprof.md): capture a profile of a small
training loop with `torch.profiler`, then read it in the chapter's order (step time, idle time, top
ops, bound type).

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `capture.py` | `make_workload`, `capture`, `wall_clock_steps`, `find_chrome_traces`, `find_xplanes`, `load_events`, `self_times`, `summarize_events` / `summarize_trace`, `matmul_shape`, `matmul_intensity`, `bound_type`, `tpu_profiler_config` | `--cpu-smoke` captures three traces with the CPU activity only: a step with a 5 ms host-side input stall, the same step without it, and a compiled model whose first (compiling) step is captured by mistake. It reads each Chrome trace, prints the four reading steps, and checks: the trace holds the steps requested, the steady-state median matches an unprofiled wall-clock run within 30%, the idle share and step time fall after the fix, and the captured warm-up step is flagged as an outlier. Ends `cpu-smoke: OK`. | No `--cpu-smoke`: the same capture with the CPU and TPU activities and `TpuProfilerConfig(host_tracer_level=2, device_tracer_level=1, python_tracer_level=0, run_dir=...)`, bf16 weights, optional `--compiled` (`backend="tpu"`), `--worker-rank`, `--v7x-counters` (Ironwood only) and `--host-stall-ms`. Prints the device-time table, checks that an `.xplane.pb` file was written, summarizes the host side of the Chrome trace, and tells you to open the directory with `xprof --logdir`. Exits 2 with a message if no TPU is found. |

```bash
python code/ch10_profiling/capture.py --cpu-smoke
pytest tests/ch10 -q

# On a TPU VM with TorchTPU and PyTorch 2.12 or newer
pip install "setuptools<81"
pip install xprof tensorboard
python code/ch10_profiling/capture.py --log-dir /tmp/profiler_output --steps 5 --compiled
xprof --logdir=/tmp/profiler_output --port=6006
```

Notes:

- **What the CPU smoke can and cannot show.** On a CPU the Chrome trace is the whole profile, so the
  script can compute idle time and self time from it. On a TPU the device rows live in the
  `.xplane.pb` file, which only XProf reads; the script checks that the file exists and leaves
  device idle time and the Op Profile to XProf. The reading order is the same.
- **Step labels are yours.** Without a `schedule`, `torch.profiler` does not mark steps, so every
  step is wrapped in `torch.profiler.record_function("train_step#<i>")`. The summary finds steps by
  that prefix and says so when it finds none.
- **Warm-up runs outside the profiler.** `capture()` runs the warm-up steps before entering
  `torch.profiler.profile`. `include_warmup=True` is there to show the mistake, not to use.
- **The host stall is a stand-in.** `host_stall_ms` sleeps at the start of each step. It plays the
  part of synchronous input preparation, the "data loading, Python overhead" row of the TorchTPU
  guide's red-flag table; the guide's fix is to prefetch, which here is stall 0.
- **Bound type uses chapter 2's ridges.** `matmul_intensity` is $2MKN$ over the bytes of both inputs
  and the output. The report evaluates the largest matmul's shape in bf16 against about 560 FLOPs
  per byte (v6e) and 313 (v7x). It is a statement about the shape, not a measurement of the CPU.
- **Only documented TPU APIs.** `torch.tpu.profiler.TpuProfilerConfig` is the one public
  `torch.tpu.profiler` API in the TorchTPU API reference; its fields, defaults and the v7x counter
  options come from the TorchTPU guide
  [Performance profiling with XProf](https://github.com/google-pytorch/torch_tpu/blob/main/docs/performance_profiling_with_xprof.md).
  `worker_rank` is in the current repository guide and not in the 0.2.0 documentation.

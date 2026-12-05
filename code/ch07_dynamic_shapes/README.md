# Chapter 7 companion code: dynamic shapes and recompilation

Code for [chapter 7](../../docs/book/part1/ch07-dynamic-shapes.md): choosing buckets and measuring
their padding cost, a model of the bucket bounds TorchTPU's bounded dynamism uses, a static KV cache
that never changes shape, and recompile counting with `torch.compile`.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `bucketing.py` | `bucket_for(n, buckets)`, `padding_waste(lengths, buckets)`, `buckets_used`, `power_of_two_buckets`, `linear_buckets`, `pad_to_bucket`, `tradeoff`, `bounded_dynamism_buckets`, `CompileCounter`, `dynamo_unique_graphs`, `count_growing_cat`, `StaticKVCache`, `static_cache_run`, `bucketed_requests`, `fail_on_recompile_demo` | `--cpu-smoke` maps lengths to buckets, prints padding waste against the number of compiled shapes for four bucket sets over a synthetic length distribution, prints the bucket bounds the docs' rules give, counts Dynamo compilations for a growing `torch.cat` cache (`dynamic=False`, `dynamic=None`, `mark_dynamic`), a static cache and bucketed requests, checks that the static cache matches the growing cache numerically, and shows `fail_on_recompile` turning a recompile into an error. | No `--cpu-smoke`: reruns the documentation's decode loop on the TPU with `backend="tpu"` under `dynamic=False`, `dynamic=None` and `mark_dynamic(kv, 2, min=16, max=128)`, prints per-step latency and Dynamo's compile count for each, and checks that steps 4 onward under `dynamic=None` stay flat. Exits 2 with a message if no TPU is found. |

```bash
python code/ch07_dynamic_shapes/bucketing.py --cpu-smoke
pytest tests/ch07 -q

# On a TPU VM with TorchTPU installed
python code/ch07_dynamic_shapes/bucketing.py
```

`bucket_for(n, buckets)` returns the smallest bucket at or above `n`. It raises `ValueError` when
`buckets` is empty, not strictly increasing or not positive integers, when `n` is negative, and when
`n` is larger than the largest bucket: a request that fits no compiled shape is an error to handle
(reject, split or add a bucket), not something to round silently.

`padding_waste(lengths, buckets)` is `sum(bucket - n) / sum(bucket)`: the share of the padded slots
that hold padding. Compute and HBM scale with the bucket, not with the real length, so it is also
the share of that work spent on padding.

Notes:

- **CPU counts are Dynamo counts.** `CompileCounter` is a `torch.compile` backend that counts the
  graphs Dynamo hands it and delegates to `"eager"` (or `"tpu"`). It also reads
  `torch._dynamo.utils.counters["stats"]["unique_graphs"]` when the build has it. Dynamo's guards
  are the same on any device, so the `dynamic=False` count (one per step) and the static cache count
  (two) carry over to the TPU. The CPU `dynamic=None` count is 2, not 3: the third compile in the
  docs' TPU run is TorchTPU compiling the bucket again for the padded output layout, which the CPU
  does not have. A backend's internal compiles (per bucket, or for a new on-device layout) are not
  graph captures, so Dynamo-level counts can undercount them; on a TPU, per-step latency is the
  ground truth.
- **`bounded_dynamism_buckets` is a model of the documented rules, not TorchTPU's code.** It takes
  the constant output offset `c` as 0 and ignores the `2 * S` fallback the docs use when shape
  constraints from `reshape` or `view` rule the buckets out.
- **Configuration.** TorchTPU reads `num_dynamic_buckets` (1 to 8, default 1) and `bucket_size`
  (default 128) from `torch.compile(..., options={...})`, per the backend's docstring in
  [`src/torch_tpu/_internal/compile/_backend.py`](https://github.com/google-pytorch/torch_tpu/blob/main/src/torch_tpu/_internal/compile/_backend.py). The dynamic shapes page names both
  settings and their defaults but shows no configuration call, so treat the `options` spelling as
  version-specific.
- **`dynamic=None` must be explicit on TPU.** When a TPU backend is used and `dynamic` is not
  passed, TorchTPU sets `dynamic=False` ([`src/torch_tpu/_loader.py`](https://github.com/google-pytorch/torch_tpu/blob/main/src/torch_tpu/_loader.py), and the
  [Muse Glimmer inference case study](https://github.com/google-pytorch/torch_tpu/blob/main/docs/case_studies_muse_glimmer_30b_inference.md)). `dynamic=True` raises `NotImplementedError`.
- **The synthetic lengths are not a workload.** `synthetic_lengths()` draws 2,000 lengths
  log-uniformly between 16 and 2,048 with a fixed seed, to show the shape of the trade-off. Measure
  your own length histogram before choosing buckets.
- The static cache follows the rules of the documentation's `StaticCache` and of
  `StaticCacheAutoregressiveDecoder` in the
  [TorchTPU performance sample code](https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_01_torchtpu_execution_xprof_and_pallas.py):
  preallocated buffers, the fill level as a 0-D tensor, `index_copy_` writes and a mask instead of
  a slice.

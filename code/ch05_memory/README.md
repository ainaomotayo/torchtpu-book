# Chapter 5 companion code: memory model

Code for [chapter 5](../../docs/book/part1/ch05-memory-model.md): tile padding arithmetic, the
memory model documentation's view decomposition example, a copy counter for HLO dumps, and TPU
probes that show which layout XLA chose and how much HBM a clone, a full write and a partial write
really use.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `padding.py` | `padded_shape(shape, dtype_bytes)`, `padding_overhead(shape, dtype_bytes)`, `utilization`, `padded_bytes`; `decompose_doc_example()`; `count_copy_ops(dump_dir)` | `--cpu-smoke` prints the padding table for the chapter's shapes, runs the six view decomposition steps and checks them against `as_strided`, and tests the copy counter on a synthetic dump. `--shape 20,200 --dtype-bytes 4` prints one shape and runs anywhere. | No flag: prints the layout XLA chose for five tensors (`torch.tpu.get_device_layout_if_materialized`) next to the model's prediction, then peak and held HBM for `clone`, `clone` plus a write, a whole-tensor in-place op, a one-row write, and a one-row write with a live view. Exits 2 with a message if no TPU is found. |

```bash
python code/ch05_memory/padding.py --cpu-smoke
python code/ch05_memory/padding.py --shape 4097,4097 --dtype-bytes 4
pytest tests/ch05 -q

# On a TPU VM with TorchTPU installed:
python code/ch05_memory/padding.py
XLA_FLAGS="--xla_dump_hlo_as_text --xla_dump_to=/tmp/ch05_dump" python my_step.py
python -c "import sys; sys.path.insert(0, 'code/ch05_memory'); import padding; print(padding.count_copy_ops('/tmp/ch05_dump'))"
```

Notes:

- **The tiling rule is a model, not a readout.** The last two dimensions are padded to whole tiles
  of (8 * 4 / dtype_bytes, 128) elements: (8, 128) for 4-byte types, (16, 128) for 2-byte types,
  (32, 128) for 1-byte types. Other element sizes raise `ValueError` because the model has no rule
  for them. XLA chooses the real layout, and for narrow types the tile it uses in HBM can differ
  from the packed tiles above; the TPU path prints it so you can compare.
- `padding_overhead` is padded bytes over logical bytes, minus one. `utilization` is its inverse
  view: logical over padded. (20, 200) float32 gives 53.6% overhead and 65.1% utilization.
- `count_copy_ops` counts HLO `copy` instructions in `*after_optimizations.txt` files. It is a
  heuristic for comparing two versions of a step, not a full account: a fused relayout may not
  appear as a separate `copy`. Confirm with XProf's Op Profile.
- The memory probes use only Stable `torch.accelerator` functions. On TorchTPU,
  `memory_allocated` reports PjRt's bytes in use plus bytes reserved, and `empty_cache` does nothing
  ([`csrc/eager/tensor_to_buffer.cc`](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/eager/tensor_to_buffer.cc)). The probe prints ratios to one base tensor and the
  behaviour the memory model documentation describes; it does not assert, because donation is
  best effort.
- `torch.tpu.get_device_layout_if_materialized` and `torch.tpu.eager_mode` are Experimental in
  [TorchTPU Public APIs](https://github.com/google-pytorch/torch_tpu/blob/main/docs/public_apis.md).

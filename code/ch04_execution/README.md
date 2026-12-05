# Chapter 4 companion code: execution modes

Code for [chapter 4](../../docs/book/part1/ch04-execution-model.md): one small model (a stack of
identical pre-norm MLP blocks) run under each TorchTPU execution mode, with a step that contains a
host sync and the same step rewritten with `torch.where`.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `modes.py` | Times both step versions under Strict, DeferAndFuse, Debug (opt in) and `torch.compile`; counts Dynamo graphs and the modules XLA compiled; checks parity between modes | `--cpu-smoke` prints how each mode is selected, runs the model eagerly on the CPU, shows that the `if` and `torch.where` versions give identical results on both branches, counts the Dynamo graphs each version produces (the `if` splits the graph) and shows a recompile per new batch size with `dynamic=False` | No flag: one subprocess per mode and step version, each started with the mode's environment variable and its own `XLA_FLAGS` HLO dump; prints first-call and steady-state times, Dynamo graph counts, XLA module counts and parity against Strict. `--in-process` switches modes with `torch.tpu.set_eager_mode` instead. Exits 2 with a message if no TPU is found. |

```bash
python code/ch04_execution/modes.py --cpu-smoke
pytest tests/ch04 -q

# On a TPU VM with TorchTPU installed:
python code/ch04_execution/modes.py                               # strict, defer_and_fuse, compiled
python code/ch04_execution/modes.py --modes strict,debug          # Debug mode is slow on purpose
python code/ch04_execution/modes.py --in-process --out-dir /tmp/ch04
```

Notes:

- Mode selection follows the [TorchTPU API Reference](https://github.com/google-pytorch/torch_tpu/blob/main/docs/api_reference.md): `TORCH_TPU_DEFER_AND_FUSE=1` and
  `TORCH_TPU_LAUNCH_BLOCKING=1` set the default eager mode and are read once, when the backend
  initializes during `import torch`. That is why the default run starts one process per mode. Inside
  a process, `torch.tpu.set_eager_mode(torch.tpu.EagerMode.X)` is a context manager that switches the
  mode for a block. All three names are Experimental in [TorchTPU Public APIs](https://github.com/google-pytorch/torch_tpu/blob/main/docs/public_apis.md).
- "XLA modules" is the number of `*after_optimizations.txt` files in the mode's
  `XLA_FLAGS=--xla_dump_hlo_as_text --xla_dump_to=...` dump: one per module XLA compiled in that
  process. A Tier-2 or Tier-3 compilation cache hit skips the compile and therefore the dump; both are
  off by default for a single-device run. With `--in-process` the modes share one process and one
  cache, so the count is not reported.
- "Dynamo graphs" counts the FX graphs `torch.compile` hands to the backend. The host-sync step
  produces more than one because Dynamo cannot trace an `if` on a tensor value; on the CPU it is 3
  (the model up to the call, the mean and comparison, the multiply on the branch taken).
- Parity between modes uses `allclose(rtol=1e-2, atol=1e-2)`: every mode uses the same MXU precision,
  but fusion and the optimization level can change rounding. [Chapter 6](../../docs/book/part1/ch06-numerical-precision.md)
  explains the precision side.
- The script stores no results. Run it on your slice and keep your own table.

# Chapter 3 companion code: the TorchTPU stack

Code for [chapter 3](../../docs/book/part1/ch03-torchtpu-stack.md): an environment check that tells
you whether a process is really running on TorchTPU, and a before/after port of a small CUDA training
script.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `check_env.py` | Runs eight checks (versions, backend, devices, chip properties, eager mode, placement, distributed backend, a numerical matmul test) and validates the result | `--cpu-smoke` prints the checks and the APIs each one uses, simulates the expected bf16 matmul error, runs the checks on the CPU and shows that the validator rejects that run, then validates the example TPU report in `fixtures/` | No flag: runs the checks on the TPU, prints the report and a PASS/FAIL verdict. `--json PATH` also saves the report. Exits 2 with a message if no TPU is found. |
| `port_example/before_cuda.py` | A single-device CUDA training loop: `torch.compile`, bf16 autocast, AdamW, `.item()` logging, peak memory | Needs an NVIDIA GPU. Without one it prints that and exits 0. | Not applicable |
| `port_example/after_tpu.py` | The same loop ported to TorchTPU | **Falls back to the CPU when no TPU is present**: it prints `CPU FALLBACK`, runs eagerly without `torch.compile`, skips the TPU-only calls, and only checks that the loss goes down. CPU numbers say nothing about TPU behaviour. | Uses `torch.accelerator.current_accelerator()`, `torch.compile(..., backend="tpu")`, `torch.amp.autocast("tpu", ...)` and `torch.accelerator.synchronize()` |

```bash
python code/ch03_stack/check_env.py --cpu-smoke
python code/ch03_stack/port_example/after_tpu.py            # TPU if present, else CPU fallback
python code/ch03_stack/port_example/after_tpu.py --cpu-smoke # force the CPU even if a TPU is present
diff -u code/ch03_stack/port_example/before_cuda.py code/ch03_stack/port_example/after_tpu.py
pytest tests/ch03 -q

# On a TPU VM with TorchTPU installed (pip install torch_tpu):
python code/ch03_stack/check_env.py --json my_report.json
```

Notes:

- Only APIs listed in [TorchTPU Public APIs](https://github.com/google-pytorch/torch_tpu/blob/main/docs/public_apis.md) (Stable or Experimental) or standard
  PyTorch are used. `torch.tpu.get_device_properties`, `torch.tpu.eager_mode`, `torch.tpu.precision` and
  `torch.tpu.manual_seed_all` are Experimental and may change between TorchTPU releases.
- `fixtures/report_tpu_example.json` is **hand-written**, not captured from a TPU. It has the shape
  `check_env.py --json` produces so the validator can be tested on a laptop. Its default-precision
  error is the CPU simulation of one bf16 pass that `--cpu-smoke` prints.
- The numerical thresholds: an fp32 matmul at the default TPU precision (one bf16 MXU pass, fp32
  accumulation) should differ from a CPU fp32 reference by about 2e-3 relative error for the
  `[512, 512] @ [512, 512]` test, so the check accepts up to 1e-2 and warns below 1e-5 (too exact to
  have been a bf16 pass). Inside `torch.tpu.precision(torch.tpu.Precision.HIGHEST)` it must be below 1e-4.
  [Chapter 6](../../docs/book/part1/ch06-numerical-precision.md) explains the precision modes.

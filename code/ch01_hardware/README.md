# Chapter 1 companion code: TPU hardware

Two small scripts that back the arithmetic and the systolic-array figure in
[chapter 1](../../docs/book/part1/ch01-tpu-hardware.md).

| Script | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `hardware_math.py` | Peak bf16 FLOP/s from MXU geometry and clock, pod totals, a lower bound on reading all weights from HBM, and a point-to-point ICI transfer time | `--cpu-smoke` prints the chapter's worked numbers | Without the flag, also prints what `torch.tpu.get_device_properties(0)` reports on the attached chip (an experimental TorchTPU API; needs a TPU VM with TorchTPU installed) |
| `systolic.py` | A register-level simplified model of a weight-stationary systolic array, checked against `X @ W` | `--cpu-smoke` runs the model on several shapes | None: the MXU cannot be driven cell by cell. The script runs the same CPU model with or without the flag. |

```bash
python code/ch01_hardware/hardware_math.py --cpu-smoke
python code/ch01_hardware/systolic.py --cpu-smoke
pytest tests/ch01 -q
```

The numbers are published specifications, not measurements. Each constant in
`hardware_math.py` names its public source.

# Chapter 6 companion code: numerical precision

Code for [chapter 6](../../docs/book/part1/ch06-numerical-precision.md): the excess-precision
arithmetic of an elementwise example and of the TorchTPU numerical precision documentation's
matmul check, reproduced on the CPU with torch; an emulation of 1-, 3- and 6-pass float32 matmuls;
and parity checks with tolerances that fit the dtype.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `excess_precision.py` | `elementwise_residual(keep_fp32)`, `doc_mul_add(keep_fp32)`, `float_bits(value, dtype)`, `split_bf16`, `emulate_matmul(a, b, passes)`, `pass_errors`, `default_tolerances(dtype)`, `parity(actual, expected)`, `matmul_error_bound(a, b, input_unit)`, `bound_ratio` | `--cpu-smoke` prints the bit patterns of `x = 1 + 2^-6`, `y = 1 + 2^-7` and their product; `x * y - bias` with the product rounded to bf16 (0.0) and kept in float32 (2^-13); the docs' `A @ B * c` check both ways (1.0234375 and 1.0235595703125); emulated 1-, 3- and 6-pass errors; default `assert_close` tolerances and a bound-based matmul check. Then it runs the elementwise function through `torch.compile` on the CPU and prints what this PyTorch build returns (skip with `--no-compile`). | No `--cpu-smoke`: sets `torch.tpu.allow_excess_precision` first if `--allow-excess-precision false` or `true` is given, then runs the docs' bitwise check eager and compiled and compares with the documented values, prints the elementwise example, measures the float32 matmul error under `Precision.DEFAULT`, `HIGH` and `HIGHEST` against a CPU float32 reference, and checks a bf16 `nn.Linear` against the CPU in bf16. Exits 2 with a message if no TPU is found. |

```bash
python code/ch06_precision/excess_precision.py --cpu-smoke
pytest tests/ch06 -q

# On a TPU VM with TorchTPU installed. Run each in a fresh process: the flag locks at the
# first XLA compilation, and changing it afterwards raises RuntimeError.
python code/ch06_precision/excess_precision.py --allow-excess-precision false
python code/ch06_precision/excess_precision.py --allow-excess-precision true
```

Notes:

- **The CPU path is an emulation.** "Rounded" means the bf16 product or the bf16 matmul output is
  rounded to bf16 before the next op, which is what happens at an eager op boundary. "Kept" means the
  float32 value feeds the next op directly, which is what excess precision allows inside a fused
  program. Which one the TPU does, and when, is stated by the documentation for the `A @ B * c`
  matmul case only; the TPU path checks it. For the elementwise example the docs state no TPU
  result, so the TPU path prints it without asserting.
- **`torch.tpu.allow_excess_precision` defaults to `False`** (documentation and the property's
  docstring in
  [`src/torch_tpu/_internal/device/_device_module.py`](https://github.com/google-pytorch/torch_tpu/blob/main/src/torch_tpu/_internal/device/_device_module.py)). It can also be set with
  `XLA_FLAGS="--xla_allow_excess_precision=true|false"`.
- **The multi-pass emulation** splits each float32 input into three bf16 parts and computes the
  cross terms the documentation lists for each mode (1, 3 or 6), accumulating in float32. The order
  in which the TPU sums the terms is not documented, so the emulation's error is an estimate of the
  TPU's, not a prediction of its bits.
- **Tolerances.** `default_tolerances` returns PyTorch's `assert_close` defaults: float32 rtol
  1.3e-6, atol 1e-5; bfloat16 rtol 1.6e-2, atol 1e-5; float16 rtol 1e-3, atol 1e-5. The tests check
  these against `assert_close` itself. For a matmul, `matmul_error_bound` scales the tolerance by
  `|A| @ |B|` instead of by the output, because cancellation can make an output small while it still
  carries the rounding error of every product: `(2 * u + K * 2^-24) * (|A| @ |B|)` with `u = 2^-8`
  for bf16 inputs. It is a worst-case bound: loose, but a real bug (a transposed operand, a wrong
  layer) lands far outside it.
- **The CPU `torch.compile` line is an observation, not a test.** With PyTorch 2.15 on a CPU it
  printed `[0.0001220703125]`, that is 2^-13: Inductor fused the two ops and kept the
  product in float32, while eager printed `[0.0]`. Your PyTorch version and Inductor configuration
  may differ.
- `torch.tpu.Precision`, `torch.tpu.precision` and `torch.tpu.allow_excess_precision` are
  Experimental in [TorchTPU Public APIs](https://github.com/google-pytorch/torch_tpu/blob/main/docs/public_apis.md). `torch.tpu.precision` causes a `torch.compile`
  graph break, so the TPU path uses it around eager calls only.

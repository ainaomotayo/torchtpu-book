# Chapter 23 companion code: correctness

Code for [chapter 23](../../docs/book/part6/ch23-correctness.md): a parity report with tolerances
taken from published bounds, a first-divergent-layer search over captured activations, loss-curve and
greedy-token parity, and a demo that injects a bug into one layer of a small model and finds it.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `parity.py` | `parity_report(ref, out, dtype)` returns max abs, max rel, worst index, mismatch fraction, `tol_ratio`, peak-relative error, relative L2 and `allclose` at the dtype's `assert_close` tolerance; `first_divergent_layer(ref_acts, out_acts, dtype)`; `bisect_layers(diverged, n)`; `loss_curve_parity`; `tie_gap_from_noise` and `top1_agreement`; `reordered_linear` | `--cpu-smoke` runs six checks: a float32 summation-order change that passes, a bf16-vs-float32 comparison that fails `allclose` but sits far under the 5% peak-relative bound, a transposed weight that fails everything, a zeroed gradient that passes a loose `atol` but fails relative L2, a 6-step AdamW loss curve (reordered sums pass; a warmup change fails), and greedy-token parity with the tie rule (bf16 passes; a sign bug fails). Ends with `cpu-smoke: OK`. | No flag: compares a residual MLP block on CPU and TPU, forward and every parameter gradient, in float32 under `"highest"` and in bf16 on both sides, and prints the reports. Exits 2 with a message if no TPU is found. |
| `bisect_demo.py` | A 12-block residual MLP; `capture(model, x, granularity)` with forward hooks; `inject_bug(model, layer)` scales one block's `fc1` weight by 1.10; `run()` returns every number | `--cpu-smoke`: candidate A (float32, reordered sums) passes every row clean and fails from block 7 on with the bug; `bisect_layers` finds block 7 in 3 probes; candidate B (bf16 vs float32) dilutes the bug under 5% at every block and at the head; module rows name `blocks.7.fc1`. `--bug-layer N` moves the bug. | No flag: the same comparisons with both candidates on the TPU under `torch.set_float32_matmul_precision("highest")`, against the CPU float32 reference. |

```bash
python code/ch23_correctness/parity.py --cpu-smoke
python code/ch23_correctness/bisect_demo.py --cpu-smoke
pytest tests/ch23 -q

# On a TPU VM with TorchTPU installed:
python code/ch23_correctness/parity.py
python code/ch23_correctness/bisect_demo.py --bug-layer 7
```

Notes:

- **Tolerances.** `DEFAULT_TOLERANCES` holds PyTorch's `assert_close` defaults (float32 rtol 1.3e-6,
  atol 1e-5; bfloat16 rtol 1.6e-2, atol 1e-5; float16 rtol 1e-3, atol 1e-5), the baseline that
  [Manage numerical precision in TorchTPU](https://github.com/google-pytorch/torch_tpu/blob/main/docs/numerical_precision.md)
  names. The tests check them against
  `assert_close` itself. `BF16_VS_FP32_PEAK_TOL = 0.05` is the TPU Agent Suite's
  [`compare_parity.py`](https://github.com/google-pytorch/tpu-agent-suite/blob/main/package/scripts/tpu-model-onboarding/compare_parity.py) default for a bf16 candidate against an fp32 reference.
  `GRAD_REL_L2_HIGHEST = 1e-4` and `GRAD_REL_L2_DEFAULT = 2e-2` are the gradient bounds of the
  TorchTitan TPU onboarding skill
  ([`references/tests.md`](https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/.claude/skills/tpu_model_onboarding/references/tests.md)). Calibrate every bound on a known-good run
  of your own model and record the measured number next to it.
- **The candidates are stand-ins.** A laptop has one device, so "another numeric path" is a float32
  run with the matmul sums in another order, or the same model in bf16. They reproduce the shape of
  what a TPU run shows (small, growing differences in a clean run; a jump at a bug), not its numbers.
  The TPU paths print real numbers for your TorchTPU version and TPU generation; record them.
- **Bisection needs a persistent failure.** `bisect_layers` assumes that once a row fails, every
  later row fails too. That holds for the like-with-like float32 comparison, where any real bug
  is thousands of times the tolerance. It does not hold for the bf16-vs-float32 rows, where the
  residual stream dilutes the bug back under the bound: there, capture every row and take the
  first breach in execution order.
- **`top1_agreement` and `tie_gap_from_noise`** follow the rule in `compare_parity.py` and in
  `verify_cpu_vs_tpu_serving_parity`, the serving parity gate in the sample code
  ([`sample_02_vllm_sglang_agentic_serving_and_raiden.py`](../samples/sample_02_vllm_sglang_agentic_serving_and_raiden.py)):
  a top-1 flip is excused only where the reference's own top-1 minus top-2 margin is under
  2 x the RMS logit difference (floor 1e-3). For a live endpoint, use that function, which
  calls `/v1/completions` with `logprobs`.

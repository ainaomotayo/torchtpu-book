# Chapter 26 companion code: agent-driven workflows

Code for [chapter 26](../../docs/book/part7/ch26-agent-workflows.md). The TPU Agent Suite runs inside
a coding agent (Claude Code or Antigravity) with a TPU compute profile, so nothing here calls an agent.
What you can run on a laptop is the CPU-checkable half of every step of the suite's ladder, and the
gates you put around an agent's result before you trust it.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| [`../samples/agent_suite/run_workflow.py`](../samples/agent_suite/run_workflow.py) | The driver of the agent-suite workflow in the sample code: validates the six request payloads and one captured result against the vendored tpu-agent-suite 0.7.0 schemas, then runs the CPU half of each step: the knowledge-base reading rule, module-level parity with an injected fault, an XProf capture, the modelled roofline of the fused RMSNorm + SwiGLU block, and the bounded `block_rows` loop with a journal. | `--cpu-smoke` (every step), `--validate-only` (schemas only), `--steps kb,kernel`, `--out DIR`. Ends with a hand-off summary and writes `handoff.json`. | None of its own: on a TPU host, give the same requests to `tpu-agent` in an installed suite. |
| `gate_demo.py` | Wraps the driver in six gates (schema, parity with a negative control, artifact, roofline, kernel hill climb, performance) and stops at the first that fails. `hill_climb()` is the bounded propose, test parity, measure, accept-or-reject loop; `run_pipeline()` is the whole ladder; a speed claim is judged with `noise_floor_verdict()`, the suite's `compute_arm_verdict`. | `--cpu-smoke`: a clean run is accepted, a run whose candidate has `fc1` scaled by 1.10 is blocked at the parity gate (and its 15% speed claim is classified `invalid`), and a kernel request with `input_language: "cuda"` is blocked at the schema gate. Ends with `cpu-smoke: OK`. | Feed measured numbers from a real run with `--claim BASELINE CANDIDATE REPLICATES`. |

```bash
python code/samples/agent_suite/run_workflow.py --cpu-smoke
python code/samples/agent_suite/run_workflow.py --validate-only
python code/ch26_agents/gate_demo.py --cpu-smoke
python code/ch26_agents/gate_demo.py --break-parity fc1        # exit 1: blocked at parity
python code/ch26_agents/gate_demo.py --claim 1000 1015 3       # exit 1: +1.5% is a tie at a 2% floor
python code/ch26_agents/gate_demo.py --hill-climb               # the kernel loop alone
pytest tests/ch26 tests/samples/test_agent_suite_workflow.py -q
```

Notes:

- **What "measure" means on a CPU.** The kernel loop's measurement here is the modelled VMEM plan and
  grid step count from `plan_pallas_tiles()` in
  `code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py`, the same proxy the agent-suite
  workflow's kernel loop uses. Latency
  exists only on a TPU, where the suite's `run_autotune.py` ranks trials on the `RESULT_TIME` line its
  test template prints. Neither script ever fills in a latency.
- **The candidate kernel is a stand-in.** `blocked_fused_rmsnorm_swiglu()` computes the fused
  RMSNorm + SwiGLU one row block at a time in PyTorch, the work one grid step of the Pallas kernel
  does. Its parity is checked against `base_kernel.computation`, the extracted PyTorch reference the
  agent-suite kernel request names, at the served prefill shape (2048 x 1024 x 2048, bf16) with the
  request's `atol` and `rtol` of 0.02.
- **The example claim is an input.** `EXAMPLE_CLAIM` (1,000 to 1,150 output tokens/s over three
  replicates, 2% noise floor) is the chapter's worked example, not a measurement.
- **Optional libraries.** Schema validation uses `jsonschema` when it is installed and a structural
  fallback (required keys, closed objects, enums, patterns) otherwise. Neither script needs `jax`.

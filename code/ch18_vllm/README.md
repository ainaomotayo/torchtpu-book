# Chapter 18 companion code: vLLM-TorchTPU

Code for [chapter 18](../../docs/book/part5/ch18-vllm-torchtpu.md): build `vllm serve` command lines
from the documented recipes, refuse configurations the documentation rules out, and measure time to
first token (TTFT) and time per output token (TPOT) against the running server. Both files are
standard library only. Parts of this code derive from the sample code in
[`code/samples`](../samples) (Apache 2.0; see `NOTICE`).

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `launch_profiles.py` | Eleven named profiles that reproduce the flags of the quickstart, the v6e and v7x recipes, the parallelism guide and the speculative decoding guide. `build(name, slice_name=, overrides=, env=, cache_root=, ci=)` applies changes and validates them: only documented flags and environment variables, DP x TP x PP x PCP devices within the slice, `--kv-cache-dtype`, `--quantization` and speculative methods from the documented lists, a draft checkpoint for EAGLE-3, DFlash and DSpark, `--max-num-batched-tokens` within `compile_sizes`, peer replay only with parallel precompile and the compile cache. Also `token_buckets`, `padded_len`, `padding_fraction`, `kv_bytes_per_token`, `kv_capacity` and `bench_command` (the benchmarking guide's `vllm bench serve` recipe). | `python launch_profiles.py --cpu-smoke` builds every profile, prints its bucket ladder, shows three rejected configurations and ends `cpu-smoke: OK`; `--profile NAME`, `--bench NAME` and `--list` print commands | `--launch NAME` replaces the process with `vllm serve ...` on a TPU VM with `vllm-torchtpu` installed |
| `client.py` | `stream_completion` times one streamed request (TTFT, and TPOT as `(t_last - t_first) / (tokens - 1)`); `run_bench` runs a closed loop at a fixed concurrency and reports median and p99; `smoke` sends the quickstart's chat request; `record` and `parity` save greedy outputs from a trusted build and compare a new one exactly; `compare_with_floor` reads a measurement against chapter 17's floor. `FakeStreamingServer` is a local endpoint with set prefill and decode delays. | `python client.py --cpu-smoke` starts the fake endpoint, checks that the measured TTFT and TPOT match its delays, and shows parity passing and failing; ends `cpu-smoke: OK` | `client.py smoke`, `bench`, `record` and `parity` with `--base-url` pointed at `vllm serve` |

```bash
python code/ch18_vllm/launch_profiles.py --cpu-smoke
python code/ch18_vllm/client.py --cpu-smoke
pytest tests/ch18 -q
```

On a TPU VM:

```bash
python code/ch18_vllm/launch_profiles.py --profile quickstart-tp1 --cache-root "$HOME/tpu-cache"
python code/ch18_vllm/launch_profiles.py --launch quickstart-tp1 --cache-root "$HOME/tpu-cache"
# in a second terminal, once the server logs "Application startup complete":
python code/ch18_vllm/client.py smoke --model meta-llama/Llama-3.2-1B-Instruct
python code/ch18_vllm/client.py bench --model meta-llama/Llama-3.2-1B-Instruct \
    --requests 64 --concurrency 8 --prompt-words 512 --max-tokens 128
```

Notes:

- **Overrides.** On the command line, write `--set=--max-num-seqs=32` (the `=` after `--set` keeps
  argparse from reading the flag as its own option) and `--set=!--async-scheduling` to remove a flag.
- **What validation does not know.** It checks what the documentation states. It cannot tell whether a model
  fits in HBM, whether a checkpoint is supported, or whether an engine version accepts a flag added
  later. `kv_capacity` estimates the first in the style of chapter 17; the server's own startup log
  is the authority.
- **Buckets.** Without `--compilation-config '{"compile_sizes": [...]}'`, token sizes double from 16
  and the last is exactly `--max-num-batched-tokens`, as `_get_token_paddings` in the plugin's
  platform code builds them. Profiles that leave the budget to the engine show no ladder.
- **The fake endpoint is not a TPU.** It sleeps a fixed time per prompt word and per output token and
  has no batching, so its TPOT does not grow with concurrency the way a real server's does. It exists
  to check that the client measures what a server does.
- **TPOT and early stops.** A model may stop before `--max-tokens`; TPOT then averages the tokens that
  arrived. For fixed output lengths use `vllm bench serve --ignore-eos`, whose command `bench_command`
  builds.
- **Parity.** `parity` compares greedy text exactly, which catches a broken build, a wrong checkpoint or
  a quantization that changed the model. Two correct builds with different numerics (bf16 against fp32,
  a new kernel) can legitimately diverge at a near tie; for that comparison use the logprob gate with a
  tie rule that chapter 23 covers.

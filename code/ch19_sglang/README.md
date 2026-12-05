# Chapter 19 companion code: SGLang-TorchTPU

Code for [chapter 19](../../docs/book/part5/ch19-sglang-torchtpu.md): build `sglang.launch_server`
command lines from the SGLang-TorchTPU recipes, refuse configurations the sources rule out, and
measure what an agent sees on every turn: time to first token (TTFT), time per output token (TPOT)
and how much of each prompt the radix cache already held. Both files are standard library only.
The streaming and parity code is imported from chapter 18's [`client.py`](../ch18_vllm/client.py)
and the KV formula from chapter 17's [`kv_cache.py`](../ch17_inference_math/kv_cache.py). Parts of
this code derive from the sample code in [`code/samples`](../samples) (Apache 2.0; see
`NOTICE`).

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `launch_profiles.py` | Eight named profiles: three recipes from `benchmark/tpu/recipe/configs/` rendered exactly as the repository's `launch_server --dry-run` prints them (`gpt-oss-20b-server`, `gpt-oss-20b-prefix-cache-offload`, `qwen3.8-27b-mtp-gate`), one derived agent profile (`gpt-oss-20b-agentic`: the server recipe plus `--enable-cache-report`, `--enable-metrics` and the gpt-oss parsers), and four minimal launches drawn from the SGLang-TorchTPU source and docs (TP8 with explicit ladders, SEQ_ALONG_LANE KV, a Raiden prefill and decode pair). `build(name, slice_name=, overrides=, env=, cache_root=, check_recompilation=)` validates: only flags and environment variables the sources use, `--tp-size` within the slice's TensorCores, backend and KV dtype from the documented lists, batched RPA and SEQ_ALONG_LANE at page 256 or more, block-major KV rules, the TPU speculative algorithms with `--speculative-eagle-topk 1` for MTP and EAGLE3, raiden HiCache with RPA v3 and `page_first_fused`. Also `server_args_to_cli` (a recipe dict to flags, by the recipe README's rules) and `radix_reusable_tokens` / `prefill_tokens` (a prefix match floored to a page). | `python launch_profiles.py --cpu-smoke` builds every profile, checks the renderer against the dry-run, shows four rejected configurations and ends `cpu-smoke: OK` | `--launch NAME` replaces the process with `python -m sglang.launch_server ...` |
| `agentic_client.py` | `AgentSession` runs a five-turn tool-calling conversation (three tools backed by the book's code) against `/v1/chat/completions`, streaming every request and recording TTFT, TPOT, prompt tokens and `usage.prompt_tokens_details.cached_tokens`; `report` prints the per-request table and the TTFT speedup of each turn over turn 1; `scrape_metric` reads `sglang:cache_hit_rate` from `/metrics`. `RadixTree` is a token radix tree; `FakeSGLangServer` uses it to charge prefill only for uncached tokens and prints SGLang's `#cached-token` log line. | `python agentic_client.py --cpu-smoke` runs the conversation against the fake, shows turns 2 to 5 starting much faster than turn 1, then the same conversation with a changing system prompt losing that, then what is missing without `--enable-cache-report` and `--enable-metrics`, and runs chapter 18's parity gate; ends `cpu-smoke: OK` | `agentic_client.py run --base-url http://localhost:30000 --model gpt-oss-20b --metrics` |

```bash
python code/ch19_sglang/launch_profiles.py --cpu-smoke
python code/ch19_sglang/agentic_client.py --cpu-smoke
pytest tests/ch19 -q
```

On a TPU7x host, from a clone of `sglang-torchtpu` with the engine and plugin installed:

```bash
python code/ch19_sglang/launch_profiles.py --profile gpt-oss-20b-agentic --cache-root "$HOME/tpu-cache"
python code/ch19_sglang/launch_profiles.py --launch gpt-oss-20b-agentic --cache-root "$HOME/tpu-cache"
# in a second terminal, once the server is ready:
python code/ch19_sglang/agentic_client.py run --base-url http://localhost:30000 --model gpt-oss-20b --metrics
python code/ch18_vllm/client.py smoke --base-url http://localhost:30000 --model gpt-oss-20b
```

Notes:

- **The repository's launcher is the authority.** `python -m benchmark.tpu.launch_server --config recipe/configs/<model>/<recipe>.py` also sets `LIBTPU_INIT_ARGS`, telemetry and logging variables
  from `recipe/configs/base.py`; `--dry-run` prints the full command and environment. The profiles
  here keep the flags and only the environment variables that change serving behavior.
- **Overrides.** Write `--set=--max-running-requests=32`, `--set=--enable-metrics` (a switch),
  `--set=!--disable-radix-cache` (remove a flag) and `--set=--tpu-compile-bs=1,2,4,8` (a list).
- **What validation does not know.** It checks what the sources state. It cannot tell whether a
  model fits in HBM or whether a newer engine accepts a flag the sources do not mention; the server's
  own startup errors are the authority.
- **The fake endpoint is not a TPU.** It sleeps a fixed time per uncached prompt token and per output
  token, never evicts, and picks a tool when the tool's name appears in the user message. It exists to
  check that the client measures TTFT and reads the cache report correctly.
- **Tool calling on a real model** needs `--tool-call-parser` for the model's chat template, and
  function calling is marked Experimental in SGLang-TorchTPU's `SUPPORT.md`. If the model answers
  without calling a tool, the client still records the turn.

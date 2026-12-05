#!/usr/bin/env python3
"""TTFT and TPOT against an OpenAI-compatible endpoint, a smoke request and a parity check (chapter 18).

The client streams completions from `vllm serve` (or anything that speaks the same API) and times
every token as it arrives:

* TTFT, time to first token: from sending the request to the first streamed token.
* TPOT, time per output token: (t_last - t_first) / (tokens - 1), the gap between later tokens.

These are chapter 17's definitions. Requests stream with `"stream": true` and
`"stream_options": {"include_usage": true}`, and the smoke request is the
quickstart's `/v1/chat/completions` call (https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/getting_started/quickstart/).

The parity check is the simplest gate that catches a broken build: greedy (temperature 0) outputs
for a fixed prompt set, recorded once from a build you trust, compared exactly with the endpoint
under test. Chapter 23's logprob gate (`verify_cpu_vs_tpu_serving_parity` in code/samples/) adds the
logprob tolerance that a bf16 versus fp32 comparison needs.

Everything here is standard library. The CPU smoke path starts `FakeStreamingServer`, a local
endpoint whose prefill and decode delays you set, so you can check that the client measures what
the server does. It is not a model of a TPU: it has no batching, so concurrency does not change its
TPOT.

Parts of this module derive from code/samples/sample_02_vllm_sglang_agentic_serving_and_raiden.py
(Apache 2.0; see NOTICE).

Usage (from the repository root):
  python code/ch18_vllm/client.py --cpu-smoke
  python code/ch18_vllm/client.py smoke --base-url http://localhost:8000 \
      --model meta-llama/Llama-3.2-1B-Instruct
  python code/ch18_vllm/client.py bench --base-url http://localhost:8000 \
      --model meta-llama/Llama-3.2-1B-Instruct --requests 64 --concurrency 8 \
      --prompt-words 512 --max-tokens 128 --floor-tpot-ms 2.0
  python code/ch18_vllm/client.py record --base-url ... --model ... --out ref.json
  python code/ch18_vllm/client.py parity --base-url ... --model ... --reference ref.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import statistics
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterable, Iterator, Sequence

DEFAULT_PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "The future of AI hardware is",
    "Explain how Tensor Processing Units accelerate matrix multiplication.",
]  # the first three are the quickstart's offline prompts, the last its curl request

# ----------------------------------------------------------------------------------------------- #
# Server-sent events                                                                               #
# ----------------------------------------------------------------------------------------------- #


def parse_sse(lines: Iterable[bytes | str]) -> Iterator[dict[str, Any]]:
    """Yield the JSON payload of every `data:` line until `data: [DONE]`."""
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        yield json.loads(data)


def chunk_text(chunk: dict[str, Any]) -> str:
    """Text a streamed chunk carries: `choices[0].text` (completions) or `.delta.content` (chat)."""
    out = []
    for ch in chunk.get("choices", []):
        if ch.get("text"):
            out.append(ch["text"])
        delta = ch.get("delta") or {}
        if delta.get("content"):
            out.append(delta["content"])
    return "".join(out)


# ----------------------------------------------------------------------------------------------- #
# One request                                                                                      #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass
class RequestResult:
    ttft_s: float
    tpot_s: float          # 0.0 when fewer than two tokens arrived
    e2e_s: float
    tokens: int            # streamed chunks that carried text
    text: str
    prompt_tokens: int     # from `usage`, 0 if the server did not report it
    completion_tokens: int


def _post(base_url: str, path: str, body: dict[str, Any], timeout_s: float):
    req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=timeout_s)


def timed_stream(lines: Iterable[bytes | str], t0: float,
                 clock=time.perf_counter) -> RequestResult:
    """Consume an SSE stream started at `t0` and time each token-bearing chunk."""
    t_first = t_last = None
    n = 0
    text: list[str] = []
    usage: dict[str, Any] = {}
    for chunk in parse_sse(lines):
        if chunk.get("usage"):
            usage = chunk["usage"]
        piece = chunk_text(chunk)
        if piece:
            now = clock()
            t_first = t_first if t_first is not None else now
            t_last = now
            n += 1
            text.append(piece)
    t_end = clock()
    ttft = ((t_first if t_first is not None else t_end) - t0)
    tpot = (t_last - t_first) / (n - 1) if n > 1 else 0.0
    return RequestResult(ttft, tpot, t_end - t0, n, "".join(text),
                         int(usage.get("prompt_tokens") or 0),
                         int(usage.get("completion_tokens") or n))


def stream_completion(base_url: str, model: str, prompt: str, max_tokens: int = 128,
                      chat: bool = False, timeout_s: float = 600.0) -> RequestResult:
    """One streamed greedy request; times TTFT and TPOT on the client side."""
    body: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "temperature": 0,
                            "stream": True, "stream_options": {"include_usage": True}}
    if chat:
        body["messages"] = [{"role": "user", "content": prompt}]
        path = "/v1/chat/completions"
    else:
        body["prompt"] = prompt
        path = "/v1/completions"
    t0 = time.perf_counter()
    with _post(base_url, path, body, timeout_s) as resp:
        return timed_stream(resp, t0)


# ----------------------------------------------------------------------------------------------- #
# Smoke, benchmark, parity                                                                         #
# ----------------------------------------------------------------------------------------------- #


def smoke(base_url: str, model: str, timeout_s: float = 600.0) -> str:
    """The quickstart's request: one chat completion, greedy, 128 tokens. Returns the text."""
    body = {"model": model, "max_tokens": 128, "temperature": 0.0,
            "messages": [{"role": "user", "content": DEFAULT_PROMPTS[3]}]}
    with _post(base_url, "/v1/chat/completions", body, timeout_s) as resp:
        out = json.loads(resp.read())
    text = out["choices"][0]["message"]["content"] or ""
    if not text.strip():
        raise RuntimeError("smoke request returned no text")
    return text


@dataclasses.dataclass
class BenchSummary:
    requests: int
    concurrency: int
    median_ttft_ms: float
    p99_ttft_ms: float
    median_tpot_ms: float
    p99_tpot_ms: float
    output_tokens_per_s: float
    wall_s: float

    def lines(self) -> list[str]:
        return [f"requests {self.requests} at concurrency {self.concurrency}, wall {self.wall_s:.2f} s",
                f"TTFT ms  median {self.median_ttft_ms:8.2f}   p99 {self.p99_ttft_ms:8.2f}",
                f"TPOT ms  median {self.median_tpot_ms:8.2f}   p99 {self.p99_tpot_ms:8.2f}",
                f"output tokens/s {self.output_tokens_per_s:,.1f}"]


def percentile(xs: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    s = sorted(xs)
    if not s:
        return 0.0
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))
    return s[k]


def synthetic_prompt(words: int, seed: int) -> str:
    """A prompt of `words` distinct words; distinct per seed so no two requests share a prefix."""
    return " ".join(f"w{seed}x{i}" for i in range(words))


def run_bench(base_url: str, model: str, *, requests: int, concurrency: int, prompt_words: int,
              max_tokens: int, chat: bool = False,
              timeout_s: float = 600.0) -> tuple[BenchSummary, list[RequestResult]]:
    """Closed loop: `concurrency` requests in flight until `requests` have finished.

    A model may stop before `max_tokens`; TPOT then averages over the tokens that did arrive.
    For fixed output lengths, use `vllm bench serve --ignore-eos` (benchmarking guide).
    """
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(stream_completion, base_url, model, synthetic_prompt(prompt_words, i),
                            max_tokens, chat, timeout_s) for i in range(requests)]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    ttft = [r.ttft_s * 1e3 for r in results]
    tpot = [r.tpot_s * 1e3 for r in results if r.tokens > 1]
    out_tok = sum(r.completion_tokens for r in results)
    return BenchSummary(requests, concurrency, statistics.median(ttft), percentile(ttft, 99),
                        statistics.median(tpot) if tpot else 0.0, percentile(tpot, 99),
                        out_tok / wall, wall), results


def compare_with_floor(measured_ms: float, floor_ms: float) -> str:
    """Chapter 17's reading of a measurement against its bandwidth floor."""
    if measured_ms <= 0 or floor_ms <= 0:
        raise ValueError("both times must be positive")
    if measured_ms < floor_ms:
        return (f"measured {measured_ms:.2f} ms is BELOW the floor {floor_ms:.2f} ms: an input to the "
                "floor is wrong (per chip versus per device, or the dtype of weights or KV)")
    return (f"measured {measured_ms:.2f} ms, floor {floor_ms:.2f} ms: the floor is "
            f"{floor_ms / measured_ms:.0%} of the measurement ({measured_ms / floor_ms:.2f}x)")


def greedy_outputs(base_url: str, model: str, prompts: Sequence[str], max_tokens: int = 32,
                   timeout_s: float = 600.0) -> dict[str, str]:
    """Non-streamed greedy completions for each prompt."""
    out = {}
    for p in prompts:
        body = {"model": model, "prompt": p, "max_tokens": max_tokens, "temperature": 0}
        with _post(base_url, "/v1/completions", body, timeout_s) as resp:
            out[p] = json.loads(resp.read())["choices"][0]["text"]
    return out


@dataclasses.dataclass
class ParityResult:
    verdict: str                     # PASS or FAIL
    matched: int
    total: int
    mismatches: list[dict[str, Any]]


def check_parity(reference: dict[str, Any], candidate: dict[str, str]) -> ParityResult:
    """Exact greedy-text comparison; reports the first differing character of each mismatch."""
    outs = reference["outputs"]
    bad = []
    for p, want in outs.items():
        got = candidate.get(p)
        if got == want:
            continue
        got = got or ""
        i = next((k for k, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
        bad.append({"prompt": p, "first_diff_char": i, "reference": want[i:i + 24], "candidate": got[i:i + 24]})
    return ParityResult("PASS" if not bad else "FAIL", len(outs) - len(bad), len(outs), bad)


# ----------------------------------------------------------------------------------------------- #
# A fake endpoint for CPU runs                                                                     #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass
class FakeConfig:
    base_ms: float = 5.0                 # fixed cost before prefill
    prefill_ms_per_token: float = 0.2    # times the prompt's whitespace-separated words
    decode_ms_per_token: float = 10.0    # gap between streamed tokens
    corrupt: bool = False                # change the generated text, to make parity fail


def _fake_words(prompt: str, n: int, corrupt: bool) -> list[str]:
    """Deterministic 'generated' words: a hash chain seeded by the prompt."""
    h = hashlib.sha256(prompt.encode()).hexdigest()
    words = []
    for i in range(n):
        h = hashlib.sha256((h + str(i)).encode()).hexdigest()
        words.append(("x" if corrupt and i >= n // 2 else "t") + h[:4])
    return words


def _handler(cfg: FakeConfig):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            chat = self.path == "/v1/chat/completions"
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return
            prompt = body["messages"][-1]["content"] if chat else body["prompt"]
            n_prompt = len(prompt.split())
            n_out = int(body.get("max_tokens", 16))
            words = _fake_words(prompt, n_out, cfg.corrupt)
            time.sleep((cfg.base_ms + cfg.prefill_ms_per_token * n_prompt) / 1e3)
            if not body.get("stream"):
                text = " " + " ".join(words)
                choice = ({"index": 0, "message": {"role": "assistant", "content": text},
                           "finish_reason": "length"} if chat else
                          {"index": 0, "text": text, "finish_reason": "length"})
                data = json.dumps({"choices": [choice], "usage": {
                    "prompt_tokens": n_prompt, "completion_tokens": n_out}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(obj):
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            for i, w in enumerate(words):
                if i:
                    time.sleep(cfg.decode_ms_per_token / 1e3)
                piece = " " + w
                send({"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                     if chat else {"choices": [{"index": 0, "text": piece, "finish_reason": None}]})
            if (body.get("stream_options") or {}).get("include_usage"):
                send({"choices": [], "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return H


class FakeStreamingServer:
    """Context manager: an OpenAI-style streaming endpoint on 127.0.0.1:<free port>."""

    def __init__(self, cfg: FakeConfig | None = None):
        self.cfg = cfg or FakeConfig()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self.cfg))
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self) -> "FakeStreamingServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# ----------------------------------------------------------------------------------------------- #
# CLI                                                                                              #
# ----------------------------------------------------------------------------------------------- #


def cpu_smoke() -> int:
    cfg = FakeConfig(base_ms=5.0, prefill_ms_per_token=0.2, decode_ms_per_token=10.0)
    model = "fake-model"
    ok = True
    with FakeStreamingServer(cfg) as srv:
        print(f"fake endpoint {srv.url}: prefill {cfg.base_ms} ms + {cfg.prefill_ms_per_token} ms/word, "
              f"decode {cfg.decode_ms_per_token} ms/token")
        text = smoke(srv.url, model)
        print(f"smoke: {len(text.split())} words back from /v1/chat/completions")
        summary, _ = run_bench(srv.url, model, requests=16, concurrency=4, prompt_words=100, max_tokens=12)
        for line in summary.lines():
            print("  " + line)
        expect_ttft = cfg.base_ms + cfg.prefill_ms_per_token * 100
        print(f"  expected TTFT about {expect_ttft:.0f} ms, TPOT about {cfg.decode_ms_per_token:.0f} ms")
        ok &= expect_ttft * 0.8 <= summary.median_ttft_ms <= expect_ttft * 6
        ok &= cfg.decode_ms_per_token * 0.8 <= summary.median_tpot_ms <= cfg.decode_ms_per_token * 3
        print("  " + compare_with_floor(summary.median_tpot_ms, floor_ms=8.0))
        ref = {"model": model, "max_tokens": 16,
               "outputs": greedy_outputs(srv.url, model, DEFAULT_PROMPTS, 16)}
        good = check_parity(ref, greedy_outputs(srv.url, model, DEFAULT_PROMPTS, 16))
        print(f"parity against itself: {good.verdict} ({good.matched}/{good.total})")
        ok &= good.verdict == "PASS"
    with FakeStreamingServer(dataclasses.replace(cfg, corrupt=True)) as bad_srv:
        bad = check_parity(ref, greedy_outputs(bad_srv.url, model, DEFAULT_PROMPTS, 16))
        m = bad.mismatches[0] if bad.mismatches else {}
        print(f"parity against a corrupted build: {bad.verdict} ({bad.matched}/{bad.total}); "
              f"first at char {m.get('first_diff_char')}: {m.get('reference')!r} vs {m.get('candidate')!r}")
        ok &= bad.verdict == "FAIL"
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run against a local fake endpoint")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("smoke", "bench", "record", "parity"):
        p = sub.add_parser(name)
        p.add_argument("--base-url", default="http://localhost:8000")
        p.add_argument("--model", required=True)
        p.add_argument("--timeout", type=float, default=600.0)
        if name == "bench":
            p.add_argument("--requests", type=int, default=64)
            p.add_argument("--concurrency", type=int, default=8)
            p.add_argument("--prompt-words", type=int, default=512)
            p.add_argument("--max-tokens", type=int, default=128)
            p.add_argument("--chat", action="store_true", help="use /v1/chat/completions")
            p.add_argument("--warmup", type=int, default=1, help="requests to send and discard first")
            p.add_argument("--floor-tpot-ms", type=float, help="your chapter 17 TPOT floor to compare")
        if name in ("record", "parity"):
            p.add_argument("--max-tokens", type=int, default=32)
        if name == "record":
            p.add_argument("--out", required=True)
        if name == "parity":
            p.add_argument("--reference", required=True)
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        return cpu_smoke()
    if args.cmd == "smoke":
        print(smoke(args.base_url, args.model, args.timeout))
        return 0
    if args.cmd == "bench":
        if args.warmup:
            run_bench(args.base_url, args.model, requests=args.warmup, concurrency=1,
                      prompt_words=args.prompt_words, max_tokens=args.max_tokens, chat=args.chat,
                      timeout_s=args.timeout)
        summary, _ = run_bench(args.base_url, args.model, requests=args.requests,
                               concurrency=args.concurrency, prompt_words=args.prompt_words,
                               max_tokens=args.max_tokens, chat=args.chat, timeout_s=args.timeout)
        print("\n".join(summary.lines()))
        if args.floor_tpot_ms:
            print(compare_with_floor(summary.median_tpot_ms, args.floor_tpot_ms))
        return 0
    if args.cmd == "record":
        outs = greedy_outputs(args.base_url, args.model, DEFAULT_PROMPTS, args.max_tokens, args.timeout)
        with open(args.out, "w") as f:
            json.dump({"model": args.model, "max_tokens": args.max_tokens, "outputs": outs}, f, indent=2)
        print(f"wrote {len(outs)} reference outputs to {args.out}")
        return 0
    if args.cmd == "parity":
        with open(args.reference) as f:
            ref = json.load(f)
        res = check_parity(ref, greedy_outputs(args.base_url, args.model, list(ref["outputs"]),
                                               int(ref.get("max_tokens", args.max_tokens)), args.timeout))
        print(f"parity {res.verdict}: {res.matched}/{res.total} prompts identical")
        for m in res.mismatches:
            print(f"  {m['prompt']!r}: first difference at char {m['first_diff_char']}: "
                  f"{m['reference']!r} vs {m['candidate']!r}")
        return 0 if res.verdict == "PASS" else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())

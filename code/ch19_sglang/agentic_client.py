#!/usr/bin/env python3
"""A multi-turn tool-calling agent that measures per-turn TTFT and prefix-cache reuse (chapter 19).

An agent resends its whole conversation on every request: system prompt, tool schemas, every
earlier turn, every tool result. Google's launch post puts it this way: "Because agents repeatedly
resend expanding multi-turn conversations, serving them efficiently requires finding the cached
prefix instead of recomputing it." This client drives /v1/chat/completions the way an agent does and
records, for every request:

* TTFT, from sending the request to the first content or tool-call delta, and TPOT, the gap between
  later deltas (chapter 17's definitions, as chapter 18's client measures them);
* prompt tokens and cached tokens from `usage.prompt_tokens_details.cached_tokens`, which
  SGLang returns when the server runs with `--enable-cache-report` (server arguments reference);
* optionally `sglang:cache_hit_rate` from the server's Prometheus endpoint (`--enable-metrics`).

The streaming and parity pieces are imported from chapter 18's `code/ch18_vllm/client.py`
(`parse_sse`, `chunk_text`, `percentile`, `greedy_outputs`, `check_parity`). The loop sends the same
tool list on every request, because chat templates render tools near the top of the prompt and
changing them changes the prefix.

Parts of this module derive from code/samples/sample_02_vllm_sglang_agentic_serving_and_raiden.py
(Apache 2.0; see NOTICE).

The CPU smoke path starts `FakeSGLangServer`, a local endpoint with a real radix tree over tokens.
Its prefill delay scales with the tokens the tree does not hold, the match is floored to a page
(the gpt_oss_20b recipe's comment on --page-size), and it prints SGLang's "Prefill batch ...
#cached-token" log line and a `sglang:cache_hit_rate` gauge. It is a test fixture, not a model of a
TPU: no batching, no eviction, and tool choice by keyword.

Usage (from the repository root):
  python code/ch19_sglang/agentic_client.py --cpu-smoke
  python code/ch19_sglang/agentic_client.py run --base-url http://localhost:30000 --model gpt-oss-20b
  python code/ch19_sglang/agentic_client.py run --base-url http://localhost:30000 --model gpt-oss-20b \
      --metrics --json turns.json
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Hashable, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ch18 = _load("ch18_client", ROOT / "code" / "ch18_vllm" / "client.py")
kvc = _load("ch17_kv_cache", ROOT / "code" / "ch17_inference_math" / "kv_cache.py")
lp = _load("ch19_launch_profiles", HERE / "launch_profiles.py")

# ----------------------------------------------------------------------------------------------- #
# A radix tree over tokens                                                                         #
# ----------------------------------------------------------------------------------------------- #


class _Node:
    __slots__ = ("edge", "children", "last_used")

    def __init__(self, edge: tuple, last_used: int = 0):
        self.edge = edge                              # tokens on the edge into this node
        self.children: dict[Hashable, _Node] = {}     # keyed by the first token of the child edge
        self.last_used = last_used


class RadixTree:
    """Token sequences stored as a radix tree: shared prefixes are stored once.

    `match(tokens)` walks from the root as far as the tokens agree and returns that length;
    `reusable(tokens)` floors it to a whole page, since KV is held in pages. `insert(tokens)` adds a
    sequence, splitting an edge where the new sequence diverges from a stored one. This is the
    structure the llm-d SGLang page describes ("SGLang manages KV-cache memory in a radix tree
    (RadixAttention), automatically reusing cached KV pages across shared system prompts, few-shot
    examples, and multi-turn chat histories"), reduced to the bookkeeping: no pages, no eviction.
    """

    def __init__(self, page_size: int = 1):
        if page_size < 1:
            raise ValueError("page_size must be at least 1")
        self.page_size = page_size
        self.root = _Node(())
        self._clock = 0

    def match(self, tokens: Sequence[Hashable]) -> int:
        self._clock += 1
        node, i = self.root, 0
        while i < len(tokens):
            child = node.children.get(tokens[i])
            if child is None:
                break
            k = 0
            while k < len(child.edge) and i + k < len(tokens) and child.edge[k] == tokens[i + k]:
                k += 1
            child.last_used = self._clock
            i += k
            if k < len(child.edge):
                break
            node = child
        return i

    def reusable(self, tokens: Sequence[Hashable]) -> int:
        n = self.match(tokens)
        return (n // self.page_size) * self.page_size

    def insert(self, tokens: Sequence[Hashable]) -> None:
        self._clock += 1
        tokens = tuple(tokens)
        node, i = self.root, 0
        while i < len(tokens):
            child = node.children.get(tokens[i])
            if child is None:
                node.children[tokens[i]] = _Node(tokens[i:], self._clock)
                return
            k = 0
            while k < len(child.edge) and i + k < len(tokens) and child.edge[k] == tokens[i + k]:
                k += 1
            if k < len(child.edge):                 # diverges inside the edge: split it
                mid = _Node(child.edge[:k], self._clock)
                child.edge = child.edge[k:]
                mid.children[child.edge[0]] = child
                node.children[tokens[i]] = mid
                child = mid
            child.last_used = self._clock
            node, i = child, i + k

    @property
    def tokens_held(self) -> int:
        """Distinct tokens stored: the KV the tree keeps, before page rounding."""
        total, stack = 0, [self.root]
        while stack:
            n = stack.pop()
            total += len(n.edge)
            stack.extend(n.children.values())
        return total

    def edges(self) -> list[tuple[int, tuple, int]]:
        """(depth, edge tokens, number of children) for every node but the root, depth first."""
        out: list[tuple[int, tuple, int]] = []

        def walk(n: _Node, d: int) -> None:
            for c in n.children.values():
                out.append((d, c.edge, len(c.children)))
                walk(c, d + 1)
        walk(self.root, 1)
        return out


# ----------------------------------------------------------------------------------------------- #
# How a chat request becomes tokens (for the fake server)                                          #
# ----------------------------------------------------------------------------------------------- #


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def serialize_message(m: dict[str, Any]) -> list[str]:
    body = m.get("content") or ""
    if m.get("tool_calls"):
        body += json.dumps([{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                            for c in m["tool_calls"]], sort_keys=True)
    return [f"<|{m['role']}|>"] + tokenize(body)


def serialize_chat(messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]] | None) -> list[str]:
    """Tools first, then the messages: chat templates render tools near the top of the prompt."""
    out = tokenize(json.dumps(list(tools or []), sort_keys=True))
    for m in messages:
        out += serialize_message(m)
    return out


# ----------------------------------------------------------------------------------------------- #
# Tools the agent can call                                                                         #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def openai(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _schema(**props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": []}


def default_tools() -> list[Tool]:
    """Three tools backed by the book's own code, so an answer can be checked."""

    def sglang_recipe(name: str = "gpt-oss-20b-agentic") -> dict[str, Any]:
        launch = lp.build(name)
        return {"profile": name, "source": lp.PROFILES[name].source,
                "flags": [f for f, _ in launch.args], "env": launch.env}

    def kv_cache_bytes(layers: int = 52, kv_heads: int = 2, head_dim: int = 128, seq: int = 4096,
                       batch: int = 64, bytes_per_el: int = 1) -> dict[str, Any]:
        b = kvc.kv_bytes(layers, kv_heads, head_dim, seq, batch, bytes_per_el)
        return {"kv_bytes": b, "kv_gb": round(b / 1e9, 2)}

    def prefill_after_hit(prompt_tokens: int = 3300, matched_tokens: int = 1000,
                          page_size: int = 64) -> dict[str, Any]:
        return {"reused": lp.radix_reusable_tokens(matched_tokens, page_size),
                "prefill": lp.prefill_tokens(prompt_tokens, matched_tokens, page_size)}

    i = {"type": "integer"}
    return [
        Tool("sglang_recipe", "Return the flags and environment of a validated SGLang-TorchTPU "
             "launch profile from chapter 19.",
             _schema(name={"type": "string", "enum": list(lp.PROFILES), "default": "gpt-oss-20b-agentic"}),
             sglang_recipe),
        Tool("kv_cache_bytes", "KV cache bytes for a batch of sequences (chapter 17's formula).",
             _schema(layers={**i, "default": 52}, kv_heads={**i, "default": 2},
                     head_dim={**i, "default": 128}, seq={**i, "default": 4096},
                     batch={**i, "default": 64}, bytes_per_el={**i, "default": 1}),
             kv_cache_bytes),
        Tool("prefill_after_hit", "Tokens a request still prefills after a radix-cache hit, with the "
             "match floored to a page.",
             _schema(prompt_tokens={**i, "default": 3300}, matched_tokens={**i, "default": 1000},
                     page_size={**i, "default": 64}),
             prefill_after_hit),
    ]


SYSTEM_PROMPT = (
    "You are a TPU serving engineer helping a team move an agent workload onto SGLang-TorchTPU. "
    "Before you answer, call a tool whenever a question needs a number, a flag or a recipe; never "
    "guess a flag. Tools: sglang_recipe returns the flags of a validated launch profile; "
    "kv_cache_bytes applies the KV cache formula, two times layers times KV heads times head "
    "dimension times sequence length times batch times bytes per element; prefill_after_hit says "
    "how many prompt tokens still need prefill after a radix-cache hit, with the match floored to a "
    "whole KV page. Rules for answers: state the number with its unit, name the flag that controls "
    "it, say which source the flag comes from, and keep each answer under three sentences. When a "
    "question is about latency, separate time to first token, which prefill of the uncached part "
    "of the prompt dominates, from time per output token, which decode dominates. When a question "
    "is about memory, separate weights from KV cache and say whether the KV cache is fp8 or bf16. "
    "When a question is about prefix reuse, remember that the server only reuses the longest "
    "prefix it already holds, so anything that changes early in the prompt, such as a timestamp in "
    "the system prompt or a reordered tool list, makes every later token a miss.")

DEFAULT_TURNS = (
    "Use sglang_recipe: which flags does the gpt-oss-20b-agentic profile set?",
    "Use kv_cache_bytes: how much KV does a batch of 64 sequences of 4096 tokens need in fp8?",
    "Use prefill_after_hit: a 3300-token prompt matches 1000 cached tokens at page 64. What prefills?",
    "Why should the system prompt and the tool list stay byte-identical across turns?",
    "Summarize the serving plan in two sentences.",
)

# ----------------------------------------------------------------------------------------------- #
# The client                                                                                       #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass
class RequestRecord:
    turn: int
    kind: str                   # tool_call or answer
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    prompt_tokens: int
    cached_tokens: int | None   # None when the server did not report it (no --enable-cache-report)
    completion_tokens: int

    @property
    def hit(self) -> float | None:
        if self.cached_tokens is None or not self.prompt_tokens:
            return None
        return self.cached_tokens / self.prompt_tokens


def timed_chat_stream(lines, t0: float, clock=time.perf_counter) -> dict[str, Any]:
    """Consume a streamed chat completion; time the first and last content or tool-call delta.

    Content goes through chapter 18's `chunk_text`; tool-call deltas are accumulated by index, as
    OpenAI-compatible servers stream them (id and name in the first delta, arguments in pieces).
    """
    t_first = t_last = None
    n = 0
    text: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    for chunk in ch18.parse_sse(lines):
        if chunk.get("usage"):
            usage = chunk["usage"]
        got = False
        piece = ch18.chunk_text(chunk)
        if piece:
            text.append(piece)
            got = True
        for ch in chunk.get("choices", []):
            for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function",
                                                             "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["function"]["name"] += fn.get("name") or ""
                slot["function"]["arguments"] += fn.get("arguments") or ""
                got = True
        if got:
            now = clock()
            t_first = t_first if t_first is not None else now
            t_last = now
            n += 1
    t_end = clock()
    details = usage.get("prompt_tokens_details") or {}
    return {"content": "".join(text), "tool_calls": [calls[i] for i in sorted(calls)],
            "ttft_s": (t_first if t_first is not None else t_end) - t0,
            "tpot_s": (t_last - t_first) / (n - 1) if n > 1 else 0.0,
            "e2e_s": t_end - t0, "deltas": n,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": (int(details["cached_tokens"]) if details.get("cached_tokens") is not None
                              else None),
            "completion_tokens": int(usage.get("completion_tokens") or n)}


class AgentSession:
    """One agent conversation against an OpenAI-compatible server, timed request by request.

    `vary_system_prompt=True` prepends the request counter to the system prompt, the way a
    timestamp at the top of a prompt does, to show what a changed early token costs.
    """

    def __init__(self, base_url: str, model: str, tools: Sequence[Tool] | None = None,
                 system_prompt: str = SYSTEM_PROMPT, max_tokens: int = 128, timeout_s: float = 600.0,
                 vary_system_prompt: bool = False, max_tool_rounds: int = 3):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tools = {t.name: t for t in (default_tools() if tools is None else tools)}
        self.system_prompt = system_prompt
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        self.max_tokens, self.timeout_s = max_tokens, timeout_s
        self.vary_system_prompt = vary_system_prompt
        self.max_tool_rounds = max_tool_rounds
        self.records: list[RequestRecord] = []
        self.turn = 0

    def _request(self) -> dict[str, Any]:
        if self.vary_system_prompt:
            self.messages[0] = {"role": "system",
                                "content": f"Request {len(self.records) + 1}. {self.system_prompt}"}
        body: dict[str, Any] = {"model": self.model, "messages": self.messages,
                                "max_tokens": self.max_tokens, "temperature": 0, "stream": True,
                                "stream_options": {"include_usage": True}}
        if self.tools:
            # The same tool list on every request: it renders near the top of the prompt.
            body["tools"] = [t.openai() for t in self.tools.values()]
            body["tool_choice"] = "auto"
        t0 = time.perf_counter()
        with ch18._post(self.base_url, "/v1/chat/completions", body, self.timeout_s) as resp:
            out = timed_chat_stream(resp, t0)
        rec = RequestRecord(self.turn, "tool_call" if out["tool_calls"] else "answer",
                            out["ttft_s"] * 1e3, out["tpot_s"] * 1e3, out["e2e_s"] * 1e3,
                            out["prompt_tokens"], out["cached_tokens"], out["completion_tokens"])
        self.records.append(rec)
        return out

    def run_turn(self, user_message: str) -> str:
        """One user turn: call tools until the model answers."""
        self.turn += 1
        self.messages.append({"role": "user", "content": user_message})
        for _ in range(self.max_tool_rounds + 1):
            out = self._request()
            if not out["tool_calls"]:
                self.messages.append({"role": "assistant", "content": out["content"]})
                return out["content"]
            self.messages.append({"role": "assistant", "content": out["content"] or None,
                                  "tool_calls": out["tool_calls"]})
            for call in out["tool_calls"]:
                tool = self.tools.get(call["function"]["name"])
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                    result = tool.fn(**args) if tool else {"error": "unknown tool"}
                except (TypeError, ValueError, lp.ProfileError) as e:
                    result = {"error": str(e)}
                self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                      "content": json.dumps(result)})
        raise RuntimeError("the tool loop did not end in an answer")

    def run(self, turns: Sequence[str] = DEFAULT_TURNS) -> list[RequestRecord]:
        for t in turns:
            self.run_turn(t)
        return self.records


def first_per_turn(records: Sequence[RequestRecord]) -> dict[int, RequestRecord]:
    """The first request of each user turn: the one that carries the new user message."""
    out: dict[int, RequestRecord] = {}
    for r in records:
        out.setdefault(r.turn, r)
    return out


def ttft_speedups(records: Sequence[RequestRecord]) -> dict[int, float]:
    """TTFT of turn 1's first request divided by each turn's first request."""
    first = first_per_turn(records)
    t1 = first[min(first)].ttft_ms
    return {t: (t1 / r.ttft_ms if r.ttft_ms > 0 else float("inf")) for t, r in first.items()}


def format_records(records: Sequence[RequestRecord]) -> str:
    rows = ["turn  kind        TTFT ms  TPOT ms   E2E ms  prompt  cached  hit%",
            "----  ----------  -------  -------  -------  ------  ------  ----"]
    for r in records:
        cached = "  n/a " if r.cached_tokens is None else f"{r.cached_tokens:6d}"
        hit = " n/a" if r.hit is None else f"{100 * r.hit:4.0f}"
        rows.append(f"{r.turn:>4}  {r.kind:<10}  {r.ttft_ms:7.1f}  {r.tpot_ms:7.2f}  {r.e2e_ms:7.1f}  "
                    f"{r.prompt_tokens:6d}  {cached}  {hit}")
    return "\n".join(rows)


def scrape_metric(base_url: str, name: str = "sglang:cache_hit_rate",
                  timeout_s: float = 10.0) -> float | None:
    """Read one gauge from the server's Prometheus text (`--enable-metrics`); None if absent."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=timeout_s) as r:
            text = r.read().decode()
    except (urllib.error.URLError, OSError):
        return None
    vals = []
    for line in text.splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            try:
                vals.append(float(line.rsplit(" ", 1)[1]))
            except ValueError:
                pass
    return statistics.fmean(vals) if vals else None


def report(records: Sequence[RequestRecord]) -> list[str]:
    lines = [format_records(records)]
    sp = ttft_speedups(records)
    lines.append("first-request TTFT speedup vs turn 1: "
                 + ", ".join(f"t{t}={v:.1f}x" for t, v in sp.items()))
    later = [r.ttft_ms for t, r in first_per_turn(records).items() if t > 1]
    if later:
        p50 = ch18.percentile(later, 50)
        lines.append(f"turn 1 TTFT {first_per_turn(records)[1].ttft_ms:.1f} ms; "
                     f"turns 2+ median {p50:.1f} ms")
    if all(r.cached_tokens is None for r in records):
        lines.append("cached_tokens not reported: start the server with --enable-cache-report")
    return lines


# ----------------------------------------------------------------------------------------------- #
# A fake SGLang endpoint for CPU runs                                                              #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass
class FakeConfig:
    base_ms: float = 3.0                 # fixed cost per request
    prefill_ms_per_token: float = 0.10   # charged only for tokens the radix tree does not hold
    decode_ms_per_token: float = 1.0
    page_size: int = 16                  # the match is floored to a page; the recipes use 64
    enable_cache_report: bool = True     # mirrors --enable-cache-report
    enable_metrics: bool = True          # mirrors --enable-metrics


class _State:
    def __init__(self, cfg: FakeConfig):
        self.cfg = cfg
        self.tree = RadixTree(cfg.page_size)
        self.lock = threading.Lock()
        self.log: list[str] = []
        self.prompt_total = 0
        self.cached_total = 0
        self.call_seq = 0


def _fake_reply(body: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    msgs = body["messages"]
    last = msgs[-1]
    tools = body.get("tools") or []
    if tools and body.get("tool_choice", "auto") != "none" and last["role"] == "user":
        for t in tools:
            fn = t["function"]
            if fn["name"] in last["content"]:
                args = {k: v["default"] for k, v in fn["parameters"]["properties"].items()
                        if "default" in v}
                return "", [{"name": fn["name"], "arguments": json.dumps(args)}]
    if last["role"] == "tool":
        return f"The tool returned {last['content'][:120]}", []
    return ("Keep the system prompt and tools fixed so every turn reuses the cached prefix, "
            "and check the hit rate before trusting a latency number."), []


def _fake_completion(prompt: str, n: int) -> str:
    h = hashlib.sha256(prompt.encode()).hexdigest()
    words = []
    for i in range(n):
        h = hashlib.sha256((h + str(i)).encode()).hexdigest()
        words.append("t" + h[:4])
    return " " + " ".join(words)


def _handler(st: _State):
    cfg = st.cfg

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _send(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, b"", "text/plain")
            if self.path == "/metrics" and cfg.enable_metrics:
                with st.lock:
                    rate = st.cached_total / st.prompt_total if st.prompt_total else 0.0
                text = ("# HELP sglang:cache_hit_rate The prefix cache hit rate.\n"
                        "# TYPE sglang:cache_hit_rate gauge\n"
                        f"sglang:cache_hit_rate {rate:.4f}\n")
                return self._send(200, text.encode(), "text/plain; version=0.0.4")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/completions":
                text = _fake_completion(body["prompt"], int(body.get("max_tokens", 16)))
                data = json.dumps({"choices": [{"index": 0, "text": text, "finish_reason": "length"}]})
                return self._send(200, data.encode(), "application/json")
            if self.path != "/v1/chat/completions":
                return self._send(404, b"not found", "text/plain")
            toks = serialize_chat(body["messages"], body.get("tools"))
            with st.lock:
                cached = st.tree.reusable(toks)
                st.prompt_total += len(toks)
                st.cached_total += cached
                st.log.append(f"Prefill batch, #new-seq: 1, #new-token: {len(toks) - cached}, "
                              f"#cached-token: {cached}, #running-req: 0, #queue-req: 0, ")
            content, calls = _fake_reply(body)
            time.sleep((cfg.base_ms + (len(toks) - cached) * cfg.prefill_ms_per_token) / 1e3)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(obj):
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            n = 0
            out_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if calls:
                tool_calls = []
                for i, c in enumerate(calls):
                    with st.lock:
                        st.call_seq += 1
                        cid = f"call_{st.call_seq}"
                    tool_calls.append({"id": cid, "type": "function",
                                       "function": {"name": c["name"], "arguments": c["arguments"]}})
                    pieces = [c["arguments"][j:j + 12] for j in range(0, len(c["arguments"]), 12)] or [""]
                    for j, piece in enumerate(pieces):
                        if n:
                            time.sleep(cfg.decode_ms_per_token / 1e3)
                        tc = {"index": i, "function": {"arguments": piece}}
                        if j == 0:
                            tc.update({"id": cid, "type": "function"})
                            tc["function"]["name"] = c["name"]
                        send({"choices": [{"index": 0, "delta": {"tool_calls": [tc]},
                                           "finish_reason": None}]})
                        n += 1
                out_msg = {"role": "assistant", "content": None, "tool_calls": tool_calls}
                finish = "tool_calls"
            else:
                for piece in re.findall(r"\S+\s*", content):
                    if n:
                        time.sleep(cfg.decode_ms_per_token / 1e3)
                    send({"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
                    n += 1
                finish = "stop"
            send({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            if (body.get("stream_options") or {}).get("include_usage"):
                usage: dict[str, Any] = {"prompt_tokens": len(toks), "completion_tokens": n,
                                         "total_tokens": len(toks) + n}
                if cfg.enable_cache_report:
                    usage["prompt_tokens_details"] = {"cached_tokens": cached}
                send({"choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            # Like RadixAttention, keep the prompt and the generated turn in the tree.
            with st.lock:
                st.tree.insert(toks + serialize_message(out_msg))

    return H


class FakeSGLangServer:
    """Context manager: an OpenAI-style endpoint with a radix prefix cache on 127.0.0.1:<port>."""

    def __init__(self, cfg: FakeConfig | None = None):
        self.state = _State(cfg or FakeConfig())
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self.state))
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    @property
    def log(self) -> list[str]:
        return self.state.log

    def __enter__(self) -> "FakeSGLangServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# ----------------------------------------------------------------------------------------------- #
# CLI                                                                                              #
# ----------------------------------------------------------------------------------------------- #


def cpu_smoke() -> int:
    ok = True
    cfg = FakeConfig()
    with FakeSGLangServer(cfg) as srv:
        print(f"fake SGLang endpoint {srv.url}: {cfg.base_ms} ms + {cfg.prefill_ms_per_token} ms per "
              f"uncached token, decode {cfg.decode_ms_per_token} ms/token, page {cfg.page_size}")
        recs = AgentSession(srv.url, "fake-model").run()
        for line in report(recs):
            print(line)
        first = first_per_turn(recs)
        print(f"server log, last request: {srv.log[-1]}")
        rate = scrape_metric(srv.url)
        print(f"/metrics sglang:cache_hit_rate {rate:.3f}")
        ok &= first[1].cached_tokens == 0
        ok &= all(first[t].hit >= 0.9 for t in first if t > 1)
        ok &= all(first[t].ttft_ms < first[1].ttft_ms / 2 for t in first if t > 1)
        ok &= rate is not None and rate > 0.7
        ok &= "#cached-token" in srv.log[-1]
        ref = {"model": "fake-model", "max_tokens": 16,
               "outputs": ch18.greedy_outputs(srv.url, "fake-model", ch18.DEFAULT_PROMPTS, 16)}
        par = ch18.check_parity(ref, ch18.greedy_outputs(srv.url, "fake-model", ch18.DEFAULT_PROMPTS, 16))
        print(f"chapter 18 parity gate against this endpoint: {par.verdict} ({par.matched}/{par.total})")
        ok &= par.verdict == "PASS"

    with FakeSGLangServer(FakeConfig()) as srv:
        print("\nsame conversation, but the system prompt starts with a request counter:")
        bad = AgentSession(srv.url, "fake-model", vary_system_prompt=True).run()
        for line in report(bad):
            print(line)
        bad_hits = [r.hit for r in bad[1:]]
        print(f"hit rate after the first request: {min(bad_hits):.0%} to {max(bad_hits):.0%} "
              "(only the tool schemas, rendered before the system prompt, still match)")
        ok &= max(bad_hits) < 0.5
        ok &= all(v < 2 for v in ttft_speedups(bad).values())

    with FakeSGLangServer(FakeConfig(enable_cache_report=False, enable_metrics=False)) as srv:
        s = AgentSession(srv.url, "fake-model")
        s.run(DEFAULT_TURNS[:1])
        print(f"\nwithout --enable-cache-report: cached_tokens = {s.records[-1].cached_tokens}; "
              f"without --enable-metrics: /metrics -> {scrape_metric(srv.url)}")
        ok &= s.records[-1].cached_tokens is None and scrape_metric(srv.url) is None
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run against a local fake endpoint")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run the agent conversation against a server")
    r.add_argument("--base-url", default="http://localhost:30000")
    r.add_argument("--model", required=True)
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--timeout", type=float, default=600.0)
    r.add_argument("--no-tools", action="store_true", help="plain multi-turn chat, no tool schemas")
    r.add_argument("--vary-system-prompt", action="store_true",
                   help="change the first tokens on every request, to see the cost")
    r.add_argument("--metrics", action="store_true", help="read sglang:cache_hit_rate from /metrics")
    r.add_argument("--json", help="write the per-request records to this file")
    a = ap.parse_args(argv)
    if a.cpu_smoke:
        return cpu_smoke()
    if a.cmd != "run":
        ap.print_help()
        return 2
    s = AgentSession(a.base_url, a.model, tools=[] if a.no_tools else None, max_tokens=a.max_tokens,
                     timeout_s=a.timeout, vary_system_prompt=a.vary_system_prompt)
    recs = s.run()
    print("\n".join(report(recs)))
    if a.metrics:
        print(f"sglang:cache_hit_rate {scrape_metric(a.base_url)}")
    if a.json:
        Path(a.json).write_text(json.dumps([dataclasses.asdict(x) for x in recs], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

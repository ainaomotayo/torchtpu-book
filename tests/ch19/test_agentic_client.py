"""Tests for code/ch19_sglang/agentic_client.py.

The radix tree is checked by hand on small token lists. The fake server charges prefill only for
tokens its radix tree does not hold, so the first request of every turn after the first must have
a high hit rate and a much shorter TTFT than turn 1; a system prompt that changes on every request
must lose both. Timing bounds are loose (sleeps overshoot on a busy machine) but still catch a
client that times the wrong thing or a server that does not reuse its prefix.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "code" / "ch19_sglang" / "agentic_client.py"
FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ac = _load("ch19_agentic_client_t", PATH)


# ---- radix tree -------------------------------------------------------------------------------- #

def test_radix_tree_shares_prefixes_and_splits_edges():
    t = ac.RadixTree()
    t.insert(list("system-A1"))
    assert t.match(list("system-A1-more")) == 9
    t.insert(list("system-B1"))                 # diverges at index 7: the edge splits
    assert t.match(list("system-B1")) == 9
    assert t.match(list("system-A1")) == 9
    assert t.match(list("system-C")) == 7
    assert t.match(list("other")) == 0
    # "system-" stored once, then "A1" and "B1": 7 + 2 + 2 tokens
    assert t.tokens_held == 11
    depths = sorted((d, "".join(e)) for d, e, _ in t.edges())
    assert depths == [(1, "system-"), (2, "A1"), (2, "B1")]


def test_radix_tree_extends_a_branch_without_duplicating():
    t = ac.RadixTree()
    t.insert([1, 2, 3])
    t.insert([1, 2, 3, 4, 5])
    assert t.tokens_held == 5
    assert [(d, e) for d, e, _ in t.edges()] == [(1, (1, 2, 3)), (2, (4, 5))]


def test_reusable_is_floored_to_page():
    t = ac.RadixTree(page_size=4)
    t.insert(list(range(10)))
    assert t.match(list(range(10)) + [99]) == 10
    assert t.reusable(list(range(10)) + [99]) == 8
    with pytest.raises(ValueError):
        ac.RadixTree(page_size=0)


# ---- SSE parsing on fixtures ------------------------------------------------------------------- #

def _ticks():
    t = [0.0]

    def clock():
        t[0] += 0.010
        return t[0]
    return clock


def test_tool_call_stream_fixture():
    lines = (FIXTURES / "tool_call_stream.txt").read_bytes().splitlines()
    out = ac.timed_chat_stream(lines, 0.0, clock=_ticks())
    assert out["content"] == ""
    assert out["tool_calls"] == [{"id": "call_1", "type": "function",
                                  "function": {"name": "kv_cache_bytes",
                                               "arguments": '{"batch": 64, "seq": 4096}'}}]
    assert out["deltas"] == 3
    assert out["ttft_s"] == pytest.approx(0.010)          # first tool-call delta at the first tick
    assert out["tpot_s"] == pytest.approx(0.010)
    assert (out["prompt_tokens"], out["cached_tokens"]) == (3300, 2944)


def test_answer_without_cache_report_fixture():
    lines = (FIXTURES / "answer_no_cache_report.txt").read_bytes().splitlines()
    out = ac.timed_chat_stream(lines, 0.0, clock=_ticks())
    assert out["content"] == "Keep the prefix stable."
    assert out["cached_tokens"] is None
    rec = ac.RequestRecord(1, "answer", 1.0, 1.0, 1.0, out["prompt_tokens"], out["cached_tokens"], 3)
    assert rec.hit is None
    assert "n/a" in ac.format_records([rec])
    assert any("--enable-cache-report" in x for x in ac.report([rec]))


# ---- tools ------------------------------------------------------------------------------------- #

def test_tools_compute_from_book_code():
    tools = {t.name: t for t in ac.default_tools()}
    kv = tools["kv_cache_bytes"].fn()
    assert kv["kv_bytes"] == 2 * 52 * 2 * 128 * 4096 * 64 * 1
    assert tools["prefill_after_hit"].fn() == {"reused": 960, "prefill": 2340}
    rec = tools["sglang_recipe"].fn()
    assert "--enable-cache-report" in rec["flags"]
    for t in tools.values():
        json.dumps(t.openai())


# ---- end to end against the fake server -------------------------------------------------------- #

def test_turns_after_the_first_reuse_the_prefix_and_start_faster():
    with ac.FakeSGLangServer() as srv:
        recs = ac.AgentSession(srv.url, "m").run()
        first = ac.first_per_turn(recs)
        assert sorted(first) == [1, 2, 3, 4, 5]
        assert first[1].cached_tokens == 0
        for t in (2, 3, 4, 5):
            assert first[t].hit >= 0.9
            assert first[t].ttft_ms < first[1].ttft_ms / 2
        kinds = [r.kind for r in recs]
        assert kinds.count("tool_call") == 3                # turns 1 to 3 each call one tool
        assert "#cached-token" in srv.log[-1]
        rate = ac.scrape_metric(srv.url)
        assert rate is not None and 0.7 < rate <= 1.0


def test_changing_the_first_tokens_breaks_reuse():
    with ac.FakeSGLangServer() as srv:
        recs = ac.AgentSession(srv.url, "m", vary_system_prompt=True).run()
        assert max(r.hit for r in recs[1:]) < 0.5
        assert all(v < 2 for v in ac.ttft_speedups(recs).values())


def test_dropping_tools_on_one_turn_breaks_reuse():
    """The lesson behind the client: the tool list renders near the top, so dropping it changes the prefix."""
    with ac.FakeSGLangServer() as srv:
        s = ac.AgentSession(srv.url, "m")
        s.run(ac.DEFAULT_TURNS[:2])
        s.tools = {}
        s.run_turn("Summarize.")
        assert s.records[-1].hit < 0.1


def test_no_metrics_endpoint_without_flag():
    with ac.FakeSGLangServer(ac.FakeConfig(enable_metrics=False)) as srv:
        assert ac.scrape_metric(srv.url) is None


def test_chapter18_parity_gate_works_against_the_fake():
    ch18 = ac.ch18
    with ac.FakeSGLangServer() as srv:
        ref = {"model": "m", "max_tokens": 8,
               "outputs": ch18.greedy_outputs(srv.url, "m", ch18.DEFAULT_PROMPTS, 8)}
        assert ch18.check_parity(ref, ch18.greedy_outputs(srv.url, "m", ch18.DEFAULT_PROMPTS, 8)).verdict == "PASS"


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(PATH), "--cpu-smoke"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout

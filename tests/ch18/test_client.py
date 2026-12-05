"""Tests for code/ch18_vllm/client.py against a fake streaming server started in the test.

The fake sleeps base + prefill x prompt words before the first token and `decode` between tokens,
so the client's TTFT and TPOT have known targets. Bounds are loose because sleeps overshoot on a
busy CI machine; they still catch a client that times the wrong thing (TPOT including the first
token's wait, or TTFT taken after the stream ends).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "code" / "ch18_vllm" / "client.py"
FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cl = _load("ch18_client", PATH)


# ---- SSE parsing on fixtures ------------------------------------------------------------------- #

def test_parse_completions_stream_fixture():
    lines = (FIXTURES / "completions_stream.txt").read_bytes().splitlines()
    chunks = list(cl.parse_sse(lines))
    assert len(chunks) == 5                     # 4 text chunks + 1 usage chunk; [DONE] ends it
    assert "".join(cl.chunk_text(c) for c in chunks) == " Paris, and it is"
    assert chunks[-1]["usage"] == {"prompt_tokens": 5, "completion_tokens": 4}


def test_parse_chat_stream_fixture_ignores_role_only_chunk():
    lines = (FIXTURES / "chat_stream.txt").read_text().splitlines()
    chunks = list(cl.parse_sse(lines))
    texts = [cl.chunk_text(c) for c in chunks]
    assert texts[0] == ""                       # the role chunk carries no token
    assert "".join(texts) == "TPUs use systolic arrays."


def test_timed_stream_with_a_fake_clock():
    # tokens arrive at t = 0.25, 0.30, 0.35, 0.40 after a request sent at t = 0
    lines = (FIXTURES / "completions_stream.txt").read_bytes().splitlines()
    ticks = iter([0.25, 0.30, 0.35, 0.40, 0.41])
    r = cl.timed_stream(lines, 0.0, clock=lambda: next(ticks))
    assert r.ttft_s == pytest.approx(0.25)
    assert r.tpot_s == pytest.approx(0.05)      # (0.40 - 0.25) / (4 - 1)
    assert r.e2e_s == pytest.approx(0.41)
    assert (r.tokens, r.prompt_tokens, r.completion_tokens) == (4, 5, 4)


def test_single_token_has_no_tpot():
    lines = ['data: {"choices": [{"index": 0, "text": "x"}]}', "data: [DONE]"]
    ticks = iter([0.1, 0.2])
    r = cl.timed_stream(lines, 0.0, clock=lambda: next(ticks))
    assert r.tokens == 1 and r.tpot_s == 0.0


# ---- against the fake server ------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def server():
    cfg = cl.FakeConfig(base_ms=5.0, prefill_ms_per_token=0.5, decode_ms_per_token=15.0)
    with cl.FakeStreamingServer(cfg) as srv:
        yield srv


@pytest.mark.parametrize("chat", [False, True])
def test_stream_measures_ttft_and_tpot(server, chat):
    r = cl.stream_completion(server.url, "m", cl.synthetic_prompt(100, 0), max_tokens=10, chat=chat)
    assert r.tokens == 10 and r.completion_tokens == 10 and r.prompt_tokens == 100
    assert 0.050 <= r.ttft_s <= 0.5            # 5 ms + 100 x 0.5 ms = 55 ms
    assert 0.014 <= r.tpot_s <= 0.060          # 15 ms between tokens
    assert r.e2e_s >= r.ttft_s + 9 * 0.014


def test_bench_summary(server):
    s, results = cl.run_bench(server.url, "m", requests=8, concurrency=4, prompt_words=20, max_tokens=6)
    assert s.requests == 8 and len(results) == 8
    assert 0.014 * 1e3 <= s.median_tpot_ms <= 60
    assert s.p99_ttft_ms >= s.median_ttft_ms
    assert s.output_tokens_per_s > 0


def test_smoke(server):
    assert len(cl.smoke(server.url, "m").split()) == 128


def test_parity_pass_and_fail(server):
    ref = {"outputs": cl.greedy_outputs(server.url, "m", cl.DEFAULT_PROMPTS, 8)}
    assert cl.check_parity(ref, cl.greedy_outputs(server.url, "m", cl.DEFAULT_PROMPTS, 8)).verdict == "PASS"
    with cl.FakeStreamingServer(cl.FakeConfig(corrupt=True, decode_ms_per_token=0)) as bad:
        res = cl.check_parity(ref, cl.greedy_outputs(bad.url, "m", cl.DEFAULT_PROMPTS, 8))
    assert res.verdict == "FAIL" and res.matched == 0
    assert all(m["first_diff_char"] > 0 for m in res.mismatches)   # first half of the text still matches


def test_parity_reports_missing_output():
    res = cl.check_parity({"outputs": {"a": "xyz"}}, {})
    assert res.verdict == "FAIL" and res.mismatches[0]["first_diff_char"] == 0


# ---- arithmetic -------------------------------------------------------------------------------- #

def test_compare_with_floor():
    assert "61%" in cl.compare_with_floor(23.58, 14.37)          # chapter 17's case study reading
    assert "BELOW" in cl.compare_with_floor(10.0, 14.37)
    with pytest.raises(ValueError):
        cl.compare_with_floor(0, 1)


def test_percentile_nearest_rank():
    xs = list(range(1, 101))
    assert cl.percentile(xs, 50) == 50
    assert cl.percentile(xs, 99) == 99
    assert cl.percentile([7.0], 99) == 7.0


# ---- CLI ---------------------------------------------------------------------------------------- #

def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(PATH), "--cpu-smoke"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.rstrip().endswith("cpu-smoke: OK")


def test_cli_record_and_parity(server, tmp_path):
    ref = tmp_path / "ref.json"
    rec = subprocess.run([sys.executable, str(PATH), "record", "--base-url", server.url, "--model", "m",
                          "--max-tokens", "6", "--out", str(ref)], capture_output=True, text=True, timeout=120)
    assert rec.returncode == 0, rec.stderr
    assert len(json.loads(ref.read_text())["outputs"]) == len(cl.DEFAULT_PROMPTS)
    par = subprocess.run([sys.executable, str(PATH), "parity", "--base-url", server.url, "--model", "m",
                          "--reference", str(ref)], capture_output=True, text=True, timeout=120)
    assert par.returncode == 0 and "parity PASS" in par.stdout

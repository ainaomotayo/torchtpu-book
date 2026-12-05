"""Tests for code/ch20_llm_d/scorer_sim.py.

Hand checks:
* llm_d_architecture_router_scheduling.md: scores 0.8 (weight 2.0) and 0.5 (weight 1.0) sum to 2.1.
* llm_d_architecture_kv_management_kv_indexer.md: for block keys [B0..B4], a pod holding B0..B3
  scores 4, a pod holding B0, B1 scores 2, and a pod holding only B3 and B4 scores 0.
* With weights 3 (prefix) and 2 (queue), a pod holding more than 2/3 of a prompt outscores an empty
  pod with an empty queue even when its own queue is the longest: 3 x 0.7 + 0 = 2.1 > 0 + 2 = 2.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "code" / "ch20_llm_d" / "scorer_sim.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ss = _load("ch20_scorer_sim_t", PATH)


def test_weighted_sum_matches_the_scheduling_doc():
    assert ss.weighted_score({"a": 0.8, "b": 0.5}, {"a": 2.0, "b": 1.0}) == pytest.approx(2.1)
    with pytest.raises(ValueError):
        ss.weighted_score({"a": 1.2}, {"a": 1.0})


def test_block_keys_are_chained_and_only_cover_full_blocks():
    a = ss.block_keys(list(range(200)), 64)
    b = ss.block_keys(list(range(128)) + [999] * 72, 64)
    assert len(a) == 3 and len(b) == 3          # 200 // 64 = 3 full blocks; the tail is not keyed
    assert a[:2] == b[:2] and a[2] != b[2]
    # A block with the same tokens at a different position has a different key.
    c = ss.block_keys([7] * 128, 64)
    assert c[0] != c[1]
    assert ss.block_keys(list(range(200)), 64) == a   # deterministic across calls and processes


def test_longest_prefix_example_from_the_indexer_doc():
    keys = ss.block_keys(list(range(5 * 64)), 64)
    pod_a = set(keys[:4])
    pod_b = set(keys[:2])
    pod_c = {keys[3], keys[4]}
    assert ss.longest_prefix(keys, pod_a.__contains__) == 4
    assert ss.longest_prefix(keys, pod_b.__contains__) == 2
    assert ss.longest_prefix(keys, pod_c.__contains__) == 0


def test_lru_evicts_chain_tails_first():
    keys = ss.block_keys(list(range(4 * 64)), 64)
    lru = ss.LRUBlocks(capacity=3)
    lru.touch(keys)
    assert lru.evictions == 1 and keys[0] in lru and keys[3] not in lru
    assert ss.longest_prefix(keys, lru.__contains__) == 3


def test_reusable_blocks_always_leaves_the_last_token():
    assert ss.reusable_blocks(128, 2, 64) == 1     # 128 tokens: block 1 holds the last token
    assert ss.reusable_blocks(129, 2, 64) == 2
    assert ss.reusable_blocks(1000, 3, 64) == 3


def test_prefix_two_thirds_beats_any_queue():
    pods = [ss.Pod("hot", ss.LRUBlocks(100), busy_until_ms=1000.0), ss.Pod("cold", ss.LRUBlocks(100))]
    keys = ss.block_keys(list(range(10 * 64)), 64)
    pods[0].cache.touch(keys[:7])
    d = ss.make_router("prefix-precise").route(pods, keys, now_ms=0.0)
    assert d.pod == 0
    assert d.totals[0] == pytest.approx(3 * 0.7 + 2 * 0.0)
    assert d.totals[1] == pytest.approx(3 * 0.0 + 2 * 1.0)


def test_round_robin_rotates():
    r = ss.make_router("round-robin")
    pods = [ss.Pod(str(i), ss.LRUBlocks(10)) for i in range(3)]
    assert [r.route(pods, [], 0.0).pod for _ in range(5)] == [0, 1, 2, 0, 1]


def test_unknown_router():
    with pytest.raises(ValueError):
        ss.make_router("random")


def test_prefix_aware_beats_round_robin_on_sessions():
    reqs = ss.sessions_workload()
    assert len(reqs) == 16 * 6
    res = {r.router: r for r in ss.compare(reqs)}
    rr, pp, pa = res["round-robin"], res["prefix-precise"], res["prefix-approx"]
    assert pp.hit_rate > rr.hit_rate + 0.2
    assert pa.hit_rate > rr.hit_rate + 0.2
    assert pp.ttft(0.5) < rr.ttft(0.5) / 2
    assert sum(pp.per_pod) == len(reqs)
    # Each session stays on one pod under prefix-aware routing.
    pods_per_session = {}
    for s in pp.served:
        pods_per_session.setdefault(s.session, set()).add(s.pod)
    assert sum(len(v) == 1 for v in pods_per_session.values()) >= 14


def test_round_robin_still_reuses_the_system_prompt():
    rr = ss.simulate(ss.sessions_workload(), "round-robin")
    # 2,048 of each prompt's first-turn tokens are a system prompt every pod soon holds.
    assert 0.5 < rr.hit_rate < 0.8


def test_hot_prefix_affinity_without_a_gate_piles_onto_one_pod():
    reqs = ss.hot_prefix_workload()
    res = {r.router: r for r in ss.compare(reqs, ("round-robin", "prefix-precise", "affinity-gated"))}
    assert res["prefix-precise"].per_pod == [96, 0, 0, 0]
    assert res["prefix-precise"].ttft(0.9) > 2 * res["affinity-gated"].ttft(0.9)
    assert min(res["affinity-gated"].per_pod) > 0
    assert res["affinity-gated"].hit_rate > 0.9


def test_reset_is_invisible_to_the_approximate_index():
    reqs = ss.sessions_workload()
    res = {r.router: r for r in ss.compare(reqs, ("prefix-approx", "prefix-precise"), resets={40: 1})}
    assert res["prefix-approx"].overpredicted_tokens > 0
    assert res["prefix-precise"].overpredicted_tokens == 0
    no_reset = ss.simulate(reqs, "prefix-approx")
    assert no_reset.overpredicted_tokens == 0


def test_more_cache_never_hurts_prefix_aware_hit_rate():
    reqs = ss.sessions_workload()
    small = ss.simulate(reqs, "prefix-precise", capacity_blocks=64).hit_rate
    big = ss.simulate(reqs, "prefix-precise", capacity_blocks=512).hit_rate
    assert big >= small


def test_cli_json(tmp_path):
    out = tmp_path / "r.json"
    rc = ss.main(["--workload", "hot", "--routers", "round-robin,affinity-gated", "--json", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert [d["router"] for d in data] == ["round-robin", "affinity-gated"]
    assert {"hit_rate", "ttft_p50_ms", "requests_per_pod"} <= set(data[0])


def test_cpu_smoke_runs():
    out = subprocess.run([sys.executable, str(PATH), "--cpu-smoke"], capture_output=True, text=True,
                         timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.strip().endswith("cpu-smoke: OK")
    assert "prefix-aware vs round-robin" in out.stdout

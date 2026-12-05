#!/usr/bin/env python3
"""Prefix-cache-aware routing versus round-robin, simulated in pure Python (chapter 20).

The llm-d Endpoint Picker (EPP) picks a model server pod for every request in three steps:
filters narrow the candidates, scorers give each candidate a score in [0, 1], and a picker takes the
highest weighted sum (https://llm-d.ai/docs/architecture/router/scheduling: "Scorer A (weight 2.0) returns 0.8
and Scorer B (weight 1.0) returns 0.5, the endpoint's final score is (0.8 * 2.0) + (0.5 * 1.0) =
2.1"). This file reproduces that pipeline at the level of detail that decides cache hit rates:

* Prompts are split into fixed-size blocks (64 tokens, the `approx-prefix-cache-producer` default)
  and each block's key is a hash chained on its parent's key, so a block is only reusable when every
  block before it is cached too (https://llm-d.ai/docs/architecture/kv-management/kv-indexer: "a server can reuse
  a cached block only if it holds the unbroken prefix leading up to it").
* Every pod keeps its own LRU cache of block keys with a fixed capacity, as a model server's prefix
  cache does in HBM, and evicts the least recently used blocks when it is full.
* A pod runs prefills one after another. A prefill costs a fixed overhead plus a time per uncached
  token; cached tokens cost nothing. TTFT is the wait for the pod plus the prefill. Decode is not
  modelled: it shows up in neither the hit rate nor the comparison between routers.
* Five routers:
    round-robin     what a plain Kubernetes Service does: ignore the request and rotate.
    least-loaded    a queue scorer alone: send each request where the least work is waiting.
    prefix-approx   prefix-cache-scorer (weight 3) + queue scorer (weight 2), the two weights of the
                    configuration guide's recommended profile that this model has, fed by an
                    EPP-side LRU index of which prefixes were *sent* to which pod: it learns from its
                    own decisions and cannot see evictions (the approximate implementation).
    prefix-precise  the same weights, fed by the pods' actual cache contents, as if every pod
                    published its KV events to the EPP with no delay (the precise implementation).
    affinity-gated  the optimized baseline's shape: an affinity filter keeps only pods that hold
                    at least half of the prompt, unless even the least busy of them already has more
                    than a wait budget of prefill queued (a saturation override), then a load
                    scorer picks the least loaded remaining pod. The threshold and the budget here
                    are simulation parameters, not llm-d defaults.

With weights 3 and 2, a pod that holds more than two thirds of a prompt always outscores a pod that
holds none, however long its queue: 3 x 2/3 = 2 is the most the queue scorer can make up. The
hot-prefix workload shows what that does, and why the well-lit paths gate affinity on load.

The default per-token prefill time, 0.039 ms, is one v7x chip prefilling Muse Glimmer 30B at about
25.7k tokens per second (chapter 17, from Google's TorchTPU announcement). The workloads are
illustrative, not measurements: what the simulation shows is the mechanism (a session's turns land
on the pod that holds its history, the fleet's cache is divided rather than duplicated, and pure
affinity piles a hot prefix onto one pod), not a number to quote for a real deployment.

Usage (from the repository root):
  python code/ch20_llm_d/scorer_sim.py --cpu-smoke
  python code/ch20_llm_d/scorer_sim.py --workload sessions --pods 4 --capacity-blocks 256
  python code/ch20_llm_d/scorer_sim.py --workload hot --json results.json
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import statistics
import struct
import sys
from collections import OrderedDict
from typing import Callable, Sequence

BLOCK_TOKENS = 64            # approx-prefix-cache-producer blockSizeTokens default (configuration guide)
PREFIX_WEIGHT = 3.0          # recommended profile: prefix-cache-scorer weight 3.0
LOAD_WEIGHT = 2.0            # recommended profile: queue-scorer weight 2.0
PREFILL_MS_PER_TOKEN = 1000.0 / 25_700   # ~25.7k tokens/s per v7x chip, Muse Glimmer 30B (chapter 17)
PREFILL_OVERHEAD_MS = 5.0    # fixed cost per request (scheduling, the last partial block); illustrative

ROUTERS = ("round-robin", "least-loaded", "prefix-approx", "prefix-precise", "affinity-gated")


# ----------------------------------------------------------------------------------------------- #
# Blocks and caches                                                                                #
# ----------------------------------------------------------------------------------------------- #

def block_keys(tokens: Sequence[int], block: int = BLOCK_TOKENS) -> list[bytes]:
    """Chained keys of the full blocks of ``tokens``: key i hashes key i-1 and block i's tokens.

    Only full blocks get a key; the trailing partial block is always computed. Two prompts share
    key i exactly when their first (i + 1) * block tokens are identical. The hash is BLAKE2b, so keys
    are the same in every process; vLLM's own block hashes depend on PYTHONHASHSEED, which is why the
    llm-d TPU guides pin PYTHONHASHSEED=0 across engines that must agree on them.
    """
    if block <= 0:
        raise ValueError("block must be positive")
    keys: list[bytes] = []
    parent = b"root"
    for start in range(0, len(tokens) - len(tokens) % block, block):
        chunk = struct.pack(f"<{block}q", *tokens[start:start + block])
        parent = hashlib.blake2b(parent + chunk, digest_size=8).digest()
        keys.append(parent)
    return keys


def longest_prefix(keys: Sequence[bytes], holds: Callable[[bytes], bool]) -> int:
    """Number of leading keys that ``holds`` reports, stopping at the first gap.

    A pod that holds blocks 3 and 4 but not block 0 scores 0: those blocks are unusable without the
    chain before them.
    """
    n = 0
    for k in keys:
        if not holds(k):
            break
        n += 1
    return n


class LRUBlocks:
    """A set of block keys with least-recently-used eviction at ``capacity`` keys."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._d: OrderedDict[bytes, None] = OrderedDict()
        self.evictions = 0

    def __contains__(self, key: bytes) -> bool:
        return key in self._d

    def __len__(self) -> int:
        return len(self._d)

    def touch(self, keys: Sequence[bytes]) -> None:
        """Insert or refresh a chain of ``keys``, then evict from the cold end.

        The chain is refreshed from its last block to its first, so the first block is the most
        recently used: under pressure a chain loses its end before its start, and what remains is
        still a usable prefix.
        """
        for k in reversed(keys):
            if k in self._d:
                self._d.move_to_end(k)
            else:
                self._d[k] = None
        while len(self._d) > self.capacity:
            self._d.popitem(last=False)
            self.evictions += 1


@dataclasses.dataclass
class Pod:
    name: str
    cache: LRUBlocks
    busy_until_ms: float = 0.0
    requests: int = 0

    def cached_blocks(self, keys: Sequence[bytes]) -> int:
        return longest_prefix(keys, self.cache.__contains__)


# ----------------------------------------------------------------------------------------------- #
# Requests and workloads                                                                           #
# ----------------------------------------------------------------------------------------------- #

@dataclasses.dataclass(frozen=True)
class Request:
    rid: int
    session: str
    arrival_ms: float
    prompt: tuple[int, ...]
    reply: tuple[int, ...]


def _tokens(base: int, n: int) -> tuple[int, ...]:
    return tuple(range(base, base + n))


def sessions_workload(system_prompts: int = 4, sessions: int = 16, turns: int = 6,
                      system_tokens: int = 2048, user_tokens: int = 64, reply_tokens: int = 192,
                      interval_ms: float = 25.0, seed: int = 0) -> list[Request]:
    """Multi-turn sessions: each session belongs to one of ``system_prompts`` system prompts and
    resends its whole history on every turn. Within a round every session sends one turn, in a
    shuffled order, so consecutive requests usually come from different sessions."""
    rng = random.Random(seed)
    history: dict[str, tuple[int, ...]] = {}
    out: list[Request] = []
    rid = 0
    for t in range(turns):
        order = list(range(sessions))
        rng.shuffle(order)
        for s in order:
            name = f"s{s}"
            if t == 0:
                history[name] = _tokens((s % system_prompts) * 10_000_000, system_tokens)
            base = 1_000_000_000 + s * 1_000_000 + t * 10_000
            prompt = history[name] + _tokens(base, user_tokens)
            reply = _tokens(base + 5_000, reply_tokens)
            history[name] = prompt + reply
            out.append(Request(rid, name, rid * interval_ms, prompt, reply))
            rid += 1
    return out


def hot_prefix_workload(requests: int = 96, system_tokens: int = 4096, user_tokens: int = 128,
                        reply_tokens: int = 64, interval_ms: float = 5.0) -> list[Request]:
    """Single-turn requests that all share one long system prompt (a hot prefix) and differ only in
    a short question: every pod can reuse the prefix once it has seen it once."""
    shared = _tokens(0, system_tokens)
    return [Request(i, f"q{i}", i * interval_ms,
                    shared + _tokens(2_000_000_000 + i * 10_000, user_tokens),
                    _tokens(2_000_000_000 + i * 10_000 + 5_000, reply_tokens))
            for i in range(requests)]


WORKLOADS = {"sessions": sessions_workload, "hot": hot_prefix_workload}


# ----------------------------------------------------------------------------------------------- #
# Scoring and routers                                                                              #
# ----------------------------------------------------------------------------------------------- #

def weighted_score(scores: dict[str, float], weights: dict[str, float]) -> float:
    """Sum of weight x score over scorers; each score must be in [0, 1] (scheduling.md)."""
    total = 0.0
    for name, s in scores.items():
        if not 0.0 <= s <= 1.0:
            raise ValueError(f"scorer {name} returned {s}, outside [0, 1]")
        total += weights.get(name, 1.0) * s
    return total


def queue_scores(pods: Sequence[Pod], now_ms: float) -> list[float]:
    """1 for the pod with the least queued work, 0 for the most, linear between."""
    waits = [max(0.0, p.busy_until_ms - now_ms) for p in pods]
    hi = max(waits)
    return [1.0 if hi == 0 else 1.0 - w / hi for w in waits]


@dataclasses.dataclass
class Decision:
    pod: int
    predicted_cached_blocks: int
    scores: list[dict[str, float]]
    totals: list[float]


class Router:
    """Base: ``route`` picks a pod index; ``observe`` lets an index learn from the decision."""

    name = "base"

    def route(self, pods: Sequence[Pod], keys: Sequence[bytes], now_ms: float) -> Decision:
        raise NotImplementedError

    def observe(self, pod: int, keys: Sequence[bytes]) -> None:
        pass


class RoundRobin(Router):
    name = "round-robin"

    def __init__(self):
        self._next = 0

    def route(self, pods, keys, now_ms):
        i = self._next % len(pods)
        self._next += 1
        return Decision(i, 0, [{} for _ in pods], [0.0 for _ in pods])


class Scored(Router):
    """Filter (none) -> weighted scorers -> max-score picker, ties to the pod with fewer requests."""

    def __init__(self, name: str, prefix_weight: float, load_weight: float,
                 index: str = "precise", lru_capacity_per_server: int = 31_250):
        if index not in ("precise", "approx", "none"):
            raise ValueError(index)
        self.name = name
        self.weights = {"prefix-cache-scorer": prefix_weight, "queue-scorer": load_weight}
        self.index = index
        self._approx: list[LRUBlocks] = []
        self._lru_capacity = lru_capacity_per_server

    def _matched(self, pods, i, keys) -> int:
        if self.index == "precise":
            return pods[i].cached_blocks(keys)
        if self.index == "approx":
            while len(self._approx) < len(pods):
                self._approx.append(LRUBlocks(self._lru_capacity))
            return longest_prefix(keys, self._approx[i].__contains__)
        return 0

    def route(self, pods, keys, now_ms):
        q = queue_scores(pods, now_ms)
        per_pod, totals, matched = [], [], []
        for i in range(len(pods)):
            m = self._matched(pods, i, keys)
            s = {"prefix-cache-scorer": (m / len(keys)) if keys else 0.0, "queue-scorer": q[i]}
            matched.append(m)
            per_pod.append(s)
            totals.append(weighted_score(s, self.weights))
        best = max(range(len(pods)), key=lambda i: (totals[i], -pods[i].requests, -i))
        return Decision(best, matched[best], per_pod, totals)

    def observe(self, pod, keys):
        if self.index == "approx":
            self._approx[pod].touch(keys)


class AffinityGated(Router):
    """Affinity filter with a saturation override, then the least-loaded pod.

    Sticky pods hold at least ``threshold`` of the prompt's blocks. The filter keeps only them,
    unless even the least busy sticky pod already has more than ``max_wait_ms`` of prefill work
    queued; then every pod stays a candidate, and the request warms a new pod. The picker takes the
    candidate with the least queued work, preferring more cached blocks on a tie.
    """

    name = "affinity-gated"

    def __init__(self, threshold: float = 0.5, max_wait_ms: float = 50.0):
        self.threshold = threshold
        self.max_wait_ms = max_wait_ms

    def route(self, pods, keys, now_ms):
        n = len(keys) or 1
        matched = [p.cached_blocks(keys) for p in pods]
        wait = [max(0.0, p.busy_until_ms - now_ms) for p in pods]
        sticky = [i for i in range(len(pods)) if matched[i] / n >= self.threshold]
        cands = sticky
        if not sticky or min(wait[i] for i in sticky) > self.max_wait_ms:
            cands = list(range(len(pods)))
        q = queue_scores(pods, now_ms)
        best = max(cands, key=lambda i: (q[i], matched[i], -pods[i].requests, -i))
        scores = [{"prefix-cache-scorer": matched[i] / n, "queue-scorer": q[i]} for i in range(len(pods))]
        totals = [q[i] if i in cands else 0.0 for i in range(len(pods))]
        return Decision(best, matched[best], scores, totals)


def make_router(name: str, lru_capacity_per_server: int = 31_250) -> Router:
    if name == "round-robin":
        return RoundRobin()
    if name == "least-loaded":
        return Scored(name, 0.0, 1.0, index="none")
    if name == "prefix-approx":
        return Scored(name, PREFIX_WEIGHT, LOAD_WEIGHT, "approx", lru_capacity_per_server)
    if name == "prefix-precise":
        return Scored(name, PREFIX_WEIGHT, LOAD_WEIGHT, "precise")
    if name == "affinity-gated":
        return AffinityGated()
    raise ValueError(f"unknown router {name!r}; choose from {ROUTERS}")


# ----------------------------------------------------------------------------------------------- #
# Simulation                                                                                       #
# ----------------------------------------------------------------------------------------------- #

@dataclasses.dataclass
class Served:
    rid: int
    session: str
    pod: int
    prompt_tokens: int
    reused_tokens: int
    predicted_tokens: int
    ttft_ms: float


@dataclasses.dataclass
class Result:
    router: str
    served: list[Served]
    pods: list[Pod]

    @property
    def hit_rate(self) -> float:
        p = sum(s.prompt_tokens for s in self.served)
        return sum(s.reused_tokens for s in self.served) / p if p else 0.0

    @property
    def predicted_rate(self) -> float:
        p = sum(s.prompt_tokens for s in self.served)
        return sum(s.predicted_tokens for s in self.served) / p if p else 0.0

    @property
    def overpredicted_tokens(self) -> int:
        """Tokens the router's index said the chosen pod held that the pod did not have."""
        return sum(max(0, s.predicted_tokens - s.reused_tokens) for s in self.served)

    @property
    def overpredicted_requests(self) -> int:
        return sum(1 for s in self.served if s.predicted_tokens > s.reused_tokens)

    def ttft(self, q: float) -> float:
        xs = sorted(s.ttft_ms for s in self.served)
        if not xs:
            return 0.0
        k = min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))
        return xs[k]

    @property
    def mean_ttft(self) -> float:
        return statistics.fmean(s.ttft_ms for s in self.served) if self.served else 0.0

    @property
    def per_pod(self) -> list[int]:
        return [p.requests for p in self.pods]

    def summary(self) -> dict:
        return {"router": self.router, "hit_rate": round(self.hit_rate, 4),
                "predicted_hit_rate": round(self.predicted_rate, 4),
                "overpredicted_tokens": self.overpredicted_tokens,
                "ttft_p50_ms": round(self.ttft(0.5), 1), "ttft_p90_ms": round(self.ttft(0.9), 1),
                "ttft_mean_ms": round(self.mean_ttft, 1), "requests_per_pod": self.per_pod,
                "evictions": sum(p.cache.evictions for p in self.pods)}


def reusable_blocks(prompt_len: int, cached_blocks: int, block: int = BLOCK_TOKENS) -> int:
    """Cached blocks that can be used: at least the last prompt token is always computed."""
    return min(cached_blocks, max(0, (prompt_len - 1) // block))


def simulate(requests: Sequence[Request], router: str | Router, pods: int = 4,
             capacity_blocks: int = 256, block: int = BLOCK_TOKENS,
             ms_per_token: float = PREFILL_MS_PER_TOKEN, overhead_ms: float = PREFILL_OVERHEAD_MS,
             lru_capacity_per_server: int = 31_250,
             resets: dict[int, int] | None = None) -> Result:
    """Route ``requests`` in arrival order and serve each prefill on its pod, FIFO per pod.

    ``resets`` maps a request id to a pod index whose cache is cleared just before that request is
    routed, as a pod restart or a weight reload does. A precise index learns it from the pod's
    AllBlocksCleared event; the approximate index does not see it.
    """
    r = router if isinstance(router, Router) else make_router(router, lru_capacity_per_server)
    fleet = [Pod(f"pod-{i}", LRUBlocks(capacity_blocks)) for i in range(pods)]
    served: list[Served] = []
    for req in sorted(requests, key=lambda x: (x.arrival_ms, x.rid)):
        if resets and req.rid in resets:
            p = fleet[resets[req.rid]]
            p.cache = LRUBlocks(p.cache.capacity)
        keys = block_keys(req.prompt, block)
        d = r.route(fleet, keys, req.arrival_ms)
        pod = fleet[d.pod]
        reused = reusable_blocks(len(req.prompt), pod.cached_blocks(keys), block) * block
        predicted = reusable_blocks(len(req.prompt), d.predicted_cached_blocks, block) * block
        start = max(req.arrival_ms, pod.busy_until_ms)
        prefill = overhead_ms + ms_per_token * (len(req.prompt) - reused)
        pod.busy_until_ms = start + prefill
        pod.requests += 1
        # The engine caches the prompt and the reply it generates (the next turn resends both).
        pod.cache.touch(block_keys(req.prompt + req.reply, block))
        r.observe(d.pod, keys)
        served.append(Served(req.rid, req.session, d.pod, len(req.prompt), reused, predicted,
                             start - req.arrival_ms + prefill))
    return Result(r.name, served, fleet)


def compare(requests: Sequence[Request], routers: Sequence[str] = ROUTERS, **kw) -> list[Result]:
    """Run the same requests through each router on a fresh fleet."""
    return [simulate(requests, name, **kw) for name in routers]


def format_table(results: Sequence[Result]) -> str:
    rows = [f"{'router':<15} {'hit rate':>8} {'TTFT p50':>9} {'TTFT p90':>9} {'mean':>8}  requests per pod",
            f"{'-' * 15} {'-' * 8} {'-' * 9} {'-' * 9} {'-' * 8}  {'-' * 16}"]
    for res in results:
        rows.append(f"{res.router:<15} {res.hit_rate:>7.1%} {res.ttft(0.5):>7.1f}ms "
                     f"{res.ttft(0.9):>7.1f}ms {res.mean_ttft:>6.1f}ms  {res.per_pod}")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------- #
# CLI                                                                                              #
# ----------------------------------------------------------------------------------------------- #

def cpu_smoke() -> bool:
    ok = True
    print("== 1. Multi-turn sessions: 16 sessions x 6 turns, 4 system prompts, 4 pods of 256 blocks ==")
    reqs = sessions_workload()
    res = {r.router: r for r in compare(reqs)}
    print(format_table(res.values()))
    rr, pp = res["round-robin"], res["prefix-precise"]
    print(f"prefix-aware vs round-robin: hit rate {rr.hit_rate:.1%} -> {pp.hit_rate:.1%}, "
          f"median TTFT {rr.ttft(0.5):.1f} -> {pp.ttft(0.5):.1f} ms")
    ok &= pp.hit_rate > rr.hit_rate + 0.2 and pp.ttft(0.5) < rr.ttft(0.5)
    ok &= res["prefix-approx"].hit_rate > rr.hit_rate + 0.2

    print("\n== 2. One hot prefix: 96 single-turn requests, 5 ms apart, share a 4,096-token prompt ==")
    hot = {r.router: r for r in compare(hot_prefix_workload(),
                                        ("round-robin", "prefix-precise", "affinity-gated"))}
    print(format_table(hot.values()))
    pw, ag = hot["prefix-precise"], hot["affinity-gated"]
    print(f"weighted affinity sends {max(pw.per_pod)} of {len(pw.served)} requests to one pod "
          f"(p90 TTFT {pw.ttft(0.9):.0f} ms); the gated filter spreads them (p90 {ag.ttft(0.9):.0f} ms) "
          f"and keeps a {ag.hit_rate:.1%} hit rate")
    ok &= max(pw.per_pod) > 0.9 * len(pw.served) and pw.ttft(0.9) > 2 * ag.ttft(0.9)
    ok &= ag.hit_rate > 0.9

    print("\n== 3. Pod 1 restarts after 40 requests: the approximate index cannot see it ==")
    reset = {r.router: r for r in compare(reqs, ("prefix-approx", "prefix-precise"), resets={40: 1})}
    for name, r in reset.items():
        print(f"{name:<15} hit rate {r.hit_rate:6.1%}; {r.overpredicted_requests:>2} requests routed on "
              f"{r.overpredicted_tokens:>6,} tokens the index believed cached but the pod no longer had")
    pa, pr = reset["prefix-approx"], reset["prefix-precise"]
    ok &= pa.overpredicted_tokens > 1_000 and pr.overpredicted_tokens == 0
    ok &= pr.hit_rate >= pa.hit_rate

    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return bool(ok)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the three built-in scenarios")
    ap.add_argument("--workload", choices=sorted(WORKLOADS), default="sessions")
    ap.add_argument("--routers", default=",".join(ROUTERS), help="comma-separated router names")
    ap.add_argument("--pods", type=int, default=4)
    ap.add_argument("--capacity-blocks", type=int, default=256, help="prefix cache blocks per pod")
    ap.add_argument("--block", type=int, default=BLOCK_TOKENS, help="tokens per block")
    ap.add_argument("--ms-per-token", type=float, default=PREFILL_MS_PER_TOKEN)
    ap.add_argument("--json", help="write per-router summaries to this file")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return 0 if cpu_smoke() else 1
    reqs = WORKLOADS[args.workload]()
    results = compare(reqs, [r.strip() for r in args.routers.split(",") if r.strip()],
                      pods=args.pods, capacity_blocks=args.capacity_blocks, block=args.block,
                      ms_per_token=args.ms_per_token)
    print(format_table(results))
    if args.json:
        with open(args.json, "w") as f:
            json.dump([r.summary() for r in results], f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

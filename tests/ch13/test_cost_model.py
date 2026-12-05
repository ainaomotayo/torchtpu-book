"""Tests for code/ch13_collectives/cost_model.py."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch13_collectives" / "cost_model.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch13_cost_model", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cm = _load()
ct = cm.collective_time
GB = 1e9


def test_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown collective"):
        ct("broadcast", 1024, 4, 90 * GB)


@pytest.mark.parametrize("n", [0, -1, 2.0, True])
def test_rejects_bad_n(n):
    with pytest.raises(ValueError, match="n must be"):
        ct("all_gather", 1024, n, 90 * GB)


def test_rejects_bad_bandwidth_and_bytes():
    with pytest.raises(ValueError):
        ct("all_reduce", 1024, 4, 0.0)
    with pytest.raises(ValueError):
        ct("all_reduce", -1, 4, 90 * GB)


@pytest.mark.parametrize("kind", cm.KINDS)
def test_single_rank_is_free(kind):
    assert ct(kind, 2**30, 1, 90 * GB, hop_latency=1e-6) == 0.0


def test_all_gather_matches_scaling_book_v5e_example():
    # sharding.md Pop Quiz 2: bf16[2048, 8192] over a v5e axis of 4 with no wraparound link,
    # 4.5e10 B/s one way: "3 * 8.4e6 / 4.5e10 = 560us".
    t = ct("all_gather", 2048 * 8192 * 2, 4, 45 * GB, bidirectional=False)
    assert t * 1e6 == pytest.approx(559.2, rel=1e-3)


def test_reduce_scatter_costs_the_same_as_all_gather():
    for n in (2, 4, 8, 16):
        assert ct("reduce_scatter", 2**24, n, 90 * GB) == ct("all_gather", 2**24, n, 90 * GB)


def test_all_reduce_is_twice_all_gather():
    for n in (2, 3, 8, 16):
        for bid in (True, False):
            ag = ct("all_gather", 2**26, n, 90 * GB, bidirectional=bid)
            ar = ct("all_reduce", 2**26, n, 90 * GB, bidirectional=bid)
            assert ar == pytest.approx(2 * ag)


def test_bidirectional_halves_the_ring_time():
    for kind in ("all_gather", "reduce_scatter", "all_reduce"):
        one = ct(kind, 2**26, 8, 90 * GB, bidirectional=False)
        two = ct(kind, 2**26, 8, 90 * GB, bidirectional=True)
        assert one == pytest.approx(2 * two)


def test_large_ring_approaches_v_over_w_ici():
    # The scaling book's limit: T(AllGather) = V / W_ici with W_ici = 2 * link_bw.
    v = 2**30
    t = ct("all_gather", v, 4096, 90 * GB)
    assert t == pytest.approx(v / (2 * 90 * GB), rel=1e-3)


def test_all_to_all_quarter_of_all_gather_for_the_same_array():
    # Same logical array V_total: the all-to-all buffer per rank is V_total / n.
    n, v_total = 64, 2**30
    a2a = ct("all_to_all", v_total // n, n, 90 * GB)
    ag = ct("all_gather", v_total, n, 90 * GB)
    assert a2a == pytest.approx(v_total / (8 * 90 * GB))
    assert ag / a2a == pytest.approx(4 * (n - 1) / n)


def test_all_to_all_unidirectional_half_of_all_gather():
    # sharding.md Question 10: on a one-way ring AllToAll is half an AllGather of the same array.
    n, v_total = 8, 2**30
    a2a = ct("all_to_all", v_total // n, n, 90 * GB, bidirectional=False)
    ag = ct("all_gather", v_total, n, 90 * GB, bidirectional=False)
    assert a2a == pytest.approx(ag / 2)


def test_all_to_all_odd_ring_counts_shortest_paths():
    # n = 5: distances 1, 2, 2, 1 -> 6 = floor(25 / 4) chunk-hops per rank.
    v = 5 * 1000
    t = ct("all_to_all", v, 5, 1.0)
    assert t == pytest.approx(v * 6 / (2 * 5))


def test_latency_floor_for_tiny_buffers():
    # sharding.md: a hop costs about 1 us; small gathers are latency-bound.
    t = ct("all_gather", 256, 4, 45 * GB, hop_latency=1e-6)
    assert t == pytest.approx(2e-6)  # ceil(3 / 2) = 2 hops on a bidirectional ring of 4
    t = ct("all_gather", 256, 4, 45 * GB, bidirectional=False, hop_latency=1e-6)
    assert t == pytest.approx(3e-6)


def test_latency_crossover_is_where_terms_meet():
    x = cm.latency_crossover_bytes("all_reduce", 16, 90 * GB, 1e-6)
    bw = cm.bandwidth_time("all_reduce", int(x), 16, 90 * GB)
    lat = cm.ring_steps("all_reduce", 16) * 1e-6
    assert bw == pytest.approx(lat, rel=1e-6)
    assert math.isinf(cm.latency_crossover_bytes("all_gather", 1, 90 * GB, 1e-6))


def test_time_independent_of_ring_size_when_bandwidth_bound():
    # The scaling book's takeaway: for a fixed array, AllGather time barely depends on n.
    t8 = ct("all_gather", 2**30, 8, 90 * GB)
    t64 = ct("all_gather", 2**30, 64, 90 * GB)
    assert t64 / t8 == pytest.approx((63 / 64) / (7 / 8))
    assert 1.0 < t64 / t8 < 1.15


def test_cli_prints_table(capsys):
    assert cm.main(["--n", "8"]) == 0
    out = capsys.readouterr().out
    assert "all_to_all" in out and "latency-bound below" in out

"""Tests for code/ch24_evidence/bench.py (CPU only).

Hand checks:
* README training log (torch_tpu examples/muse_glimmer_30b/pure_pytorch_fsdp_trainloop/README.md),
  steps 1 to 4: mean (17.040 + 17.202 + 17.101 + 17.073) / 4 = 17.104 s; 40,960 / 17.104 =
  2,394.8 tokens/s per rank. All five steps: 5 x 40,960 / 119.803 s = 1,709.5 tokens/s.
* Muse Glimmer decode, StaticCache steps 2 to 20: mean 23.58 ms, the case study's own figure.
* perflab's docstring: times [15, 10, 10, 2] -> overhead (15 + 10 + 10 + 2) - 2 x 4 = 29.
"""
from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch24_evidence" / "bench.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch24_bench", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


B = _load()


# ---- steady_state -------------------------------------------------------------------------------

def test_steady_state_keys_and_values():
    st = B.steady_state([100.0, 1.0, 2.0, 3.0, 4.0], warmup=1)
    for key in ("p50", "p90", "p99", "mean", "std", "n"):
        assert key in st
    assert st["n"] == 4
    assert st["mean"] == pytest.approx(2.5)
    assert st["std"] == pytest.approx(math.sqrt(5 / 3))   # sample std of 1..4
    assert (st["p50"], st["p90"], st["p99"]) == (2.0, 4.0, 4.0)   # nearest-rank
    assert st["min"] == 1.0 and st["max"] == 4.0


@pytest.mark.parametrize("warmup,n", [(3, 3), (4, 3), (10, 3), (1, 1), (0, 0)])
def test_steady_state_rejects_empty_window(warmup, n):
    with pytest.raises(ValueError):
        B.steady_state([1.0] * n, warmup)


def test_steady_state_rejects_negative_warmup_and_bad_times():
    with pytest.raises(ValueError):
        B.steady_state([1.0, 2.0], -1)
    with pytest.raises(ValueError):
        B.steady_state([1.0, float("nan")], 0)


def test_single_step_has_zero_std():
    st = B.steady_state([5.0, 2.0], warmup=1)
    assert st["n"] == 1 and st["std"] == 0.0 and st["p99"] == 2.0


def test_percentile_is_chapter_21s():
    assert B.percentile is B.slo_check.percentile
    xs = list(range(1, 101))
    st = B.steady_state([float(x) for x in xs], 0)
    assert (st["p50"], st["p90"], st["p99"]) == (50.0, 90.0, 99.0)


def test_warmup_changes_the_tail_not_the_median():
    # The case study's own window (steps 2 to 20) includes two settling steps (24.66, 24.29 ms).
    d = B.GLIMMER_DECODE_STATIC_MS
    a, b = B.steady_state(d, 1), B.steady_state(d, 3)
    assert round(a["mean"], 2) == 23.58
    assert a["p50"] == b["p50"] == 23.43
    assert a["p99"] == 24.66 and b["p99"] == 23.69
    assert a["std"] > 3 * b["std"]


# ---- published logs -----------------------------------------------------------------------------

def test_training_log_steady_and_naive():
    t, tok = B.GLIMMER_TRAIN_STEP_S, B.GLIMMER_TRAIN_TOKENS_PER_RANK
    assert B.steady_throughput(t, 1, tok) == pytest.approx(40_960 / 17.104, rel=1e-6)
    assert B.naive_throughput(t, tok) == pytest.approx(5 * 40_960 / 119.803, rel=1e-6)
    assert B.naive_throughput(t, tok) / B.steady_throughput(t, 1, tok) == pytest.approx(0.714, abs=1e-3)


def test_training_log_matches_printed_tps():
    # The README prints TPS per rank = 40,960 / duration, from the unrounded duration (3 decimals shown).
    for s, tps in zip(B.GLIMMER_TRAIN_STEP_S, B.GLIMMER_TRAIN_TPS_PER_RANK):
        assert 40_960 / s == pytest.approx(tps, rel=5e-5)


def test_decode_cold_tokens_per_second():
    d = B.GLIMMER_DECODE_STATIC_MS
    cold = 20 / ((B.GLIMMER_DECODE_PREFILL_MS + sum(d)) / 1000)
    assert cold == pytest.approx(0.485, abs=0.001)
    assert B.steady_throughput(d, 1, 1000.0) == pytest.approx(42.4, abs=0.05)


# ---- warm-up rules ------------------------------------------------------------------------------

def test_perflab_warmup_rule():
    assert B.warmup_steps([1, 2, 2, 2, 2]) == 3
    assert B.warmup_steps([100, 120, 130, 130]) == 4
    assert B.warmup_steps([2, 2, 2, 2]) == 2           # stable from the start: still 2 steps
    assert B.warmup_steps([1, 2, 2, 2, 2, 2, 2], min_warmup=5) == 5
    with pytest.raises(ValueError):
        B.warmup_steps([1, 2, 3, 4], max_warmup=4)


def test_perflab_overhead_example():
    assert B.warmup_overhead([15, 10, 10, 2], 4) == 29
    # README log with min_warmup_steps 1 and only run 0 compiling: warm-up ends at run 1
    # (2 steps), overhead 51.387 - 17.040. With perflab's default of 10 it would not end at all.
    assert B.warmup_overhead(B.GLIMMER_TRAIN_STEP_S, 2) == pytest.approx(34.347)
    with pytest.raises(ValueError):
        B.warmup_overhead([1.0], 2)


def test_slow_prefix():
    assert B.slow_prefix(B.GLIMMER_TRAIN_STEP_S) == 1
    assert B.slow_prefix(B.GLIMMER_DECODE_STATIC_MS) == 1
    dyn = [19969.41, 21985.62, 4908.23, 25.57, 24.83, 24.15, 24.10, 23.97, 24.04, 24.03]
    assert B.slow_prefix(dyn) == 3
    assert B.slow_prefix([1.0, 1.0, 1.0]) == 0


# ---- compare ------------------------------------------------------------------------------------

def test_compare_single_runs_use_flat_tolerance():
    c = B.compare([178.61], [178.30])
    assert c["verdict"] == "within noise" and not c["variance_known"]
    assert c["threshold"] == pytest.approx(0.05)
    c = B.compare([178.61], [122.51])
    assert c["verdict"] == "better" and c["ratio"] == pytest.approx(0.686, abs=1e-3)


def test_compare_noise_widens_threshold():
    base = [100.0, 110.0, 90.0, 105.0, 95.0]
    cand = [92.0, 102.0, 82.0, 97.0, 87.0]    # 8% faster on average, same spread
    c = B.compare(base, cand)
    assert c["variance_known"] and c["threshold"] > 0.05
    assert c["verdict"] == "within noise"
    tight = B.compare([100.0, 100.5, 99.5], [92.0, 92.5, 91.5])
    assert tight["verdict"] == "better" and tight["threshold"] == pytest.approx(0.05)


def test_compare_direction():
    assert B.compare([2000.0], [2300.0], lower_is_better=False)["verdict"] == "better"
    assert B.compare([2000.0], [2300.0])["verdict"] == "worse"
    with pytest.raises(ValueError):
        B.compare([], [1.0])


# ---- goodput ------------------------------------------------------------------------------------

def test_goodput_counts_both_slos():
    recs = [{"ttft_ms": 500, "tpot_ms": 50, "completion_tokens": 10},
            {"ttft_ms": 4000, "tpot_ms": 50, "completion_tokens": 10},   # TTFT breach
            {"ttft_ms": 500, "tpot_ms": 150, "completion_tokens": 10},   # TPOT breach
            {"ttft_ms": 500, "tpot_ms": 0.0, "completion_tokens": 1}]    # no TPOT: TTFT only
    g = B.goodput(recs, 2.0, 3000, 100)
    assert g["within_slo"] == 2 and g["fraction"] == 0.5
    assert g["goodput_rps"] == 1.0 and g["throughput_rps"] == 2.0


def test_time_steps_counts_and_syncs():
    calls = []
    times = B.time_steps(lambda: calls.append("s"), 7, lambda: calls.append("y"))
    assert len(times) == 7 and calls == ["s", "y"] * 7


def test_cpu_smoke_runs():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout


def test_perflab_default_min_warmup_outlasts_a_five_step_log():
    assert B.PERFLAB_MIN_WARMUP == 10 and B.PERFLAB_MAX_WARMUP == 20
    with pytest.raises(ValueError):
        B.warmup_steps([1, 2, 2, 2, 2], min_warmup=B.PERFLAB_MIN_WARMUP)
    counts = [1, 2] + [2] * 10                 # stable from step 1 on, 12 steps logged
    assert B.warmup_steps(counts, min_warmup=B.PERFLAB_MIN_WARMUP) == 10

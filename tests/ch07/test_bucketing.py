"""Tests for code/ch07_dynamic_shapes/bucketing.py (CPU only)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch07_dynamic_shapes" / "bucketing.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch07_bucketing", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bk = _load()
BUCKETS = [128, 256, 512, 1024]


# ---- bucket_for ----------------------------------------------------------------------------------

@pytest.mark.parametrize("n,want", [(0, 128), (1, 128), (17, 128), (128, 128), (129, 256),
                                    (256, 256), (257, 512), (600, 1024), (1024, 1024)])
def test_bucket_for_smallest_bucket_at_or_above(n, want):
    assert bk.bucket_for(n, BUCKETS) == want


def test_bucket_for_single_bucket():
    assert bk.bucket_for(5, [8]) == 8


def test_bucket_for_matches_linear_scan():
    buckets = bk.power_of_two_buckets(16, 4096)
    for n in range(0, 4097, 7):
        assert bk.bucket_for(n, buckets) == min(b for b in buckets if b >= n)


def test_bucket_for_too_large_raises():
    with pytest.raises(ValueError, match="exceeds the largest bucket"):
        bk.bucket_for(1025, BUCKETS)


@pytest.mark.parametrize("buckets", [[], [256, 128], [128, 128, 256], [128, 512, 256]])
def test_bucket_for_empty_or_unsorted_raises(buckets):
    with pytest.raises(ValueError):
        bk.bucket_for(10, buckets)


@pytest.mark.parametrize("buckets", [[0, 128], [-8, 128], [1.5, 128]])
def test_bucket_for_non_positive_or_non_int_buckets_raise(buckets):
    with pytest.raises(ValueError):
        bk.bucket_for(1, buckets)


def test_bucket_for_negative_n_raises():
    with pytest.raises(ValueError):
        bk.bucket_for(-1, BUCKETS)


# ---- padding_waste and helpers -------------------------------------------------------------------

def test_padding_waste_zero_when_lengths_fill_buckets():
    assert bk.padding_waste([128, 256, 1024], BUCKETS) == 0.0


def test_padding_waste_exact_value():
    # 17 -> 128, 130 -> 256: padded 384 slots, 147 real.
    assert bk.padding_waste([17, 130], BUCKETS) == pytest.approx((384 - 147) / 384)


def test_padding_waste_single_bucket_is_one_minus_mean_fill():
    lengths = [100, 200, 300]
    assert bk.padding_waste(lengths, [400]) == pytest.approx(1 - 600 / 1200)


def test_padding_waste_rejects_empty_and_oversized():
    with pytest.raises(ValueError):
        bk.padding_waste([], BUCKETS)
    with pytest.raises(ValueError):
        bk.padding_waste([2000], BUCKETS)


def test_bucket_set_builders():
    assert bk.power_of_two_buckets(16, 2048) == [16, 32, 64, 128, 256, 512, 1024, 2048]
    assert bk.power_of_two_buckets(128, 1000) == [128, 256, 512, 1024]
    assert bk.linear_buckets(128, 512) == [128, 256, 384, 512]
    assert bk.linear_buckets(128, 513) == [128, 256, 384, 512, 640]


def test_more_buckets_waste_less_on_the_synthetic_lengths():
    lengths = bk.synthetic_lengths()
    assert len(lengths) == 2000 and min(lengths) >= 16 and max(lengths) <= 2048
    rows = {name: (used, waste) for name, used, waste in bk.tradeoff(lengths, {
        "one": [2048], "p2": bk.power_of_two_buckets(16, 2048), "lin": bk.linear_buckets(128, 2048)})}
    assert rows["one"][0] == 1
    assert rows["one"][1] > rows["p2"][1] > rows["lin"][1]


def test_pad_to_bucket_pads_along_dim_and_keeps_length():
    x = torch.ones(2, 17, 4)
    y, n = bk.pad_to_bucket(x, 1, BUCKETS)
    assert y.shape == (2, 128, 4) and n == 17
    assert torch.equal(y[:, :17], x) and y[:, 17:].abs().sum() == 0
    z, m = bk.pad_to_bucket(torch.ones(3, 256), -1, BUCKETS)
    assert z.shape == (3, 256) and m == 256


# ---- documented bounded-dynamism buckets (model) -------------------------------------------------

def test_docs_example_bucket_17_to_128():
    # dynamic_shapes.md: step 2 compiles the [17, 128] bucket.
    assert bk.bounded_dynamism_buckets(17) == [128]


def test_docs_bucket_grid_is_multiples_of_128():
    # dynamic_shapes.md: [lower_bound, 128], [129, 256], ...
    assert bk.bounded_dynamism_buckets(17, num_buckets=3) == [128, 256, 384]
    assert bk.bounded_dynamism_buckets(128, num_buckets=2) == [128, 256]
    assert bk.bounded_dynamism_buckets(129, num_buckets=2) == [256, 384]


def test_docs_upper_bound_caps_first_bucket():
    # mark_dynamic(kv, 2, min=16, max=128): the first bucket reaches max and is capped at it.
    assert bk.bounded_dynamism_buckets(16, upper_bound=128) == [128]
    assert bk.bounded_dynamism_buckets(16, num_buckets=4, upper_bound=100) == [100]
    assert bk.bounded_dynamism_buckets(16, num_buckets=1, upper_bound=1000) == [1000]


def test_later_bucket_reaching_upper_bound_stops_on_grid():
    assert bk.bounded_dynamism_buckets(300, num_buckets=8, upper_bound=700) == [384, 512, 640, 768]


@pytest.mark.parametrize("k", [0, 9])
def test_bucket_count_limits(k):
    with pytest.raises(ValueError):
        bk.bounded_dynamism_buckets(17, num_buckets=k)


# ---- Dynamo compile counts on the CPU ------------------------------------------------------------

def test_growing_cat_dynamic_false_recompiles_every_step():
    assert bk.count_growing_cat(6, dynamic=False) == 6


def test_growing_cat_dynamic_none_compiles_twice_on_cpu():
    # Static first, then automatic dynamic after the size changes. TorchTPU adds a third compile on
    # the TPU for the padded output layout (dynamic_shapes.md); the CPU has no such step.
    assert bk.count_growing_cat(10, dynamic=None) == 2


def test_mark_dynamic_compiles_once():
    assert bk.count_growing_cat(10, dynamic=None, mark=(16, 128)) == 1


def test_mark_dynamic_recompiles_past_max():
    # 16 + 20 = 36 > max = 30: the range guard fails and Dynamo compiles again.
    assert bk.count_growing_cat(20, dynamic=None, mark=(16, 30)) > 1


def test_counter_agrees_with_dynamo_counters_when_available():
    n = bk.count_growing_cat(5, dynamic=False)
    graphs = bk.dynamo_unique_graphs()
    if graphs is None:
        pytest.skip("torch._dynamo.utils.counters not available in this build")
    assert graphs == n == 5


def test_static_cache_two_compiles_and_matches_growing_cache():
    r = bk.static_cache_run(prompt_len=8, steps=12)
    assert r["compiles"] == 2
    assert r["filled"] == 20
    assert r["max_abs_diff"] < 1e-5


def test_static_cache_compiles_do_not_grow_with_steps():
    assert bk.static_cache_run(prompt_len=8, steps=4)["compiles"] == \
        bk.static_cache_run(prompt_len=8, steps=24)["compiles"]


def test_bucketed_requests_one_compile_per_bucket_used():
    lens = [17, 130, 600, 1000, 90, 400, 31, 700, 129, 1024]
    assert bk.bucketed_requests(lens, None) == len(set(lens))
    assert bk.bucketed_requests(lens, BUCKETS) == len(bk.buckets_used(lens, BUCKETS)) == 4


def test_fail_on_recompile_raises_after_warmup():
    msg = bk.fail_on_recompile_demo()
    if "not available" in msg:
        pytest.skip(msg)
    assert msg.startswith("RuntimeError")


# ---- script entry points -------------------------------------------------------------------------

def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CPU smoke: OK" in r.stdout


def test_tpu_path_without_tpu_exits_2():
    if bk.tpu_available():
        pytest.skip("a TPU is present")
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2
    assert "--cpu-smoke" in r.stdout

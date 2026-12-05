"""Tests for code/ch14_fsdp/fsdp_memory.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch14_fsdp" / "fsdp_memory.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch14_fsdp_memory", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


fm = _load()
GiB = 2**30


def test_default_is_twelve_bytes_per_parameter():
    assert fm.memory_per_chip(1e9, 1) == pytest.approx(12e9)


def test_scaling_book_rule_of_thumb():
    # https://jax-ml.github.io/scaling-book/training/: bf16 params + fp32 Adam = 10 bytes/param; a 96 GB v5p chip fits
    # about 9B parameters with pure data parallelism.
    assert fm.memory_per_chip(1e9, 1, 2, 0, 8) == pytest.approx(10e9)
    assert 96e9 / fm.memory_per_chip(1, 1, *fm.POLICIES["scaling_book"]) == pytest.approx(9.6e9)


def test_state_divides_by_shards():
    one = fm.memory_per_chip(70.4e9, 1, 4, 4, 8)
    for n in (2, 8, 64, 1024):
        assert fm.memory_per_chip(70.4e9, n, 4, 4, 8) == pytest.approx(one / n)


def test_llama3_70b_fp32_master_on_64_shards():
    assert fm.LLAMA3_70B_PARAMS == pytest.approx(70.4e9)
    assert fm.memory_per_chip(fm.LLAMA3_70B_PARAMS, 64, 4, 4, 8) / GiB == pytest.approx(16.39, abs=0.01)


@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_non_positive_shards(bad):
    with pytest.raises(ValueError):
        fm.memory_per_chip(1e9, bad)


def test_rejects_negative_bytes():
    with pytest.raises(ValueError):
        fm.memory_per_chip(1e9, 8, bytes_grad=-2)


def test_min_shards_to_fit():
    # 70.4B x 16 B = 1126.4e9 B; v6e 32 GiB per device -> 33 shards; v7x 96 GiB -> 11.
    assert fm.min_shards_to_fit(fm.LLAMA3_70B_PARAMS, fm.HBM_PER_DEVICE["v6e"], 4, 4, 8) == 33
    assert fm.min_shards_to_fit(fm.LLAMA3_70B_PARAMS, fm.HBM_PER_DEVICE["v7x"], 4, 4, 8) == 11
    # keeping half the HBM for activations doubles the requirement
    assert fm.min_shards_to_fit(fm.LLAMA3_70B_PARAMS, fm.HBM_PER_DEVICE["v7x"], 4, 4, 8, headroom=0.5) == 22
    with pytest.raises(ValueError):
        fm.min_shards_to_fit(1e9, 1e9, headroom=1.0)


def test_allgather_peak():
    assert fm.allgather_peak_bytes(1e9) == pytest.approx(4e9)  # bf16, two layers in flight
    assert fm.allgather_peak_bytes(1e9, gather_bytes=2, layers_in_flight=80) == pytest.approx(160e9)
    with pytest.raises(ValueError):
        fm.allgather_peak_bytes(1e9, layers_in_flight=0)


def test_comm_bytes_per_step():
    # n = 1: nothing moves
    assert fm.fsdp_comm_bytes_per_step(1e9, 1) == 0
    # bf16 gather twice + fp32 reduce-scatter once = 8 bytes per parameter, times (n-1)/n
    assert fm.fsdp_comm_bytes_per_step(1e9, 4) == pytest.approx(8e9 * 3 / 4)
    assert fm.fsdp_comm_bytes_per_step(1e9, 4, regathers_in_backward=0) == pytest.approx(6e9 * 3 / 4)


def test_llama3_8b_active_params_and_flops():
    p = fm.dense_decoder_active_params(**fm.LLAMA3_8B)
    assert p == 7_504_924_672  # embedding excluded, output head included
    f = fm.dense_decoder_flops_per_token(**fm.LLAMA3_8B, seq_len=8192)
    assert f == 6 * p + 32 * 6 * 32 * 256 * 8192


def test_mfu_reproduces_llama3_8b_v6e8_recipe():
    # torchtitan/experiments/tpu/recipes/trillium/llama3-8b/v6e-8/README.md:
    # TPS/chip 5,383, MFU 33.96%, seq 8192, v6e (918e12 bf16 FLOP/s per chip).
    f = fm.dense_decoder_flops_per_token(**fm.LLAMA3_8B, seq_len=8192)
    got = fm.mfu(5383, f, fm.PEAK_BF16_FLOPS_PER_CHIP["v6e"])
    assert got * 100 == pytest.approx(33.96, abs=0.005)


def test_mfu_per_device_vs_per_chip_trap():
    f = 1e9
    per_chip = fm.mfu(2000, f, fm.PEAK_BF16_FLOPS_PER_CHIP["v7x"])
    mixed = fm.mfu(1000, f, fm.PEAK_BF16_FLOPS_PER_CHIP["v7x"])  # per-device rate, per-chip peak
    assert per_chip == pytest.approx(2 * mixed)
    with pytest.raises(ValueError):
        fm.mfu(1, 1, 0)


def test_cli_runs(capsys):
    assert fm.main([]) == 0
    out = capsys.readouterr().out
    assert "33.96%" in out and "fits v7x" in out

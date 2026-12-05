"""Tests for code/ch16_case_study/mfu.py: the case study's published MFU, reproduced."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "code" / "ch16_case_study"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mfu = _load("ch16_mfu", DIR / "mfu.py")
est = _load("ch16_estimate", DIR / "estimate.py")
N = est.param_counts()["active"]          # 26,509,949,440: Muse Glimmer 30B without the embedding


def test_six_n_definition():
    assert mfu.mfu(1000, 1e9, 6e12) == pytest.approx(1.0)
    assert mfu.mfu_forward_only(1000, 1e9, 2e12) == pytest.approx(1.0)


def test_wraps_ch14_helper():
    assert mfu.mfu(5600, N, mfu.PEAK_V7X_CHIP) == pytest.approx(
        mfu.fsdp_memory.mfu(5600, 6 * N, mfu.fsdp_memory.PEAK_BF16_FLOPS_PER_CHIP["v7x"]))


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        mfu.mfu(1, 1, 0)
    with pytest.raises(ValueError):
        mfu.mfu(-1, 1, 1)


def test_case_study_published_mfu_38_percent():
    # https://pytorch.org/blog/introducing-torchtpu/: this example, 4 v7x chips, seq 5,120: "~5.6k TPS per TPU
    # with 38% MFU". Stated rounding: throughput to 0.1k, MFU to a whole percent.
    lo, hi = mfu.mfu_interval(5600, 100, N, mfu.PEAK_V7X_CHIP)
    assert mfu.consistent(38, 1.0, (lo, hi))
    assert mfu.mfu(5600, N, mfu.PEAK_V7X_CHIP) * 100 == pytest.approx(38.6, abs=0.05)


def test_case_study_published_mfu_32_percent_long_sequence():
    lo, hi = mfu.mfu_interval(4600, 100, N, mfu.PEAK_V7X_CHIP)
    assert mfu.consistent(32, 1.0, (lo, hi))


@pytest.mark.parametrize("row", est.PUBLISHED_6N, ids=lambda r: r["label"])
def test_every_published_out_of_box_figure(row):
    k = 2 if row["phase"] == "prefill" else 6
    iv = mfu.mfu_interval(row["tps_chip"], row["tps_step"], N, mfu.PEAK_V7X_CHIP, k)
    assert mfu.consistent(row["mfu_pct"], 1.0, iv)


def test_counting_the_embedding_does_not_reproduce():
    total = est.param_counts()["total"]
    iv = mfu.mfu_interval(5600, 100, total, mfu.PEAK_V7X_CHIP)
    assert not mfu.consistent(38, 1.0, iv)       # 40.2 to 40.9%: the embedding is not a matmul


def test_per_rank_equals_per_chip_when_units_match():
    # 2,800 TPS per rank (case study's upper end) is 5,600 per chip: same MFU either way.
    assert mfu.mfu(2800, N, mfu.PEAK_V7X_DEVICE) == pytest.approx(mfu.mfu(5600, N, mfu.PEAK_V7X_CHIP))
    # mixing a per-rank rate with the per-chip peak halves it
    assert mfu.mfu(2800, N, mfu.PEAK_V7X_CHIP) == pytest.approx(mfu.mfu(5600, N, mfu.PEAK_V7X_CHIP) / 2)


def test_cli_smoke():
    r = subprocess.run([sys.executable, str(DIR / "mfu.py"), "--cpu-smoke"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout


def test_cli_one_value():
    r = subprocess.run([sys.executable, str(DIR / "mfu.py"), "--tps", "5600"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0 and "38.61%" in r.stdout

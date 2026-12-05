"""Tests for code/ch22_case_study/analysis.py: the case study's ratios, reproduced from its numbers.

Hand checks (case_studies_muse_glimmer_30b_inference.md, section 7):
* StaticCache steps 2 to 20 sum to 447.98 ms over 19 steps: 23.578 ms, the table's 23.58.
* DynamicCache steps 4 to 20 sum to 410.87 ms over 17 steps: 24.169 ms, the table's 24.17.
* 24.17 / 23.58 = 1.025: the growing cache is 2.5% slower in steady state.
* State dict: 12 tensors per block x 52 + embed_tokens, norm, lm_head = 627.
* StaticCache length: 7 prompt tokens + 20 decode steps = 27 positions x 53,248 B = 1,437,696 B.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch22_case_study" / "analysis.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


an = _load("ch22_analysis_t", SCRIPT)


def test_transcription_sums():
    assert sum(an.STATIC_DECODE_MS[1:]) == pytest.approx(447.98, abs=1e-6)
    assert sum(an.DYNAMIC_DECODE_MS[3:]) == pytest.approx(410.87, abs=1e-6)


def test_published_averages_reproduce_within_rounding():
    r = an.ratios()
    assert abs(r["static_avg"] - an.STATIC_AVG_MS) <= 0.005
    assert abs(r["dynamic_avg"] - an.DYNAMIC_AVG_MS) <= 0.005


def test_steady_windows_and_compile_counts_found_from_data():
    r = an.ratios()
    assert (r["static_first"], r["dynamic_first"]) == (2, 4)
    assert (r["static_compiles"], r["dynamic_compiles"]) == (2, 4)


def test_prose_roundings():
    for name, (quoted, _unit, value) in an.PROSE_ROUNDED.items():
        assert round(value, 1) == pytest.approx(quoted), name


def test_dynamic_over_static():
    r = an.ratios()
    assert r["dynamic_over_static"] == pytest.approx(24.1688 / 23.5779, abs=1e-4)
    assert round((r["dynamic_over_static"] - 1) * 100, 1) == 2.5
    # Same window (steps 4 to 20) for both: static 23.47 ms, gap 3.0%.
    assert r["static_avg_same_window"] == pytest.approx(23.4724, abs=1e-3)
    assert round((r["dynamic_over_static_same_window"] - 1) * 100, 1) == 3.0


def test_warmup_costs():
    r = an.ratios()
    assert r["static_warmup_ms"] == pytest.approx(21024.81 + 19756.86)
    assert r["dynamic_warmup_ms"] == pytest.approx(18256.18 + 19969.41 + 21985.62 + 4908.23)
    assert r["extra_warmup_ms"] == pytest.approx(24337.77, abs=0.01)
    assert round(r["step1_over_steady"]) == 838


def test_weights_and_tensors_match_source_rounding():
    e = an.estimates()
    assert round(e["weights_resident_bytes"] / 1e9, 1) == 55.7
    assert round(e["weights_resident_bytes_4_layers"] / 1e9, 1) == 9.3
    assert an.state_dict_tensors() == 627
    assert round(e["embed_bytes"] / 1e9, 1) == 2.7


def test_static_cache_size():
    assert an.static_cache_positions() == 27
    assert an.static_cache_bytes() == 27 * 53_248 == 1_437_696


def test_floors_consistent_with_chapter_17():
    e, r = an.estimates(), an.ratios()
    assert round(e["decode_floor_s"] * 1e3, 2) == 14.37            # chapter 17
    assert round(e["decode_floor_chip_s"] * 1e3, 2) == 7.18         # chapter 17, per-chip reading
    assert round(r["floor_over_static"] * 100) == 61                # chapter 17: 61%
    assert round(r["practical_floor_over_static"] * 100) == 70      # chapter 17: 70%
    assert round(r["chip_floor_over_static"] * 100) == 30           # chapter 17: 30%
    # The floor is below both measurements, as a floor must be.
    assert e["decode_floor_s"] * 1e3 < an.STATIC_AVG_MS < an.DYNAMIC_AVG_MS


def test_prefill_is_memory_bound():
    e = an.estimates()
    assert e["prefill_intensity"] == pytest.approx(7.0, abs=0.01)
    assert e["prefill_floor_s"] == pytest.approx(an.weight_bytes_read() / an.V7X.hbm_bw)


def test_tp2_floor():
    e = an.estimates()
    assert e["tp2_hbm_s"] == pytest.approx(e["decode_floor_chip_s"], rel=1e-3)
    assert 0 < e["tp2_comm_s"] < 0.5e-3


def _fake_log() -> str:
    lines = []
    for prefix, pre, dec in (("[StaticCache, dynamic=False] ", an.STATIC_PREFILL_MS, an.STATIC_DECODE_MS),
                             ("[DynamicCache, dynamic=None] ", an.DYNAMIC_PREFILL_MS, an.DYNAMIC_DECODE_MS)):
        lines.append(f"{prefix}Prefill done in {pre:.2f} ms")
        lines += [f"{prefix}Decode Step {k + 1}/20: {t:.2f} ms" for k, t in enumerate(dec)]
        lines.append(f"{prefix}Skipping generated text: only 4 layers are loaded.")
    return "\n".join(lines)


def test_parse_log_reproduces_table():
    runs = an.parse_log(_fake_log())
    assert set(runs) == {"[StaticCache, dynamic=False]", "[DynamicCache, dynamic=None]"}
    s = an.summarize_run(**{"prefill_ms": runs["[StaticCache, dynamic=False]"]["prefill"],
                            "decode_ms": runs["[StaticCache, dynamic=False]"]["decode"]})
    d = an.summarize_run(runs["[DynamicCache, dynamic=None]"]["prefill"], runs["[DynamicCache, dynamic=None]"]["decode"])
    assert (s["compiles"], s["steady_first"], round(s["steady_avg"], 2)) == (2, 2, 23.58)
    assert (d["compiles"], d["steady_first"], round(d["steady_avg"], 2)) == (4, 4, 24.17)


def test_log_cli(tmp_path):
    log = tmp_path / "run.txt"
    log.write_text(_fake_log())
    out = subprocess.run([sys.executable, str(SCRIPT), "--log", str(log)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "mean 23.58 ms" in out.stdout and "mean 24.17 ms" in out.stdout


def test_empty_log_fails(tmp_path):
    log = tmp_path / "empty.txt"
    log.write_text("nothing here\n")
    out = subprocess.run([sys.executable, str(SCRIPT), "--log", str(log)], capture_output=True, text=True)
    assert out.returncode == 1


def test_all_checks_pass():
    failed = [msg for ok, msg in an.checks() if not ok]
    assert not failed, failed


def test_cpu_smoke():
    out = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.strip().endswith("cpu-smoke: OK")

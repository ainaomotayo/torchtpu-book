"""Tests for code/ch10_profiling/capture.py (CPU only)."""
from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch10_profiling" / "capture.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch10_capture", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cap = _load()


def _ev(name, ts, dur, cat="cpu_op", tid=1, args=None):
    e = {"ph": "X", "name": name, "cat": cat, "ts": ts, "dur": dur, "pid": 1, "tid": tid}
    if args is not None:
        e["args"] = args
    return e


def _step(i, ts, dur):
    return _ev(f"{cap.STEP_PREFIX}{i}", ts, dur, cat="user_annotation")


# ---- pure helpers --------------------------------------------------------------------------------

def test_matmul_intensity_square_bf16():
    # 2 n^3 / (2 bytes * 3 n^2) = n / 3
    assert cap.matmul_intensity(512, 512, 512, 2) == pytest.approx(512 / 3)


def test_matmul_intensity_grows_with_batch_toward_k():
    small = cap.matmul_intensity(8, 4096, 4096, 2)
    large = cap.matmul_intensity(4096, 4096, 4096, 2)
    assert small < 10 < large


def test_bound_type_against_chapter2_ridges():
    assert cap.bound_type(171.0, cap.RIDGE_BF16["v6e"]) == "memory-bound"
    assert cap.bound_type(600.0, cap.RIDGE_BF16["v6e"]) == "compute-bound"
    assert cap.bound_type(400.0, cap.RIDGE_BF16["v7x"]) == "compute-bound"


def test_union_length_merges_overlaps_and_nesting():
    assert cap._union_length([(0, 10), (2, 5), (8, 12), (20, 25)]) == 17
    assert cap._union_length([]) == 0


def test_self_times_subtract_direct_children_only():
    ops = [_ev("outer", 0, 100), _ev("mid", 10, 50), _ev("inner", 20, 20), _ev("other", 200, 30)]
    st = cap.self_times(ops)
    assert st == {0: 50.0, 1: 30.0, 2: 20.0, 3: 30.0}


def test_self_times_keep_threads_apart():
    ops = [_ev("a", 0, 100, tid=1), _ev("b", 10, 50, tid=2)]
    assert cap.self_times(ops) == {0: 100.0, 1: 50.0}


def test_matmul_shape_reads_mm_and_addmm():
    mm = _ev("aten::mm", 0, 1, args={"Input Dims": [[64, 32], [32, 16]], "Input type": ["float", "float"]})
    addmm = _ev("aten::addmm", 0, 1, args={"Input Dims": [[16], [64, 32], [32, 16], [], []],
                                          "Input type": ["c10::BFloat16"] * 3 + ["Scalar"] * 2})
    assert cap.matmul_shape(mm) == (64, 32, 16, 4)
    assert cap.matmul_shape(addmm) == (64, 32, 16, 2)
    assert cap.matmul_shape(_ev("aten::mm", 0, 1)) is None


# ---- summarize_events on a synthetic trace -------------------------------------------------------

def _synthetic(gap_us: float):
    """Three steps of 1000 us + gap: one 600 us matmul and one 200 us gelu each, starting after gap."""
    events = []
    for i in range(3):
        s = i * 10_000
        events.append(_step(i, s, 1000 + gap_us))
        events.append(_ev("aten::addmm", s + gap_us, 600,
                          args={"Input Dims": [[256], [128, 256], [256, 256], [], []],
                                "Input type": ["float"] * 3 + ["Scalar"] * 2}))
        events.append(_ev("aten::gelu", s + gap_us + 600, 200))
    return events


def test_summary_counts_steps_and_idle():
    s = cap.summarize_events(_synthetic(gap_us=1000))
    assert len(s.steps) == 3
    assert s.median_ms == pytest.approx(2.0)
    # busy 800 of 2000 us per step
    assert s.idle_frac == pytest.approx(0.6)
    assert s.top_ops[0][0] == "aten::addmm"
    assert s.top_ops[0][2] == pytest.approx(0.75)
    assert s.top_matmul["M"] == 128 and s.top_matmul["N"] == 256
    assert s.outliers == []


def test_summary_idle_falls_when_gap_removed():
    before = cap.summarize_events(_synthetic(gap_us=1000))
    after = cap.summarize_events(_synthetic(gap_us=0))
    assert after.idle_frac < before.idle_frac
    assert after.median_ms < before.median_ms


def test_summary_flags_compile_step_and_excludes_it_from_idle():
    events = _synthetic(gap_us=0)
    events.append(_step(3, 50_000, 30_000))      # a 30 ms first-call compile
    s = cap.summarize_events(events)
    assert s.outliers == [f"{cap.STEP_PREFIX}3"]
    assert s.idle_frac == pytest.approx(0.2)     # the three normal steps only


def test_summary_without_step_labels_says_so():
    s = cap.summarize_events([_ev("aten::mm", 0, 10)])
    assert s.steps == [] and "label each step" in s.notes[0]


def test_load_events_reads_gzip(tmp_path):
    p = tmp_path / "host_1.pt.trace.json.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        json.dump({"traceEvents": _synthetic(0) + [{"ph": "M", "name": "meta"}]}, fh)
    assert cap.find_chrome_traces(tmp_path) == [p]
    assert len(cap.load_events(p)) == 9


# ---- real captures on the CPU --------------------------------------------------------------------

@pytest.fixture(scope="module")
def cpu():
    return torch.device("cpu")


def test_capture_writes_chrome_trace_with_requested_steps(tmp_path, cpu):
    work = cap.make_workload(cpu, hidden=64, batch=32, depth=2)
    c = cap.capture(tmp_path, work, steps=4, warmup=1)
    traces = cap.find_chrome_traces(tmp_path)
    assert traces and c.steps_requested == 4
    s = cap.summarize_trace(traces[-1])
    assert len(s.steps) == 4
    assert "aten::addmm" in [n for n, _, _ in s.top_ops]
    assert "Self CPU" in c.table


def test_host_stall_shows_as_idle_time(tmp_path, cpu):
    # A 50 ms injected stall dwarfs scheduler noise on a loaded machine. Load can only add idle time to
    # the stall-free run (a descheduled step looks like a gap), so judge it by its best of three captures;
    # the claim under test is that the stall is visible, i.e. clearly more idle than a run without it.
    stall_ms = 50.0
    slow = cap.capture(tmp_path / "slow", cap.make_workload(cpu, hidden=64, batch=32, depth=2,
                                                            host_stall_ms=stall_ms), steps=3, warmup=1)
    s_slow = cap.summarize_trace(cap.find_chrome_traces(slow.log_dir)[-1])
    fasts = []
    for k in range(3):
        fast = cap.capture(tmp_path / f"fast{k}", cap.make_workload(cpu, hidden=64, batch=32, depth=2),
                           steps=3, warmup=1)
        fasts.append(cap.summarize_trace(cap.find_chrome_traces(fast.log_dir)[-1]))
    s_fast = min(fasts, key=lambda x: x.idle_frac)
    assert s_slow.idle_frac > s_fast.idle_frac + 0.3
    assert s_slow.idle_frac > 0.5
    assert s_slow.median_ms > stall_ms * 0.9 > s_fast.median_ms


def test_including_warmup_of_compiled_model_flags_first_step(tmp_path, cpu):
    work = cap.make_workload(cpu, hidden=64, batch=32, depth=2, compiled=True, seed=1)
    cap.capture(tmp_path, work, steps=4, warmup=1, include_warmup=True)
    s = cap.summarize_trace(cap.find_chrome_traces(tmp_path)[-1])
    assert len(s.steps) == 5
    assert f"{cap.STEP_PREFIX}0" in s.outliers


def test_tpu_config_options_match_the_guide():
    assert cap.V7X_COUNTER_OPTIONS["tpu_enable_periodic_counter_sampling"] is True
    assert "interval_us:1" in cap.V7X_COUNTER_OPTIONS["tpu_tc_perf_counter_sampling_options"]


# ---- the CLI -------------------------------------------------------------------------------------

def test_cpu_smoke_cli_passes(tmp_path):
    out = tmp_path / "res.json"
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke", "--log-dir", str(tmp_path / "t"),
                        "--json", str(out)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout
    res = json.loads(out.read_text())
    assert res["failures"] == []
    assert res["after"]["idle_frac"] < res["before"]["idle_frac"]


@pytest.mark.skipif(hasattr(torch, "tpu"), reason="checks the no-TPU message")
def test_tpu_path_without_tpu_exits_2():
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2
    assert "--cpu-smoke" in r.stderr

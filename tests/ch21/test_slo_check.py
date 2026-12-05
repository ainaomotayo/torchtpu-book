"""Tests for code/ch21_operating/slo_check.py.

Hand checks of the SLO-aware control law (llm_d_architecture_autoscaling_slo_aware_keda.md,
theta_up = 0.55, theta_dn = 0.40):
* s = 0.8, n = 4, r = 4: 4 + ceil(4 x (0.8 / 0.55 - 1)) = 4 + ceil(1.82) = 6.
* s = 0.8, n = 4, r = 2: credit c = 0.5, so 4 + ceil(4 x (0.4 / 0.55 - 1)) = 4 + ceil(-1.09) = 3.
* s = 0.30, n = 8: 8 - floor(8 x (1 - 0.30 / 0.40)) = 8 - 2 = 6.
* s = 0.50, n = 5: inside the band, 5.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch21_operating"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sc = _load("ch21_slo_check_t", CODE / "slo_check.py")


def test_nearest_rank_percentiles():
    xs = list(range(1, 101))
    assert sc.percentile(xs, 50) == 50
    assert sc.percentile(xs, 90) == 90
    assert sc.percentile(xs, 99) == 99
    assert sc.percentile([7.0], 99) == 7.0
    with pytest.raises(ValueError):
        sc.percentile([], 50)


def test_loads_ms_and_s_records_and_skips_undefined_tpot(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps([
        {"ttft_ms": 500.0, "tpot_ms": 40.0},
        {"ttft_s": 1.5, "tpot_s": 0.05, "tokens": 10},
        {"ttft_ms": 900.0, "tpot_ms": 0.0},                        # one token: no TPOT
        {"ttft_ms": 700.0, "tpot_ms": 30.0, "completion_tokens": 1},
    ]))
    ttft, tpot = sc.load_records(p)
    assert ttft == [500.0, 1500.0, 900.0, 700.0]
    assert tpot == [40.0, 50.0]
    p.write_text(json.dumps({"requests": [{"tpot_ms": 1}]}))
    with pytest.raises(ValueError):
        sc.load_records(p)


def test_saturation_ratio_is_the_worse_of_the_two():
    rep = sc.evaluate([1000.0] * 10 + [4500.0], [50.0] * 11)
    assert rep.ttft_at_q == 1000.0 and rep.tpot_at_q == 50.0
    assert rep.s_raw == pytest.approx(max(1000 / 3000, 50 / 100))
    assert rep.meets_slo
    rep = sc.evaluate([1000.0] * 11, [120.0] * 11, tpot_slo_ms=100)
    assert rep.s_raw == pytest.approx(1.2) and not rep.meets_slo


def test_fixtures_one_healthy_one_breached():
    good = sc.check_file(CODE / "fixtures" / "bench_healthy.json")
    bad = sc.check_file(CODE / "fixtures" / "bench_breach.json")
    assert good.meets_slo and good.s_raw < 1
    assert not bad.meets_slo and bad.ttft_at_q > sc.DEFAULT_TTFT_SLO_MS
    assert bad.tpot_at_q < sc.DEFAULT_TPOT_SLO_MS        # TTFT breaks, decode is healthy
    assert good.n_requests == 200 and good.n_tpot == 192


def test_control_law_hand_checks():
    assert sc.desired_replicas(0.8, 4, 4) == 6
    assert sc.desired_replicas(0.8, 4, 2) == 3            # credited ask below n, see docstring
    assert sc.desired_replicas(0.8, 4, 0) == 6            # r = 0: no credit
    assert sc.desired_replicas(0.30, 8, 8) == 6
    assert sc.desired_replicas(0.50, 5, 5) == 5
    assert sc.desired_replicas(0.55, 5, 5) == 5           # the band is inclusive of its edges
    assert sc.desired_replicas(2.0, 3, 3) == 3 + 8        # clamped signal: the HPA cap does the rest
    assert sc.desired_replicas(0.0, 6, 6) == 0            # idle reads 0; minReplicaCount floors it


@pytest.mark.parametrize("name,code", [("bench_healthy.json", 0), ("bench_breach.json", 1)])
def test_cli_exit_status(name, code):
    r = subprocess.run([sys.executable, str(CODE / "slo_check.py"), str(CODE / "fixtures" / name),
                        "--replicas", "4"], capture_output=True, text=True, timeout=60)
    assert r.returncode == code, r.stdout + r.stderr
    assert "s_raw" in r.stdout and "asks for" in r.stdout


def test_cli_bad_input(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("[]")
    r = subprocess.run([sys.executable, str(CODE / "slo_check.py"), str(p)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(CODE / "slo_check.py"), "--cpu-smoke"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout

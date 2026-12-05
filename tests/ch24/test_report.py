"""Tests for code/ch24_evidence/report.py (CPU only).

Hand checks for the training example (README job log, chapter 16's N and peak):
* tokens/s per rank = 40,960 / 17.104 = 2,394.8;
* MFU = 2,394.8 x 6 x 26,509,949,440 / 1.1535e15 = 33.0% (chapter 16: "about 33%");
* compute floor = 6 x 26,509,949,440 x 40,960 / 1.1535e15 = 5.648 s per step.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch24_evidence"
SCRIPT = CODE / "report.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch24_report", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load()
TRAIN = json.loads((CODE / "examples" / "glimmer_training.json").read_text())
SERVE = json.loads((CODE / "examples" / "serving_synthetic.json").read_text())


def test_training_numbers():
    md, num = R.render(copy.deepcopy(TRAIN))
    assert num["tps"] == pytest.approx(40_960 / 17.104, rel=1e-6)
    assert num["mfu"] == pytest.approx(2394.8 * 6 * 26_509_949_440 / 1.1535e15, rel=1e-3)
    assert num["floor_s"] == pytest.approx(6 * 26_509_949_440 * 40_960 / 1.1535e15, rel=1e-9)
    assert "33.0%" in md and "2,395 tokens/s" in md


def test_mfu_reuses_chapter_16():
    assert R.mfu16.mfu(2_800, 26_509_949_440, 1.1535e15) == pytest.approx(0.386, abs=1e-3)


def test_every_field_has_a_source_in_the_examples():
    for spec in (TRAIN, SERVE):
        errors, _ = R.validate(spec)
        assert errors == []


def test_gaps_and_flags_for_training():
    _, num = R.render(copy.deepcopy(TRAIN))
    assert any(g.startswith("software.versions") for g in num["gaps"])
    assert any(g.startswith("correctness.parity") for g in num["gaps"])
    assert any("only 4 steady steps" in f for f in num["flags"])
    assert any("one run" in f for f in num["flags"])


def test_missing_and_unsourced_fields_are_refused():
    bad = copy.deepcopy(TRAIN)
    bad["hardware"]["topology"]["source"] = "  "
    del bad["method"]["timer"]
    errors, _ = R.validate(bad)
    assert "method.timer: missing" in errors and "hardware.topology: no source" in errors
    with pytest.raises(ValueError):
        R.render(bad)


def test_unknown_kind_and_missing_flops():
    assert R.validate({"kind": "other"})[0]
    bad = copy.deepcopy(TRAIN)
    del bad["efficiency"]["params"]
    assert any("params" in e for e in R.validate(bad)[0])


def test_flops_per_token_convention_uses_chapter_14():
    spec = copy.deepcopy(TRAIN)
    del spec["efficiency"]["params"]
    spec["efficiency"]["flops_per_token"] = {"value": 6 * 26_509_949_440 * 2, "source": "test"}
    _, num = R.render(spec)
    assert num["mfu"] == pytest.approx(2 * 2394.8 * 6 * 26_509_949_440 / 1.1535e15, rel=1e-3)


def test_mfu_above_one_is_flagged():
    spec = copy.deepcopy(TRAIN)
    spec["efficiency"]["peak_flops"]["value"] = 1e14     # a wrong peak
    _, num = R.render(spec)
    assert num["mfu"] > 1 and any("> 1" in f for f in num["flags"])


def test_no_warmup_is_flagged():
    spec = copy.deepcopy(TRAIN)
    spec["method"]["timings"]["warmup"] = 0
    _, num = R.render(spec)
    assert any("no warm-up" in f for f in num["flags"])
    assert num["tps"] == pytest.approx(num["naive_tps"])


def test_serving_example():
    md, num = R.render(copy.deepcopy(SERVE), CODE / "examples")
    assert num["slo"].meets_slo
    assert num["goodput"]["requests"] == 200
    assert "SYNTHETIC" in md


def test_cpu_smoke_runs():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout

"""Tests for code/ch26_agents/gate_demo.py (CPU only).

The point of every gate is that it can fail, so each test below either breaks something on
purpose and checks that the pipeline stops in the right place, or checks that a clean run passes
for the right reason.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="the parity and kernel gates need torch")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch26_agents" / "gate_demo.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch26_gate_demo", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load()


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return G.run_pipeline(tmp_path_factory.mktemp("clean"), claim=G.EXAMPLE_CLAIM, verbose=False)


def _status(res):
    return {g["name"]: g["status"] for g in res["gates"]}


def test_clean_run_is_accepted_and_every_gate_ran(clean):
    assert clean["accepted"] is True and clean["blocked_by"] is None
    assert _status(clean) == {name: "pass" for name in G.GATES}
    assert clean["claim_verdict"] == "win"


def test_parity_gate_has_a_negative_control_that_fails(clean):
    report = clean["extra"]["parity"]
    assert report["candidate"]["verdict"] == "PASS"
    assert report["negative_control"]["verdict"] == "FAIL"
    assert report["negative_control"]["first_breach"] == "fc1"


@pytest.mark.parametrize("module", ["fc1", "qkv"])
def test_broken_parity_blocks_the_pipeline(tmp_path, module):
    res = G.run_pipeline(tmp_path, break_parity=module, claim=G.EXAMPLE_CLAIM, verbose=False)
    st = _status(res)
    assert res["accepted"] is False and res["blocked_by"] == "parity"
    assert st["schema"] == "pass" and st["parity"] == "fail"
    assert st["artifact"] == st["roofline"] == st["kernel"] == "skipped"
    # A 15% faster result that failed a gate is inadmissible, not a win.
    assert res["claim_verdict"] == "invalid" and st["performance"] == "fail"
    assert not (tmp_path / "kernel" / "journal.jsonl").exists()  # the kernel loop never started
    gates = json.loads((tmp_path / "gates.json").read_text())
    assert gates["decision"] == "REJECT: blocked at the parity gate"


def test_output_only_check_would_have_passed_the_fc1_fault(tmp_path):
    res = G.run_pipeline(tmp_path, break_parity="fc1", verbose=False)
    cand = res["extra"]["parity"]["candidate"]
    assert cand["first_breach"] == "fc1" and cand["output_only_verdict"] == "PASS"


def test_schema_drift_blocks_before_anything_runs(tmp_path):
    res = G.run_pipeline(tmp_path, break_schema=True, verbose=False)
    st = _status(res)
    assert res["blocked_by"] == "schema"
    assert all(st[n] == "skipped" for n in ("parity", "artifact", "roofline", "kernel"))
    detail = next(g["detail"] for g in res["gates"] if g["name"] == "schema")
    assert "cuda" in detail


@pytest.mark.parametrize("candidate,replicates,verdict", [
    (1015.0, 3, "tie"),    # inside the 2% noise floor
    (1150.0, 1, "tie"),    # too few replicates to claim anything
    (950.0, 3, "loss"),
])
def test_performance_gate_rejects_claims_that_are_not_wins(tmp_path, candidate, replicates, verdict):
    claim = G.Claim(baseline=1000.0, candidate=candidate, replicates=replicates)
    res = G.run_pipeline(tmp_path, claim=claim, verbose=False)
    assert res["claim_verdict"] == verdict
    assert res["accepted"] is False and res["blocked_by"] == "performance"


def test_no_claim_accepts_correctness_only(tmp_path):
    res = G.run_pipeline(tmp_path, verbose=False)
    assert res["accepted"] is True and res["claim_verdict"] is None
    assert _status(res)["performance"] == "not run"


def test_hill_climb_is_bounded_gated_and_journaled(clean):
    hc = clean["extra"]["hill_climb"]
    rows = hc["table"]
    assert hc["budget"] == 5 and len(rows) == 5
    assert [r["block_rows"] for r in rows] == [2048, 1024, 512, 256, 256]
    assert [r["parity"] for r in rows] == ["PASS", "PASS", "PASS", "FAIL", "PASS"]
    assert [r["decision"] for r in rows] == ["reject"] * 4 + ["accept"]
    assert [round(r["vmem_mib"], 1) for r in rows if r["vmem_mib"] is not None] == [88.0, 52.0, 34.0, 25.0]
    assert rows[3]["vmem_mib"] is None  # a candidate that fails parity is never measured
    assert hc["best"]["block_rows"] == 256 and hc["best"]["bug"] is None
    assert all(r["latency_ms"] is None for r in rows)  # never invented on a CPU
    entries = [json.loads(line) for line in Path(hc["journal_path"]).read_text().splitlines()]
    results = [e for e in entries if e["kind"] == "result"]
    assert [e["verdict"] for e in results] == ["refuted"] * 4 + ["supported"]
    assert all(Path(p).is_file() for e in results for p in e["evidence"])
    assert any("not tried" in e["text"] and "128" in e["text"] for e in entries if e["kind"] == "decision")


def test_hill_climb_never_accepts_a_candidate_without_a_gain(tmp_path):
    hc = G.hill_climb(tmp_path, candidates=((256, None), (128, None)), budget=2, verbose=False)
    assert [r["decision"] for r in hc["table"]] == ["accept", "reject"]
    assert hc["table"][1]["reason"].startswith("no gain")


def test_cli_cpu_smoke(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke", "--out", str(tmp_path)],
                          cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "cpu-smoke: OK" in proc.stdout


def test_cli_break_parity_exits_nonzero(tmp_path):
    assert G.main(["--break-parity", "fc1", "--out", str(tmp_path)]) == 1

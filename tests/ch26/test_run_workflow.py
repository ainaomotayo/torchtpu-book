"""Runs code/samples/agent_suite/run_workflow.py the way chapter 26 tells readers to.

The driver's internals are tested in tests/samples/test_agent_suite_workflow.py; this checks the
command-line paths the chapter quotes: `--cpu-smoke` writes schema-valid hand-offs and exits 0, and
`--validate-only` passes on the shipped requests.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="the workflow's parity and kernel steps need torch")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "samples" / "agent_suite" / "run_workflow.py"


def _run(*args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout)


def test_cpu_smoke_runs_every_step_and_writes_handoff(tmp_path):
    proc = _run("--cpu-smoke", "--out", str(tmp_path))
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout
    assert "requests valid: 7/7" in out
    assert "parity_verdict PASS" in out
    assert "fault in fc1 caught at module level (FAIL), missed by output-only (PASS)" in out
    assert "kernel:   5/5 iterations, kept block_rows=256, latency: TPU only" in out
    handoff = json.loads((tmp_path / "handoff.json").read_text())
    assert all(not row["errors"] for row in handoff["validation"])
    assert handoff["roofline"]["result"]["provenance"] == "modeled"
    assert (tmp_path / "journal.jsonl").is_file() and (tmp_path / "experiment.md").is_file()


def test_validate_only_passes_on_the_shipped_requests():
    proc = _run("--validate-only")
    assert proc.returncode == 0, proc.stdout[-2000:]
    assert "BAD" not in proc.stdout

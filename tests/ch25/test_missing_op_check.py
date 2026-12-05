"""Tests for code/ch25_extending/missing_op_check.py, registrations_from_source.py and the
chapter 25 solution code/solutions/ch25/logaddexp_reference.py (CPU only)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch25_extending"
SOL = ROOT / "code" / "solutions" / "ch25"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load("ch25_missing_op_check", CODE / "missing_op_check.py")
S = _load("ch25_registrations_from_source", CODE / "registrations_from_source.py")
L = _load("ch25_logaddexp_reference", SOL / "logaddexp_reference.py")

SUPPORTED = M.load_supported(M.DEFAULT_SUPPORTED)


# ---- the shipped list ------------------------------------------------------------------------------

def test_shipped_list_shape():
    assert len(SUPPORTED) == 685
    assert all(op.startswith("aten::") for op in SUPPORTED)
    # Known registrations (csrc/eager/tpu_aten_kernels.cc) and known gaps (native_functions_data.py).
    for op in ("aten::hardswish", "aten::xlogy.OutTensor", "aten::linalg_cholesky_ex.L", "aten::add.out"):
        assert op in SUPPORTED
    for op in ("aten::logaddexp.out", "aten::linalg_matrix_exp"):
        assert op not in SUPPORTED


def test_load_supported_accepts_bare_names_and_comments(tmp_path):
    p = tmp_path / "ops.txt"
    p.write_text("# header\n\naten::gelu\nmm.out  # trailing comment\n")
    assert M.load_supported(p) == {"aten::gelu", "aten::mm.out"}


# ---- names and classification ----------------------------------------------------------------------

def test_op_name_normalizes_default_overload():
    assert M.op_name(torch.ops.aten.gelu.default) == "aten::gelu"
    assert M.op_name(torch.ops.aten.add.Tensor) == "aten::add.Tensor"
    assert M.op_name(len) is None


@pytest.mark.parametrize("op,supported,status", [
    ("aten::gelu", {"aten::gelu"}, "registered"),
    ("aten::add.Tensor", {"aten::add.out"}, "via_out"),
    ("aten::add.Tensor", set(), "missing"),
    ("aten::gelu_backward", {"aten::gelu_backward.grad_input"}, "via_out"),
    ("aten::t", set(), "composite"),
    ("aten::linalg_matrix_exp", set(), "missing"),
    ("aten::logaddexp", {"aten::logaddexp.out"}, "via_out"),
])
def test_classify(op, supported, status):
    assert M.classify(op, supported)[0] == status


def test_out_variant_prefers_plain_out():
    status, detail = M.classify("aten::mm", {"aten::mm.out", "aten::mm.dtype_out"})
    assert (status, detail) == ("via_out", "aten::mm.out")


def test_trace_counts_backward_ops():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.GELU())
    x = (torch.randn(2, 4),)
    fwd = M.trace_aten_ops(model, x)
    both = M.trace_aten_ops(model, x, backward=True)
    assert "aten::gelu" in fwd and "aten::gelu_backward" not in fwd
    assert "aten::gelu_backward" in both and both["aten::mm"] >= 1


def test_demo_block_has_exactly_the_two_known_gaps():
    rows = M.check(M.trace_aten_ops(M.DemoBlock(), M.demo_inputs(), backward=True), SUPPORTED)
    missing = sorted(r.op for r in rows if r.status == "missing")
    assert missing == ["aten::linalg_matrix_exp", "aten::logaddexp"]
    detail = {r.op: r.detail for r in rows}
    assert "aten::logaddexp.out" in detail["aten::logaddexp"]


def test_adding_the_out_variant_closes_the_gap():
    ops = Counter({"aten::logaddexp": 1})
    assert M.check(ops, SUPPORTED)[0].status == "missing"
    assert M.check(ops, SUPPORTED | {"aten::logaddexp.out"})[0].status == "via_out"


def test_report_summary_line():
    rows = [M.OpStatus("aten::a", 1, "registered"), M.OpStatus("aten::b", 2, "missing")]
    assert M.report(rows).splitlines()[-1] == "summary: registered 1, via_out 0, composite 0, missing 1"


def test_cli_exit_codes():
    smoke = subprocess.run([sys.executable, str(CODE / "missing_op_check.py"), "--cpu-smoke"],
                           capture_output=True, text=True)
    assert smoke.returncode == 0, smoke.stdout + smoke.stderr
    assert smoke.stdout.strip().endswith("cpu-smoke: OK")
    demo = subprocess.run([sys.executable, str(CODE / "missing_op_check.py"), "--demo-model", "--backward"],
                          capture_output=True, text=True)
    assert demo.returncode == 1                       # gaps found: usable as a CI gate
    dump = subprocess.run([sys.executable, str(CODE / "missing_op_check.py"), "--dump-registrations",
                           "/dev/null"], capture_output=True, text=True)
    assert dump.returncode == 2 and "torch_tpu" in dump.stderr   # no TPU backend on this host


# ---- registrations_from_source -------------------------------------------------------------------

KERNELS = """
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  // go/keep-sorted start
  ImplStable<OpName::kAbsOut>(m, AtenAbsOut);
  ImplStable<OpName::kScaledDotProductFlashAttention>(
      m, AtenScaledDotProductFlashAttention);
  // go/keep-sorted end
}

TORCH_LIBRARY_IMPL(aten, SparsePrivateUse1, m) {
  ImplStable<OpName::kAddTensor>(m, AtenAddSparse);
}
"""

NAMES = """
    case OpName::kAbsOut:
      return "abs.out";
    case OpName::kAddTensor:
      return "add.Tensor";
    case OpName::kScaledDotProductFlashAttention:
      // We use the cudnn name, see attention.cpp.
      return "_scaled_dot_product_cudnn_attention";
"""


def test_registrations_from_source_reads_only_the_dense_block():
    assert S.registered_ops(KERNELS, NAMES) == [
        "aten::_scaled_dot_product_cudnn_attention", "aten::abs.out"]


def test_registrations_from_source_reports_unmapped_enumerators():
    with pytest.raises(ValueError, match="kAbsOut"):
        S.registered_ops(KERNELS, "")


# ---- the logaddexp solution ---------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lowering_plan_passes_parity(dtype):
    assert all(ok for _, ok, _ in L.check_parity(L.logaddexp_lowering_plan, dtype))


def test_negative_controls_fail():
    naive = dict((n, ok) for n, ok, _ in L.check_parity(L.naive_logaddexp, torch.float32))
    unguarded = dict((n, ok) for n, ok, _ in L.check_parity(L.unguarded_logaddexp, torch.float32))
    assert naive["random N(0, 50)"] is False                     # exp overflows
    assert unguarded["special pairs"] is False and unguarded["random N(0, 1)"] is True


def test_bfloat16_compute_misses_default_tolerance():
    assert not all(ok for _, ok, _ in L.check_parity(L.no_upcast_plan, torch.bfloat16))
    assert L.max_error_ulps(L.no_upcast_plan, torch.bfloat16) > 10
    assert L.max_error_ulps(L.logaddexp_lowering_plan, torch.bfloat16) <= 1


def test_equal_infinities():
    inf = torch.tensor([float("inf"), -float("inf")])
    out = L.logaddexp_lowering_plan(inf, inf.clone())
    assert out[0] == float("inf") and out[1] == -float("inf")
    assert torch.isnan(L.unguarded_logaddexp(inf, inf.clone())).all()


def test_solution_cpu_smoke_runs():
    proc = subprocess.run([sys.executable, str(SOL / "logaddexp_reference.py"), "--cpu-smoke"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().endswith("cpu-smoke: OK")

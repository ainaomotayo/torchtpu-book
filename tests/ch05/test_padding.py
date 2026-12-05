"""Tests for code/ch05_memory/padding.py (CPU only)."""
from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "ch05_memory" / "padding.py"


def _load():
    spec = importlib.util.spec_from_file_location("ch05_padding", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pad = _load()


def test_blog_example_20_by_200_float32():
    # 4,000 elements occupy 6,144 slots, 65.1% utilization.
    assert pad.padded_shape((20, 200), 4) == (24, 256)
    assert math.prod(pad.padded_shape((20, 200), 4)) == 6144
    assert pad.padding_overhead((20, 200), 4) == pytest.approx(2144 / 4000)
    assert pad.utilization((20, 200), 4) == pytest.approx(4000 / 6144)
    assert round(pad.utilization((20, 200), 4) * 100, 1) == 65.1


@pytest.mark.parametrize("dtype_bytes,tile", [(4, (8, 128)), (2, (16, 128)), (1, (32, 128))])
def test_tile_per_dtype(dtype_bytes, tile):
    assert pad.tile_shape(dtype_bytes) == tile


@pytest.mark.parametrize("bad", [8, 3, 0, -4, 2.0, True, None])
def test_unsupported_dtype_bytes_raise(bad):
    with pytest.raises(ValueError):
        pad.tile_shape(bad)
    with pytest.raises(ValueError):
        pad.padded_shape((8, 128), bad)
    with pytest.raises(ValueError):
        pad.padding_overhead((8, 128), bad)


def test_bf16_and_int8_pack_more_rows():
    assert pad.padded_shape((20, 200), 2) == (32, 256)
    assert pad.padded_shape((20, 200), 1) == (32, 256)
    assert pad.padded_shape((40, 200), 1) == (64, 256)


@pytest.mark.parametrize("dtype_bytes", [4, 2, 1])
def test_aligned_shapes_have_no_overhead(dtype_bytes):
    rows, lanes = pad.tile_shape(dtype_bytes)
    for shape in [(rows, lanes), (3, rows * 5, lanes * 7), (4096, 4096)]:
        assert pad.padded_shape(shape, dtype_bytes) == shape
        assert pad.padding_overhead(shape, dtype_bytes) == 0.0


def test_worst_case_trailing_singletons():
    # A (1024, 1, 1) float32 tensor uses 1 of every 1,024 slots.
    assert pad.padded_shape((1024, 1, 1), 4) == (1024, 8, 128)
    assert pad.utilization((1024, 1, 1), 4) == pytest.approx(1 / 1024)


def test_plus_one_cliff_bytes():
    # (4097, 4097) float32 pads to (4104, 4224): 69,341,184 bytes against 67,141,636 logical.
    assert pad.padded_shape((4097, 4097), 4) == (4104, 4224)
    assert pad.padded_bytes((4097, 4097), 4) == 69_341_184
    assert pad.logical_bytes((4097, 4097), 4) == 67_141_636
    assert pad.padded_bytes((4097, 4097), 4) - pad.logical_bytes((4097, 4097), 4) == 2_199_548


def test_leading_dims_unchanged():
    assert pad.padded_shape((7, 5, 3, 20, 200), 4) == (7, 5, 3, 24, 256)


@pytest.mark.parametrize("shape", [(), (128,), (2.0, 3), (-1, 4), (True, 4)])
def test_bad_shapes_raise(shape):
    with pytest.raises(ValueError):
        pad.padded_shape(shape, 4)


def test_empty_tensor_overhead_undefined():
    assert pad.padded_shape((0, 128), 4) == (0, 128)
    with pytest.raises(ValueError):
        pad.padding_overhead((0, 128), 4)


def test_matches_sample_rule():
    # sample_01 tile_padding_report: sublanes = 8 * (32 // bits), lanes = 128, last two dims.
    for shape in [(1, 1), (9, 129), (17, 300), (33, 1000), (2, 5, 63, 257)]:
        for nbytes in (4, 2, 1):
            sub = 8 * (32 // (nbytes * 8))
            *lead, r, c = shape
            exp = (*lead, math.ceil(r / sub) * sub, math.ceil(c / 128) * 128)
            assert pad.padded_shape(shape, nbytes) == exp


def test_view_decomposition_matches_as_strided():
    p, lv = pad.physical_view(), pad.logical_view()
    assert torch.equal(p, lv)
    assert lv.stride() == (2, 3, 0) and lv.storage_offset() == 1
    assert p.tolist() == [[[1.0, 1.0], [4.0, 4.0]], [[3.0, 3.0], [6.0, 6.0]]]
    steps = pad.decompose_doc_example()
    assert [s["stablehlo"] for s in steps] == ["slice", "reshape", "slice", "transpose", "reshape",
                                               "broadcast_in_dim"]
    assert steps[-1]["stride"] == (2, 3, 0)


def test_other_strides_do_not_match_the_doc_example():
    # Only the doc's strides (2, 3, 0) reproduce the view; (1, 6, 0) at the same offset does not.
    base = torch.arange(10, dtype=torch.float)
    other = base.as_strided((2, 2, 2), (1, 6, 0), 1)
    assert not torch.equal(other, pad.logical_view())


def test_count_copy_ops(tmp_path):
    (tmp_path / "a.after_optimizations.txt").write_text(
        "  %copy.3 = bf16[16,128]{0,1} copy(%p)\n  %c2 = f32[8]{0} copy(%q)\n  %m = f32[8]{0} multiply(%a, %b)\n")
    (tmp_path / "b.after_optimizations.txt").write_text("  %m = f32[8]{0} add(%a, %b)\n")
    (tmp_path / "c.before_optimizations.txt").write_text("  %x = f32[8]{0} copy(%a)\n")
    assert pad.count_copy_ops(tmp_path) == {"a.after_optimizations.txt": 2}


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(SCRIPT), "--cpu-smoke"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CPU SMOKE" in r.stdout
    assert "identical" in r.stdout and "DIFFERENT" not in r.stdout
    assert "65.10%" in r.stdout
    assert "CPU smoke passed." in r.stdout


def test_shape_flag_runs_anywhere():
    r = subprocess.run([sys.executable, str(SCRIPT), "--shape", "20,200", "--dtype-bytes", "4"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0
    assert "(24, 256)" in r.stdout


def test_without_tpu_says_it_needs_one():
    if pad.tpu_available():
        pytest.skip("a TPU is present")
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2
    assert "needs a TPU" in r.stdout

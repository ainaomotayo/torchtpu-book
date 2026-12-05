#!/usr/bin/env python3
"""Tile padding arithmetic, view decomposition and memory probes for chapter 5.

The tiling rule (the model this book uses):
  The last two dimensions of an array are padded up to a whole number of tiles. A tile is 8 sublanes
  by 128 lanes of 32-bit words. Narrow types pack 4 / dtype_bytes elements into each word, so the
  tile covers (8 * 4 / dtype_bytes, 128) elements:
      4-byte types (float32, int32)          (8, 128)
      2-byte types (bfloat16, float16, int16) (16, 128)
      1-byte types (int8, float8)            (32, 128)
  Leading dimensions are not padded. Other element sizes raise ValueError, because the model has
  no rule for them (a 4-bit type cannot be expressed in whole bytes).

  The same rule is described in "TorchTPU Performance: Execution Modes, XProf and Pallas Kernels"
  (https://dev.to/gde/torchtpu-performance-execution-modes-xprof-and-pallas-kernels-5995) and
  implemented by tile_padding_report() in its sample code
  (https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_01_torchtpu_execution_xprof_and_pallas.py).
  For narrow types the tile XLA uses in HBM can differ from the packed tiles above.

  XLA chooses the real physical layout. On a TPU, the Experimental
  torch.tpu.get_device_layout_if_materialized(t) returns (minor_to_major, tiles,
  element_size_in_bits) for a materialized tensor, so the TPU path below compares the two.

View decomposition: the example from the TorchTPU memory model documentation
(https://github.com/google-pytorch/torch_tpu/blob/main/docs/torchtpu_memory_model.md,
"View decomposition"), checked step by step on the CPU.

Usage:
  python code/ch05_memory/padding.py --cpu-smoke              # anywhere: padding table, view
                                                              # decomposition, copy counter check
  python code/ch05_memory/padding.py --shape 20,200 --dtype-bytes 4   # one shape, anywhere
  python code/ch05_memory/padding.py                          # on a TPU VM with TorchTPU: layouts
                                                              # chosen by XLA and memory probes
                                                              # (clone, full and partial writes)

Only APIs listed in torch_tpu/docs/public_apis.md or standard PyTorch are used.
torch.accelerator memory functions are Stable; torch.tpu.get_device_layout_if_materialized is
Experimental.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Callable, Sequence

LANES = 128
SUBLANES = 8
WORD_BYTES = 4
# dtype_bytes -> tile (sublane rows, lanes): 8 sublanes of 32-bit words, narrow types packed.
TILES: dict[int, tuple[int, int]] = {
    4: (SUBLANES, LANES),
    2: (SUBLANES * 2, LANES),
    1: (SUBLANES * 4, LANES),
}


# -------------------------------------------------------------------------------------------------
# Tile padding arithmetic (pure Python, no torch needed)
# -------------------------------------------------------------------------------------------------

def tile_shape(dtype_bytes: int) -> tuple[int, int]:
    """The (sublanes, lanes) tile in elements for an element size in bytes."""
    if isinstance(dtype_bytes, bool) or not isinstance(dtype_bytes, int) or dtype_bytes not in TILES:
        raise ValueError(
            f"dtype_bytes={dtype_bytes!r}: the model has a tiling rule only for 4-, 2- and 1-byte "
            "element types")
    return TILES[dtype_bytes]


def _check_shape(shape: Sequence[int]) -> tuple[int, ...]:
    shape = tuple(shape)
    if len(shape) < 2:
        raise ValueError(
            f"shape={shape}: the rule pads the last two dimensions, so it needs rank >= 2; "
            "reshape a vector to (1, n) or (n, 1) yourself to model it")
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise ValueError(f"shape={shape}: dimensions must be non-negative integers")
    return shape


def padded_shape(shape: tuple[int, ...], dtype_bytes: int) -> tuple[int, ...]:
    """Shape after padding the two minor dimensions up to whole tiles. Leading dims are unchanged."""
    shape = _check_shape(shape)
    rows_tile, lanes_tile = tile_shape(dtype_bytes)
    *lead, rows, cols = shape
    return (*lead, math.ceil(rows / rows_tile) * rows_tile, math.ceil(cols / lanes_tile) * lanes_tile)


def logical_bytes(shape: tuple[int, ...], dtype_bytes: int) -> int:
    tile_shape(dtype_bytes)
    return math.prod(_check_shape(shape)) * dtype_bytes


def padded_bytes(shape: tuple[int, ...], dtype_bytes: int) -> int:
    return math.prod(padded_shape(shape, dtype_bytes)) * dtype_bytes


def padding_overhead(shape: tuple[int, ...], dtype_bytes: int) -> float:
    """Extra bytes from padding, as a fraction of the logical bytes: padded / logical - 1.

    0.0 means the shape is tile aligned. (20, 200) float32 gives 2144 / 4000 = 0.536.
    """
    logical = logical_bytes(shape, dtype_bytes)
    if logical == 0:
        raise ValueError(f"shape={tuple(shape)} has no elements; overhead is undefined")
    return padded_bytes(shape, dtype_bytes) / logical - 1.0


def utilization(shape: tuple[int, ...], dtype_bytes: int) -> float:
    """Fraction of the padded slots that hold real elements: logical / padded."""
    return 1.0 / (1.0 + padding_overhead(shape, dtype_bytes))


def padding_report(shape: tuple[int, ...], dtype_bytes: int) -> str:
    p = padded_shape(shape, dtype_bytes)
    lb, pb = logical_bytes(shape, dtype_bytes), padded_bytes(shape, dtype_bytes)
    return (f"{str(tuple(shape)):>20} x {dtype_bytes} B  tile {tile_shape(dtype_bytes)}  "
            f"padded {str(p):>20}  logical {lb:>12,} B  padded {pb:>12,} B  "
            f"overhead {padding_overhead(shape, dtype_bytes):8.2%}  "
            f"utilization {utilization(shape, dtype_bytes):7.2%}")


# Shapes the chapter discusses. NHWC is the NCHW activation in channels_last order.
EXAMPLES: list[tuple[str, tuple[int, ...], int]] = [
    ("(20, 200) float32, example", (20, 200), 4),
    ("(20, 200) bfloat16", (20, 200), 2),
    ("(4096, 4096) float32, aligned", (4096, 4096), 4),
    ("(4097, 4097) float32, +1 cliff", (4097, 4097), 4),
    ("(1024, 1, 1) float32, worst case", (1024, 1, 1), 4),
    ("NCHW (32, 512, 7, 7) bfloat16", (32, 512, 7, 7), 2),
    ("NHWC (32, 7, 7, 512) bfloat16", (32, 7, 7, 512), 2),
]


# -------------------------------------------------------------------------------------------------
# View decomposition (the memory model doc's example), checked on the CPU
# -------------------------------------------------------------------------------------------------

# (Python step, StableHLO op named in the doc's comment, function from previous tensor to next)
VIEW_STEPS: list[tuple[str, str, Callable]] = [
    ("base[1:]", "slice", lambda t: t[1:]),
    (".view(3, 3)", "reshape", lambda t: t.view(3, 3)),
    ("[:2, ::2]", "slice", lambda t: t[:2, ::2]),
    (".t()", "transpose", lambda t: t.t()),
    (".unsqueeze(-1)", "reshape", lambda t: t.unsqueeze(-1)),
    (".expand(2, 2, 2)", "broadcast_in_dim", lambda t: t.expand(2, 2, 2)),
]
DOC_SIZES, DOC_STRIDES, DOC_OFFSET = (2, 2, 2), (2, 3, 0), 1


def decompose_doc_example(device: str = "cpu") -> list[dict]:
    """Run the six logical steps; record shape, strides, offset and values after each one."""
    import torch

    t = torch.arange(10, dtype=torch.float, device=device)
    rows = []
    for py, op, fn in VIEW_STEPS:
        t = fn(t)
        rows.append({"python": py, "stablehlo": op, "shape": tuple(t.shape), "stride": tuple(t.stride()),
                     "offset": t.storage_offset(), "contiguous": t.is_contiguous(),
                     "values": t.cpu().tolist()})
    return rows


def physical_view(device: str = "cpu"):
    import torch

    base = torch.arange(10, dtype=torch.float, device=device)
    return base.as_strided(size=DOC_SIZES, stride=DOC_STRIDES, storage_offset=DOC_OFFSET)


def logical_view(device: str = "cpu"):
    import torch

    t = torch.arange(10, dtype=torch.float, device=device)
    for _, _, fn in VIEW_STEPS:
        t = fn(t)
    return t


# -------------------------------------------------------------------------------------------------
# Counting copies in an XLA HLO dump (XLA_FLAGS="--xla_dump_hlo_as_text --xla_dump_to=DIR")
# -------------------------------------------------------------------------------------------------

_COPY_RE = re.compile(r"=\s*\S+\s+copy\(")


def count_copy_ops(dump_dir: str | Path) -> dict[str, int]:
    """Count `copy` instructions in every *after_optimizations.txt file of an HLO dump.

    A heuristic for finding relayouts and materialized views between runs of the same step: the
    same ops show up as `copy` in XProf's Op Profile. Returns {file name: count}, non-zero only.
    """
    out = {}
    for f in sorted(Path(dump_dir).glob("*after_optimizations.txt")):
        n = sum(1 for line in f.read_text(errors="replace").splitlines() if _COPY_RE.search(line))
        if n:
            out[f.name] = n
    return out


# -------------------------------------------------------------------------------------------------
# CPU smoke
# -------------------------------------------------------------------------------------------------

def cpu_smoke() -> int:
    import tempfile

    import torch

    print("CPU SMOKE: tile arithmetic and view decomposition only; no TPU layouts or memory numbers.")
    print("\n1. Tile padding (rule: last two dims padded to (8 * 4 / dtype_bytes, 128) elements)")
    print(f"   {'shape and dtype':<34} {'tile':<10} {'padded shape':<20} {'overhead':>9} {'utilization':>12}")
    for name, shape, nbytes in EXAMPLES:
        print(f"   {name:<34} {str(tile_shape(nbytes)):<10} {str(padded_shape(shape, nbytes)):<20} "
              f"{padding_overhead(shape, nbytes):>9.1%} {utilization(shape, nbytes):>12.2%}")
    assert padded_shape((20, 200), 4) == (24, 256)
    assert math.prod(padded_shape((20, 200), 4)) == 6144
    assert abs(utilization((1024, 1, 1), 4) - 1 / 1024) < 1e-12
    for bad in (8, 3):
        try:
            tile_shape(bad)
        except ValueError:
            print(f"   dtype_bytes={bad}: rejected (no rule in the model)")
        else:
            raise AssertionError(f"dtype_bytes={bad} should be rejected")

    print("\n2. View decomposition of as_strided(sizes=(2, 2, 2), strides=(2, 3, 0), storage_offset=1)")
    for r in decompose_doc_example():
        print(f"   {r['python']:<18} -> {r['stablehlo']:<17} shape {str(r['shape']):<10} "
              f"stride {str(r['stride']):<10} offset {r['offset']}  contiguous {r['contiguous']}")
    p, lv = physical_view(), logical_view()
    same = torch.equal(p, lv) and p.stride() == lv.stride() and p.storage_offset() == lv.storage_offset()
    print(f"   as_strided view vs six logical steps: {'identical' if same else 'DIFFERENT'} "
          f"(values {p.tolist()})")
    assert same

    print("\n3. Copy counter on a synthetic HLO dump")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "module_0001.tt_jit_mul.after_optimizations.txt").write_text(
            "ENTRY main {\n  %p = f32[8,128]{1,0} parameter(0)\n"
            "  ROOT %m = f32[8,128]{1,0} multiply(%p, %p)\n}\n")
        (Path(d) / "module_0002.tt_jit_permute.after_optimizations.txt").write_text(
            "ENTRY main {\n  %p = f32[128,8]{1,0} parameter(0)\n"
            "  ROOT %copy.1 = f32[128,8]{0,1} copy(%p)\n}\n")
        counts = count_copy_ops(d)
    print(f"   copies found: {counts}")
    assert counts == {"module_0002.tt_jit_permute.after_optimizations.txt": 1}
    print("\nCPU smoke passed.")
    return 0


# -------------------------------------------------------------------------------------------------
# TPU path
# -------------------------------------------------------------------------------------------------

def tpu_available() -> bool:
    try:
        import torch

        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu"


def layout_report(device) -> None:
    """Compare the tile this book's rule predicts with the layout XLA chose (Experimental API)."""
    import torch

    cases = [((20, 200), torch.float32), ((20, 200), torch.bfloat16), ((20, 200), torch.int8),
             ((1024, 1, 1), torch.float32), ((4097, 4097), torch.float32)]
    print("1. Layouts chosen by XLA (torch.tpu.get_device_layout_if_materialized)")
    for shape, dtype in cases:
        t = torch.ones(shape, dtype=dtype, device=device)
        torch.accelerator.synchronize()
        nbytes = t.element_size()
        layout = torch.tpu.get_device_layout_if_materialized(t)
        predicted = padded_shape(shape, nbytes)
        if layout is None:
            got = "not materialized yet"
        else:
            minor_to_major, tiles, bits = layout
            got = f"minor_to_major={minor_to_major} tiles={tiles} element_size_in_bits={bits}"
        print(f"   {str(shape):<14} {str(dtype):<15} model tile {tile_shape(nbytes)} -> padded {predicted}; "
              f"XLA: {got}")


def _probe(device, label: str, setup: Callable, action: Callable, nbytes: int, doc: str) -> None:
    import torch

    acc = torch.accelerator
    state = setup()
    acc.synchronize()
    acc.reset_peak_memory_stats()
    before = acc.memory_allocated()
    keep = action(state)
    acc.synchronize()
    peak = acc.max_memory_allocated() - before
    now = acc.memory_allocated() - before
    print(f"   {label:<38} peak +{peak / nbytes:5.2f}x  held +{now / nbytes:5.2f}x  (docs: {doc})")
    del keep, state


def memory_probes(device, rows: int = 8192, cols: int = 8192) -> None:
    """Peak and held HBM, in units of one base tensor, for clone, full and partial writes."""
    import torch

    nbytes = rows * cols * 4
    print(f"\n2. Memory probes on a ({rows}, {cols}) float32 tensor ({nbytes / 2**20:.0f} MiB = 1.00x)")
    print("   torch.accelerator.memory_allocated / max_memory_allocated around each action")

    def fresh():
        return {"x": torch.zeros(rows, cols, device=device)}

    _probe(device, "y = x.clone()", fresh, lambda s: s["x"].clone(), nbytes,
           "copy-on-write: no new buffer yet")

    def clone_then_write(s):
        y = s["x"].clone()
        y[0] = 1.0
        return y

    _probe(device, "y = x.clone(); y[0] = 1.0", fresh, clone_then_write, nbytes,
           "the write needs a second buffer")

    def full_overwrite(s):
        s["x"].mul_(2.0)
        return None

    _probe(device, "x.mul_(2.0)  (whole tensor)", fresh, full_overwrite, nbytes,
           "donation when it is the last reference")

    def partial_write(s):
        s["x"][0] = 1.0
        return None

    _probe(device, "x[0] = 1.0  (one row)", fresh, partial_write, nbytes,
           "donation if provable, else a copy of all of x")

    def partial_with_alias(s):
        v = s["x"][1:]          # a second view keeps the storage alive and shared
        s["x"][0] = 1.0
        return v

    _probe(device, "x[0] = 1.0 with a live view of x", fresh, partial_with_alias, nbytes,
           "watch for a full-size copy")
    free_b, total_b = torch.accelerator.get_memory_info()
    print(f"   get_memory_info: {free_b / 2**30:.2f} GiB free of {total_b / 2**30:.2f} GiB")
    print("   Peak values near 1.00x mean a second full buffer existed during the action; near 0 means"
          " none did.")


def tpu_main() -> int:
    import torch

    device = torch.accelerator.current_accelerator()
    print(f"device: {device}  eager mode: {torch.tpu.eager_mode}")
    layout_report(device)
    memory_probes(device)
    lv = logical_view(device)
    pv = physical_view(device)
    ok = torch.equal(lv.cpu(), pv.cpu())
    print(f"\n3. View decomposition on the TPU: as_strided vs logical steps: {'identical' if ok else 'DIFFERENT'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the CPU checks; no TPU needed")
    ap.add_argument("--shape", help="comma-separated shape, e.g. 20,200; prints its padding and exits")
    ap.add_argument("--dtype-bytes", type=int, default=4, help="element size in bytes: 4, 2 or 1")
    args = ap.parse_args(argv)
    if args.shape:
        shape = tuple(int(s) for s in args.shape.split(","))
        print(padding_report(shape, args.dtype_bytes))
        return 0
    if args.cpu_smoke:
        return cpu_smoke()
    if not tpu_available():
        print("This path needs a TPU with TorchTPU installed. On a laptop, run with --cpu-smoke, "
              "or --shape 20,200 --dtype-bytes 4 for one shape.")
        return 2
    return tpu_main()


if __name__ == "__main__":
    sys.exit(main())

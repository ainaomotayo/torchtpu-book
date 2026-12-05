# Copyright 2026 the TorchTPU Book contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Plan the tiles of the fused residual RMSNorm + SwiGLU kernel before writing it.

Pure Python: no torch, no jax. It answers the three questions that break a Pallas kernel before
it computes anything:

1. Are the block shapes legal TPU tiles? The JAX Pallas TPU guide: the last two dimensions of a
   block must be divisible by 8 and 128, or equal to the array's dimensions. This book's tile
   model (chapter 5, `tile_padding_report`) packs narrow types, so a bf16
   block whose rows are not a multiple of 16 is legal but fills only part of its packed tiles;
   that is reported as a note, not a problem.
2. Does the grid cover the array? `grid = rows // block_rows` silently drops a remainder.
3. Does the kernel fit in VMEM? Pallas pipelines every BlockSpec operand (the copy of the next
   block overlaps compute on this one), so each block is counted twice, padded to whole tiles.

It also estimates the HBM bytes the kernel reads for each grid order. Pallas runs the grid
sequentially in lexicographic order and skips the HBM copy when consecutive steps use the same
block index (JAX Pallas TPU guide, "BlockSpecs and grid iteration"), so the order decides which
operand is fetched once and which is fetched again for every outer step.

Parts of this module derive from code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py
(Apache 2.0; see NOTICE).
"""
from __future__ import annotations

import dataclasses
import math

MiB = 2**20
LANES = 128
# Ridge points in FLOPs per byte, from book chapter 2 (peak bf16 FLOP/s over HBM bandwidth).
RIDGE = {"v6e": 560.0, "v7x": 313.0}
# The scoped VMEM limit the TorchTitan TPU optimization guide sets on v6e
# (--xla_tpu_scoped_vmem_limit_kib=65536). Generation-specific; used here only as a budget.
DEFAULT_VMEM_BUDGET = 64 * MiB
GRID_ORDERS = ("rows_outer", "inter_outer")


def sublanes(dtype_bytes: int) -> int:
    """Rows per tile: 8 for 4-byte types, 16 for 2-byte, 32 for 1-byte (chapter 5)."""
    return 8 * max(1, 4 // dtype_bytes)


def padded_bytes(rows: int, cols: int, dtype_bytes: int) -> int:
    """Bytes of a (rows, cols) block once padded to whole (sublanes, 128) tiles."""
    s = sublanes(dtype_bytes)
    return math.ceil(rows / s) * s * math.ceil(cols / LANES) * LANES * dtype_bytes


def _block_dim_ok(block: int, full: int, multiple: int) -> bool:
    return block == full or block % multiple == 0


@dataclasses.dataclass
class TilePlan:
    rows: int
    hidden: int
    inter: int
    dtype_bytes: int
    block_rows: int
    block_inter: int
    grid_order: str
    grid: tuple[int, int]
    problems: list[str]
    notes: list[str]
    vmem_bytes: int
    vmem_budget: int
    hbm_read_bytes: int
    hbm_write_bytes: int
    flops: int
    intermediates_bytes: int

    @property
    def aligned(self) -> bool:
        return not self.problems

    @property
    def fits(self) -> bool:
        return self.vmem_bytes <= self.vmem_budget

    @property
    def ok(self) -> bool:
        return self.aligned and self.fits

    @property
    def vmem_mib(self) -> float:
        return self.vmem_bytes / MiB

    @property
    def steps(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def intensity(self) -> float:
        """FLOPs per HBM byte of the fused kernel (reads plus the output write)."""
        return self.flops / (self.hbm_read_bytes + self.hbm_write_bytes)

    def summary(self) -> str:
        status = "ok" if self.ok else ("does not fit" if self.aligned else "misaligned")
        return (f"rows={self.rows} hidden={self.hidden} inter={self.inter} {self.dtype_bytes}B "
                f"blocks=({self.block_rows}, {self.block_inter}) {self.grid_order} "
                f"grid={self.grid}: VMEM {self.vmem_mib:.2f} / {self.vmem_budget / MiB:.0f} MiB, "
                f"HBM read {self.hbm_read_bytes / MiB:.1f} MiB, "
                f"intensity {self.intensity:.0f} FLOPs/B [{status}]")


def plan_tiles(rows: int, hidden: int, inter: int, *, dtype_bytes: int = 2,
               block_rows: int = 256, block_inter: int | None = None,
               grid_order: str = "rows_outer",
               vmem_budget: int = DEFAULT_VMEM_BUDGET) -> TilePlan:
    """Checks alignment and coverage, and estimates VMEM and HBM traffic for one configuration.

    Blocks per grid step: x and residual (block_rows, hidden), norm weight (1, hidden), gate and up
    weights (hidden, block_inter) each, output (block_rows, block_inter). All are double-buffered.
    The float32 intermediates h (block_rows, hidden) and g, u (block_rows, block_inter) are counted
    once.
    """
    if grid_order not in GRID_ORDERS:
        raise ValueError(f"grid_order must be one of {GRID_ORDERS}, got {grid_order!r}")
    br = min(block_rows, rows)
    bi = inter if block_inter is None else min(block_inter, inter)
    s = sublanes(dtype_bytes)
    problems: list[str] = []
    if rows % br:
        problems.append(f"rows={rows} is not a multiple of block_rows={br}: "
                        f"the last {rows % br} rows would never be computed")
    if inter % bi:
        problems.append(f"inter={inter} is not a multiple of block_inter={bi}: "
                        f"the last {inter % bi} columns would never be computed")
    notes: list[str] = []
    if not _block_dim_ok(br, rows, 8):
        problems.append(f"block_rows={br} is not a multiple of 8 sublanes (nor all {rows} rows)")
    elif not _block_dim_ok(br, rows, s):
        notes.append(f"block_rows={br} is not a multiple of {s}: {dtype_bytes}-byte values pack "
                     f"{s} rows per tile, so part of each tile is padding")
    if hidden % LANES:
        problems.append(f"hidden={hidden} is not a multiple of {LANES} lanes")
    if not _block_dim_ok(bi, inter, LANES):
        problems.append(f"block_inter={bi} is not a multiple of {LANES} lanes (nor all of inter)")
    elif inter % LANES:
        problems.append(f"inter={inter} is not a multiple of {LANES} lanes")

    nr, ni = max(1, rows // br), max(1, inter // bi)
    grid = (nr, ni) if grid_order == "rows_outer" else (ni, nr)

    blocks = (2 * padded_bytes(br, hidden, dtype_bytes)          # x, residual
              + padded_bytes(1, hidden, dtype_bytes)             # norm weight, padded to a tile
              + 2 * padded_bytes(hidden, bi, dtype_bytes)        # gate, up
              + padded_bytes(br, bi, dtype_bytes))               # output
    f32 = padded_bytes(br, hidden, 4) + 2 * padded_bytes(br, bi, 4)
    vmem = 2 * blocks + f32

    x_bytes = 2 * rows * hidden * dtype_bytes                    # x and residual, once
    w_bytes = 2 * hidden * inter * dtype_bytes                   # gate and up, once
    norm_bytes = hidden * dtype_bytes
    if grid_order == "rows_outer":
        # x's block index is constant across the inner (inter) axis: fetched once per row tile.
        # The weight blocks change every step unless there is one inter tile.
        reads = x_bytes + norm_bytes + (w_bytes if ni == 1 else w_bytes * nr)
    else:
        # The weight blocks are constant across the inner (rows) axis: fetched once.
        reads = w_bytes + norm_bytes + (x_bytes if nr == 1 else x_bytes * ni)
    writes = rows * inter * dtype_bytes
    flops = 2 * 2 * rows * hidden * inter                        # two matmuls
    # h and y (rows, hidden), g and u (rows, inter): written and read back once each in eager.
    intermediates = 2 * (2 * rows * hidden + 2 * rows * inter) * dtype_bytes
    return TilePlan(rows, hidden, inter, dtype_bytes, br, bi, grid_order, grid, problems, notes,
                    vmem, vmem_budget, reads, writes, flops, intermediates)


def best_block_inter(rows: int, hidden: int, inter: int, *, dtype_bytes: int = 2,
                     block_rows: int = 256, grid_order: str = "rows_outer",
                     vmem_budget: int = DEFAULT_VMEM_BUDGET) -> TilePlan | None:
    """The largest block_inter (a multiple of 128 dividing inter, or inter itself) that fits."""
    candidates = [inter] + [b for b in range(inter - inter % LANES, 0, -LANES)
                            if b != inter and inter % b == 0]
    for bi in candidates:
        plan = plan_tiles(rows, hidden, inter, dtype_bytes=dtype_bytes, block_rows=block_rows,
                          block_inter=bi, grid_order=grid_order, vmem_budget=vmem_budget)
        if plan.ok:
            return plan
    return None

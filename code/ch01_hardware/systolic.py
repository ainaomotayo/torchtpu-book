#!/usr/bin/env python3
"""Cycle-by-cycle model of a weight-stationary systolic array (chapter 1).

This is a simplified model, not a description of the real MXU's timing. It follows the
mechanism described in the scaling book's "How does a systolic array work?" appendix
(https://jax-ml.github.io/scaling-book/tpus/#appendix-b-how-does-a-systolic-array-work): the weights W[K, N] are loaded into a K x N grid of
multiply-add cells and stay there; activation rows X[b, :] enter from the left, skewed by
one cycle per row, and move right one cell per cycle; partial sums move down one cell per
cycle; each finished output Y[b, n] leaves the bottom of column n.

Cell (k, n) holds W[k, n]. Activation X[b, k] reaches cell (k, n) at cycle b + k + n, where
it is multiplied by W[k, n] and added to the partial sum arriving from cell (k - 1, n).
Y[b, n] leaves the bottom of column n at the end of cycle b + (K - 1) + n.

Usage:
  python code/ch01_hardware/systolic.py --cpu-smoke   # runs on CPU, checks the model against X @ W
  python code/ch01_hardware/systolic.py               # same model; there is no TPU path,
                                                      # because the MXU is not programmable cell by cell
"""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass, field

Matrix = list[list[float]]


@dataclass
class Snapshot:
    """State of the array at the end of one cycle."""

    cycle: int
    act: list[list[float | None]]          # activation value held in each cell (None = idle)
    act_id: list[list[tuple[int, int] | None]]  # (b, k) index of that activation
    psum: list[list[float | None]]         # partial sum held in each cell (None = idle)
    outputs: dict[tuple[int, int], float] = field(default_factory=dict)  # (b, n) -> Y value leaving this cycle


def matmul(x: Matrix, w: Matrix) -> Matrix:
    """Reference X @ W in plain Python."""
    k = len(w)
    n = len(w[0])
    return [[sum(row[i] * w[i][j] for i in range(k)) for j in range(n)] for row in x]


def simulate(x: Matrix, w: Matrix) -> tuple[Matrix, list[Snapshot]]:
    """Run the array register by register. Returns (Y, one snapshot per cycle)."""
    b_rows, k_dim = len(x), len(x[0])
    if len(w) != k_dim:
        raise ValueError(f"inner dimensions differ: X has {k_dim} columns, W has {len(w)} rows")
    n_dim = len(w[0])

    act: list[list[float | None]] = [[None] * n_dim for _ in range(k_dim)]
    act_id: list[list[tuple[int, int] | None]] = [[None] * n_dim for _ in range(k_dim)]
    psum: list[list[float | None]] = [[None] * n_dim for _ in range(k_dim)]
    y: Matrix = [[0.0] * n_dim for _ in range(b_rows)]
    snaps: list[Snapshot] = []

    last_cycle = (b_rows - 1) + (k_dim - 1) + (n_dim - 1)
    for t in range(last_cycle + 1):
        new_act = [[None] * n_dim for _ in range(k_dim)]
        new_id = [[None] * n_dim for _ in range(k_dim)]
        new_psum = [[None] * n_dim for _ in range(k_dim)]
        for k in range(k_dim):
            for n in range(n_dim):
                # Activation arrives from the left neighbour, or from the input edge.
                if n == 0:
                    b = t - k
                    a, aid = (x[b][k], (b, k)) if 0 <= b < b_rows else (None, None)
                else:
                    a, aid = act[k][n - 1], act_id[k][n - 1]
                new_act[k][n], new_id[k][n] = a, aid
                if a is None:
                    continue
                # Partial sum arrives from the cell above (zero at the top edge).
                above = 0.0 if k == 0 else psum[k - 1][n]
                if above is None:
                    raise AssertionError(f"cycle {t}: cell ({k},{n}) active but no partial sum above")
                new_psum[k][n] = above + a * w[k][n]
        act, act_id, psum = new_act, new_id, new_psum
        outputs = {}
        for n in range(n_dim):
            if psum[k_dim - 1][n] is not None:
                b = t - (k_dim - 1) - n
                y[b][n] = psum[k_dim - 1][n]
                outputs[(b, n)] = psum[k_dim - 1][n]
        snaps.append(Snapshot(t, [r[:] for r in act], [r[:] for r in act_id], [r[:] for r in psum], outputs))
    return y, snaps


def cycles_for(b_rows: int, k_dim: int, n_dim: int) -> int:
    """Cycles from the first activation entering to the last output leaving (this model)."""
    return b_rows + k_dim + n_dim - 2


def _cpu_smoke() -> int:
    rng = random.Random(0)
    for b_rows, k_dim, n_dim in [(3, 3, 3), (1, 4, 2), (5, 2, 3), (8, 8, 8)]:
        x = [[rng.randint(-3, 3) for _ in range(k_dim)] for _ in range(b_rows)]
        w = [[rng.randint(-3, 3) for _ in range(n_dim)] for _ in range(k_dim)]
        y, snaps = simulate(x, w)
        assert y == matmul(x, w), (b_rows, k_dim, n_dim)
        assert len(snaps) == cycles_for(b_rows, k_dim, n_dim)
        print(f"X[{b_rows},{k_dim}] @ W[{k_dim},{n_dim}]: matches reference in {len(snaps)} cycles")
    print("cpu-smoke OK (simplified model only; nothing here runs on or measures a TPU)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="check the model against X @ W on CPU")
    ap.parse_args(argv)
    # The model is pure Python with or without the flag; the MXU itself cannot be driven cell by cell.
    return _cpu_smoke()


if __name__ == "__main__":
    sys.exit(main())

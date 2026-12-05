#!/usr/bin/env python3
"""Ring cost model for the four core collectives (book chapter 13).

The model is the one the scaling book derives for a ring of devices joined by ICI links
("How to Scale Your Model", Part 3, https://jax-ml.github.io/scaling-book/sharding/), restated in
the units a PyTorch user sees:

* ``bytes_`` is the size of the largest buffer one rank passes to the ``torch.distributed`` call:
  the gathered output of ``all_gather_into_tensor``, the unreduced input of
  ``reduce_scatter_tensor``, the tensor given to ``all_reduce``, and the input (equal in size to
  the output) of ``all_to_all_single``.
* ``n`` is the number of ranks on the ring.
* ``link_bw`` is the bandwidth of one link in one direction, in bytes per second. Chapter 1's
  table gives the scaling book's figure: 45 GB/s on v4 and v5e, 90 GB/s on v5p, v6e and v7x.
* ``bidirectional=True`` (the default) models a ring with a wraparound link, so each rank sends to
  both neighbours at once and has ``2 * link_bw`` of bandwidth, the scaling book's
  :math:`W_\\text{ici}`. ``bidirectional=False`` models one direction only, which is also what a
  line of chips without a wraparound link achieves (the scaling book's v5e example with an axis of
  4) and what a ring over DCN achieves when ``link_bw`` is a chip's DCN egress.

Bandwidth terms (ring algorithm, every rank's buffer of ``V = bytes_`` bytes; W = link_bw):

=================  ======================================  =========================================
kind               bidirectional                           one direction
=================  ======================================  =========================================
all_gather         V (n-1) / (2 n W)                       V (n-1) / (n W)
reduce_scatter     V (n-1) / (2 n W)                       V (n-1) / (n W)
all_reduce         2 V (n-1) / (2 n W)                     2 V (n-1) / (n W)
all_to_all         V floor(n^2/4) / (2 n W)                V (n-1) / (2 W)
=================  ======================================  =========================================

All-gather: each rank's shard of ``V / n`` bytes must reach the ``n - 1`` other ranks; on a ring a
shard is forwarded one hop per step, so every link carries ``(n - 1) / n`` of ``V`` (split over
the two directions when the ring is bidirectional). Reduce-scatter moves the same bytes in the
other order and adds as it goes. All-reduce is a reduce-scatter followed by an all-gather, so it
costs twice as much. In the limit of large ``n`` these are the scaling book's ``V / W_ici`` and
``2 V / W_ici``.

All-to-all: each rank splits its buffer into ``n`` chunks of ``V / n`` bytes and sends chunk ``j``
to rank ``j``. A chunk travels ``d`` hops for a destination ``d`` steps away; one direction sums
``1 + 2 + ... + (n - 1)``, both directions take the shorter way round and sum to
``floor(n^2 / 4)``. Spread over the ring's links this gives the table. For the same logical array
(``V_total = n * V``), the bidirectional all-to-all costs ``V_total / (8 W)`` for even ``n``, the
scaling book's ``V / (4 W_ici)``: a quarter of an all-gather of that array when ``n`` is large.

Latency: each step of a ring algorithm crosses one link, and the scaling book gives about 1 us of
fixed cost per hop. With ``hop_latency`` set, the result is
``max(steps * hop_latency, bandwidth term)``, the scaling book's form, where ``steps`` is the
longest path a byte takes: ``ceil((n - 1) / 2)`` bidirectional or ``n - 1`` one-way for
all-gather, reduce-scatter and all-to-all, and twice that for all-reduce.

Run ``python cost_model.py`` for a table of the four collectives on a 16-chip ICI ring.
"""
from __future__ import annotations

import argparse
import math

KINDS = ("all_gather", "reduce_scatter", "all_reduce", "all_to_all")

# Chapter 1 ("Generations at a glance"): ICI per link, one way, the scaling book's figures
# ("How to Think About TPUs", https://jax-ml.github.io/scaling-book/tpus/).
ICI_LINK_BW = {"v4": 45e9, "v5e": 45e9, "v5p": 90e9, "v6e": 90e9, "v7x": 90e9}
# Chapter 1 ("Networking"): about 12.5 GB/s of DCN egress per v7x chip (scaling book).
DCN_EGRESS_V7X = 12.5e9
# Scaling book, Part 3 ("A note on ICI latency"): "typically around 1us" per hop.
HOP_LATENCY_S = 1e-6


def _check(kind: str, bytes_: int, n: int, link_bw: float) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown collective kind {kind!r}; expected one of {', '.join(KINDS)}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    if bytes_ < 0:
        raise ValueError(f"bytes_ must be >= 0, got {bytes_!r}")
    if not link_bw > 0:
        raise ValueError(f"link_bw must be > 0 bytes/s, got {link_bw!r}")


def ring_steps(kind: str, n: int, *, bidirectional: bool = True) -> int:
    """Number of sequential link crossings on the longest path (the latency term's multiplier)."""
    _check(kind, 0, n, 1.0)
    one = math.ceil((n - 1) / 2) if bidirectional else n - 1
    if kind == "all_to_all":
        one = n // 2 if bidirectional else n - 1
    return 2 * one if kind == "all_reduce" else one


def bandwidth_time(kind: str, bytes_: int, n: int, link_bw: float, *,
                   bidirectional: bool = True) -> float:
    """The bandwidth term alone, in seconds."""
    _check(kind, bytes_, n, link_bw)
    if n == 1:
        return 0.0
    v = float(bytes_)
    if kind == "all_to_all":
        if bidirectional:
            return v * (n * n // 4) / (2 * n * link_bw)
        return v * (n - 1) / (2 * link_bw)
    per_link = v * (n - 1) / n            # bytes every link carries in one direction, one-way ring
    if bidirectional:
        per_link /= 2                     # half of each shard goes each way round
    t = per_link / link_bw
    return 2 * t if kind == "all_reduce" else t


def collective_time(kind: str, bytes_: int, n: int, link_bw: float, *,
                    bidirectional: bool = True, hop_latency: float = 0.0) -> float:
    """Estimated time in seconds of one collective on a ring of ``n`` ranks.

    Args:
      kind: ``"all_gather"``, ``"reduce_scatter"``, ``"all_reduce"`` or ``"all_to_all"``.
      bytes_: size in bytes of the largest buffer one rank passes to the collective (see the
        module docstring).
      n: number of ranks on the ring, at least 1.
      link_bw: bandwidth of one link in one direction, bytes per second.
      bidirectional: whether the ring sends both ways (a wraparound link exists).
      hop_latency: fixed cost per link crossing in seconds; 0 gives the pure bandwidth term.

    Raises:
      ValueError: unknown ``kind``, ``n < 1``, negative ``bytes_`` or non-positive ``link_bw``.
    """
    t_bw = bandwidth_time(kind, bytes_, n, link_bw, bidirectional=bidirectional)
    if hop_latency < 0:
        raise ValueError(f"hop_latency must be >= 0, got {hop_latency!r}")
    if n == 1:
        return 0.0
    return max(ring_steps(kind, n, bidirectional=bidirectional) * hop_latency, t_bw)


def latency_crossover_bytes(kind: str, n: int, link_bw: float, hop_latency: float, *,
                            bidirectional: bool = True) -> float:
    """Buffer size below which the latency term dominates (the two terms are equal)."""
    unit = bandwidth_time(kind, 1, n, link_bw, bidirectional=bidirectional)
    if unit == 0:
        return math.inf
    return ring_steps(kind, n, bidirectional=bidirectional) * hop_latency / unit


def _fmt_time(t: float) -> str:
    if t >= 1e-3:
        return f"{t * 1e3:9.2f} ms"
    return f"{t * 1e6:9.1f} us"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--n", type=int, default=16, help="ranks on the ring (default 16)")
    ap.add_argument("--link-gbps", type=float, default=90.0,
                    help="one-way GB/s per link (default 90, v6e/v7x ICI per chapter 1)")
    ap.add_argument("--one-way", action="store_true", help="no wraparound: one direction only")
    ap.add_argument("--hop-us", type=float, default=1.0, help="latency per hop in us (default 1)")
    args = ap.parse_args(argv)
    bw = args.link_gbps * 1e9
    bid = not args.one_way
    print(f"ring of {args.n} ranks, {args.link_gbps:g} GB/s per link one way, "
          f"{'bidirectional' if bid else 'one direction'}, {args.hop_us:g} us per hop")
    sizes = [2**10 * 64, 2**20, 2**20 * 16, 2**20 * 256, 2**30]
    print(f"{'buffer':>10} " + " ".join(f"{k:>16}" for k in KINDS))
    for s in sizes:
        label = f"{s / 2**20:g} MiB" if s >= 2**20 else f"{s / 2**10:g} KiB"
        row = [collective_time(k, s, args.n, bw, bidirectional=bid, hop_latency=args.hop_us * 1e-6)
               for k in KINDS]
        print(f"{label:>10} " + " ".join(f"{_fmt_time(t):>16}" for t in row))
    for k in KINDS:
        x = latency_crossover_bytes(k, args.n, bw, args.hop_us * 1e-6, bidirectional=bid)
        print(f"latency-bound below about {x / 1e3:,.0f} KB per rank: {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

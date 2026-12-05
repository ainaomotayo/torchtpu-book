#!/usr/bin/env python3
"""Group-relative advantages for GRPO (book chapter 15).

Plain Python; it runs anywhere.

GRPO samples a *group* of G completions for each prompt, scores each one, and uses the group
itself as the baseline. For one group with rewards r_1 .. r_G:

    A_i = (r_i - mean(r)) / (pstdev(r) + eps)      # GRPO, std_normalize=True (the default here)
    A_i =  r_i - mean(r)                           # Dr.GRPO mean baseline, std_normalize=False

This is TorchTitan's estimator, ``AdvantageEstimator`` in torchtitan/experiments/rl/rollout/advantage.py
(https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/rl/): population standard deviation
(``statistics.pstdev``), ``eps = 1e-6`` added to the standard deviation (outside the square root),
and ``should_std_normalize=False`` (Dr.GRPO) as *its* default. This module defaults to
``std_normalize=True`` because the chapter introduces the GRPO formula first; pass ``False`` to get
TorchTitan's default.

How epsilon is handled
----------------------
* ``eps`` is added to the population standard deviation, not to the variance. With
  ``eps = 1e-6`` a group whose rewards differ by much more than 1e-6 is unaffected (to about six
  significant figures); a group whose rewards differ only by float noise gets advantages near zero
  instead of noise amplified to unit scale.
* A group whose rewards are all equal (every sample right, or every sample wrong) returns exact
  zeros, whatever ``eps`` is, including ``eps = 0``. The mean is checked for exact equality first,
  so no ``0 / 0`` and no tiny non-zero residue from rounding in the mean (``[0.1, 0.1, 0.1]`` has a
  floating-point mean of 0.10000000000000002).
* ``eps`` must be finite and non-negative. A group of one sample has no baseline and returns
  ``[0.0]``. An empty group, or a non-finite reward, raises ``ValueError``.
* With ``std_normalize=False`` ``eps`` is ignored, as in TorchTitan.

Groups may have different sizes (``rewards`` may be ragged); each group is normalized on its own.
"""
from __future__ import annotations

import argparse
import math
import statistics
from collections.abc import Sequence

EPS = 1e-6  # TorchTitan's rollout/advantage.py: statistics.pstdev(rewards) + 1e-6


def _check_group(group: Sequence[float], index: int) -> list[float]:
    if len(group) == 0:
        raise ValueError(f"group {index} is empty")
    vals = [float(r) for r in group]
    for r in vals:
        if not math.isfinite(r):
            raise ValueError(f"group {index} has a non-finite reward: {r!r}")
    return vals


def group_advantages(group: Sequence[float], *, std_normalize: bool = True,
                     eps: float = EPS) -> list[float]:
    """Advantages for one group of rewards, in group order. See the module docstring."""
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    vals = _check_group(group, 0)
    if all(r == vals[0] for r in vals):  # every sample scored the same: no signal, exact zeros
        return [0.0] * len(vals)
    mean = statistics.fmean(vals)
    centered = [r - mean for r in vals]
    if not std_normalize:
        return centered
    denom = statistics.pstdev(vals) + eps
    return [c / denom for c in centered]


def grpo_advantages(rewards: list[list[float]], *, std_normalize: bool = True,
                    eps: float = EPS) -> list[list[float]]:
    """Group-normalized advantages: one inner list per prompt, in the order of ``rewards``.

    For ``[[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]]`` it returns about
    ``[[1.0, -1.0, -1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]`` (exactly ``±0.5 / (0.5 + 1e-6)`` in the first
    group, whose centered rewards are ±0.5 and population standard deviation 0.5).
    """
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    out = []
    for i, group in enumerate(rewards):
        _check_group(group, i)
        out.append(group_advantages(group, std_normalize=std_normalize, eps=eps))
    return out


def groups_with_signal(rewards: list[list[float]]) -> float:
    """Fraction of groups whose rewards are not all equal: the groups that produce a gradient."""
    if not rewards:
        return 0.0
    live = sum(1 for g in rewards if len(g) > 1 and any(r != g[0] for r in g))
    return live / len(rewards)


EXAMPLES = [
    [1.0, 0.0, 0.0, 1.0],   # half right
    [0.0, 0.0, 0.0, 0.0],   # all wrong: no signal
    [1.0, 1.0, 1.0, 0.0],   # one failure: the rare outcome gets the large advantage
    [1.0] + [0.0] * 7,      # one success in a group of 8
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="print the worked examples (default)")
    ap.parse_args(argv)
    for g in EXAMPLES:
        a = group_advantages(g)
        d = group_advantages(g, std_normalize=False)
        print(f"rewards {g}")
        print(f"   GRPO     {[round(x, 3) for x in a]}")
        print(f"   Dr.GRPO  {[round(x, 3) for x in d]}")
    print(f"groups with signal: {groups_with_signal(EXAMPLES):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

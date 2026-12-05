"""Tests for code/ch15_rl/advantages.py (pure Python)."""
from __future__ import annotations

import importlib.util
import math
import random
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch15_rl"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


adv = _load("advantages", CODE / "advantages.py")


def _torchtitan_reference(rewards, should_std_normalize):
    """The body of AdvantageEstimator.__call__ in torchtitan/experiments/rl/rollout/advantage.py."""
    group_mean = sum(rewards) / len(rewards)
    denom = (statistics.pstdev(rewards) + 1e-6) if should_std_normalize else 1.0
    return [(r - group_mean) / denom for r in rewards]


def test_worked_examples_match_the_chapter():
    out = adv.grpo_advantages([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
    assert out[0] == pytest.approx([1.0, -1.0, -1.0, 1.0], abs=1e-5)
    assert out[1] == [0.0, 0.0, 0.0, 0.0]
    assert out[2] == pytest.approx([1 / math.sqrt(3)] * 3 + [-math.sqrt(3)], abs=1e-5)  # 0.577, -1.732


def test_one_success_in_eight():
    a = adv.group_advantages([1.0] + [0.0] * 7)
    assert a[0] == pytest.approx(math.sqrt(7), rel=1e-5)          # +2.646
    assert a[1:] == pytest.approx([-1 / math.sqrt(7)] * 7, rel=1e-5)  # -0.378


def test_dr_grpo_is_the_mean_baseline():
    assert adv.grpo_advantages([[1.0, 1.0, 1.0, 0.0]], std_normalize=False) == [[0.25, 0.25, 0.25, -0.75]]


@pytest.mark.parametrize("std_normalize", [True, False])
def test_matches_torchtitan_estimator_on_random_groups(std_normalize):
    rng = random.Random(0)
    for _ in range(200):
        g = [rng.choice([0.0, 0.5, 1.0]) if rng.random() < 0.5 else rng.uniform(-3, 3)
             for _ in range(rng.randint(2, 16))]
        if len(set(g)) == 1:
            continue
        ours = adv.group_advantages(g, std_normalize=std_normalize)
        assert ours == pytest.approx(_torchtitan_reference(g, std_normalize), rel=1e-9, abs=1e-12)


def test_matches_reference_torch_version():
    torch = pytest.importorskip("torch")
    sample = _load("sample_03", ROOT / "code" / "samples" / "sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py")
    g = torch.Generator().manual_seed(0)
    r = (torch.rand(32, 8, generator=g) < 0.3).float()
    ref = sample.group_relative_advantages(r.double()).tolist()
    ours = adv.grpo_advantages(r.tolist())
    for a, b in zip(ours, ref):
        assert a == pytest.approx(b, abs=1e-9)


def test_each_group_sums_to_zero_and_is_scale_invariant():
    g = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]
    a = adv.group_advantages(g)
    assert sum(a) == pytest.approx(0.0, abs=1e-12)
    b = adv.group_advantages([10 * r + 7 for r in g])
    assert b == pytest.approx(a, rel=1e-5)
    assert statistics.pstdev(a) == pytest.approx(1.0, rel=1e-5)


def test_constant_groups_give_exact_zeros_even_with_rounding_in_the_mean():
    assert statistics.fmean([0.1, 0.1, 0.1]) != 0.1  # the trap the shortcut avoids
    assert adv.group_advantages([0.1, 0.1, 0.1]) == [0.0, 0.0, 0.0]
    assert adv.group_advantages([1.0] * 8, eps=0.0) == [0.0] * 8
    assert adv.group_advantages([5.0]) == [0.0]


def test_eps_damps_near_ties_instead_of_amplifying_noise():
    g = [1.0, 1.0, 1.0, 1.0 + 1e-9]
    damped = adv.group_advantages(g)                 # eps = 1e-6 >> std ~ 4e-10
    assert max(abs(x) for x in damped) < 1e-3
    raw = adv.group_advantages(g, eps=0.0)           # no eps: unit-scale advantages from noise
    assert max(abs(x) for x in raw) == pytest.approx(math.sqrt(3), rel=1e-3)


def test_ragged_groups_are_normalized_independently():
    out = adv.grpo_advantages([[1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    assert out[0] == pytest.approx([1.0, -1.0], abs=1e-5)
    assert out[1] == pytest.approx([math.sqrt(3), *([-1 / math.sqrt(3)] * 3)], abs=1e-5)


@pytest.mark.parametrize("bad", [[[]], [[1.0, float("nan")]], [[float("inf"), 0.0]]])
def test_invalid_rewards_raise(bad):
    with pytest.raises(ValueError):
        adv.grpo_advantages(bad)


@pytest.mark.parametrize("eps", [-1e-6, float("nan"), float("inf")])
def test_invalid_eps_raises(eps):
    with pytest.raises(ValueError):
        adv.grpo_advantages([[1.0, 0.0]], eps=eps)


def test_groups_with_signal():
    assert adv.groups_with_signal(adv.EXAMPLES) == 0.75
    assert adv.groups_with_signal([]) == 0.0
    assert adv.groups_with_signal([[1.0]]) == 0.0


def test_main_prints_examples(capsys):
    assert adv.main([]) == 0
    assert "-1.732" in capsys.readouterr().out

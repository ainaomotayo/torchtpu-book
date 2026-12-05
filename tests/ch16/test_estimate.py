"""Tests for code/ch16_case_study/estimate.py: the chapter's back-of-envelope numbers."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "code" / "ch16_case_study"
GiB = 2**30


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


est = _load("ch16_estimate_t", DIR / "estimate.py")


def test_parameter_counts():
    p = est.param_counts()
    assert p["layer_proj"] == 483_917_824
    assert p["fsdp"] == 52 * 483_917_824 == 25_163_726_848
    assert p["embed"] == p["head"] == 202048 * 6656 == 1_344_831_488
    assert p["total"] == 27_854_780_928
    assert p["active"] == 26_509_949_440
    assert p["active"] + p["embed"] == p["total"]


def test_layer_pattern():
    assert (est.CONFIG.n_full, est.CONFIG.n_swa) == (13, 39)


def test_naive_logits_about_16_gib():
    # case study: [8, 5120, 202048] in bf16 "would already require about 16 GiB"
    m = est.memory_per_device()
    assert m["naive_logits"] == 8 * 5120 * 202048 * 2
    assert m["naive_logits"] / GiB == pytest.approx(15.42, abs=0.01)
    assert m["loss_chunk_logits"] / GiB == pytest.approx(1.54, abs=0.01)


def test_memory_plan():
    m = est.memory_per_device()
    assert m["sharded_state"] == pytest.approx(25_163_726_848 * 8 / 8)
    assert m["saved_layer_inputs"] / GiB == pytest.approx(26.41, abs=0.01)
    assert est.memory_total(m) / GiB == pytest.approx(72.3, abs=0.1)
    assert est.memory_total(m) < est.HBM_DEVICE
    assert est.memory_total(est.memory_per_device(bytes_per_param=16)) > est.HBM_DEVICE


def test_flops():
    t = est.CONFIG.tokens_per_rank
    assert t == 40_960
    assert est.torchtitan_flops_per_token(seq_len=16384) == 173_454_547_968
    assert est.matmul_flops_per_token_executed() / (6 * est.param_counts()["active"]) == pytest.approx(
        1.316, abs=0.001)


def test_collectives_use_ch13_and_ch14():
    c = est.comm_per_step()
    assert c["all_gather_fwd"] == pytest.approx(25_163_726_848 * 2 * 7 / 8 / 90e9)
    assert c["total"] == pytest.approx(1.573, abs=0.001)
    assert est.comm_per_step(bidirectional=True)["total"] == pytest.approx(c["total"] / 2)
    assert est.fsdp_bytes_sent_per_step() == pytest.approx(3 * 25_163_726_848 * 2 * 7 / 8)


def test_step_time_estimate_vs_measured():
    s = est.step_estimate()
    assert s["model_flops_at_peak"] == pytest.approx(5.648, abs=0.001)
    assert s["executed_matmuls_at_peak"] == pytest.approx(7.435, abs=0.001)
    assert s["comm_one_way_shared_links"] < s["executed_matmuls_at_peak"]
    assert est.measured_step_s(2800) == pytest.approx(14.63, abs=0.01)
    assert est.measured_step_s(2400) == pytest.approx(17.07, abs=0.01)
    # the example README's log sits at the low end of the case study's range
    assert all(17.0 < x < 17.25 for x in est.README_LOG_STEP_S)


def test_torchtitan_recipe_readme_reproduced():
    r = est.RECIPE_README
    f = est.torchtitan_flops_per_token(seq_len=r["seq"])
    assert r["tps_device"] * f / 1e12 == pytest.approx(r["tflops_device"], abs=0.1)
    assert r["tps_device"] * f / est.PEAK_DEVICE * 100 == pytest.approx(r["mfu_pct"], abs=0.05)
    assert r["seq"] / r["tps_device"] == pytest.approx(r["step_s"], abs=0.005)


@pytest.mark.parametrize("row", est.PUBLISHED_TT, ids=lambda r: f"{r['chips']}chips")
def test_torchtitan_scaling_table_reproduced(row):
    f = est.torchtitan_flops_per_token(seq_len=est.RECIPE_SEQ)
    assert row["tps_chip"] * f / est.PEAK_CHIP * 100 == pytest.approx(row["mfu_pct"], abs=0.02)


def test_llama3_405b_both_published_figures():
    sixn, tt = est.llama3_405b_mfu()
    assert sixn > 0.50                              # "50+% MFU"
    assert tt * 100 == pytest.approx(57, abs=0.5)    # "about 57% MFU"


def test_all_checks_pass():
    assert all(ok for ok, _ in est.checks())


def test_cli_smoke():
    r = subprocess.run([sys.executable, str(DIR / "estimate.py"), "--cpu-smoke"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.rstrip().endswith("cpu-smoke: OK")


def test_sharding_embedding_and_head_what_if():
    m16 = est.memory_per_device(bytes_per_param=16)
    m16s = est.memory_per_device(bytes_per_param=16, shard_embed_and_head=True)
    p = est.param_counts()
    saved = m16["replicated_state"] - m16s["replicated_state"]
    assert saved == pytest.approx((p["embed"] + p["head"]) * 16 * 7 / 8)
    assert est.memory_total(m16s) < est.HBM_DEVICE < est.memory_total(m16)

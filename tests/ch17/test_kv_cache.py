"""Tests for code/ch17_inference_math/kv_cache.py, with numbers checked by hand.

Hand checks (bf16 unless stated):
* LLaMA 2-13B (https://jax-ml.github.io/scaling-book/inference/): L=40, K=40, H=128. KV per token
  2 * 40 * 40 * 128 * 2 = 819,200 bytes; 8,192 tokens = 6,710,886,400 bytes (the book's 6.7 GB).
* Muse Glimmer 30B (a 30B-parameter case study): L=52, K=2, H=128. KV per token
  2 * 52 * 2 * 128 * 2 = 53,248 bytes; 13 global layers 13,312 bytes per token.
* MQA vs MHA: K=1 against K=40 is 40 times smaller.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "code" / "ch17_inference_math"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


kc = _load("ch17_kv_cache", DIR / "kv_cache.py")
roofline = _load("ch02_roofline_for_ch17", ROOT / "code" / "ch02_rooflines" / "roofline.py")
cost_model = _load("ch13_cost_model_for_ch17", ROOT / "code" / "ch13_collectives" / "cost_model.py")


# ---- kv_bytes ---------------------------------------------------------------------------------- #

def test_kv_bytes_counts_k_and_v():
    # one layer, one head, head_dim 1, one token, one sequence, bf16: K (2 bytes) + V (2 bytes)
    assert kc.kv_bytes(1, 1, 1, 1, 1) == 4
    assert kc.kv_bytes(1, 1, 1, 1, 1, bytes_per_el=1) == 2


def test_kv_bytes_llama2_13b_hand_checked():
    assert kc.kv_bytes(40, 40, 128, 1, 1) == 819_200
    assert kc.kv_bytes(40, 40, 128, 8192, 1) == 6_710_886_400
    assert kc.kv_bytes(40, 40, 128, 8192, 4) == 4 * 6_710_886_400


def test_kv_bytes_gqa_and_mqa():
    mha = kc.kv_bytes(40, 40, 128, 8192, 1)
    assert kc.kv_bytes(40, 8, 128, 8192, 1) * 5 == mha     # 1:5 GQA, the scaling book's example
    assert kc.kv_bytes(40, 1, 128, 8192, 1) * 40 == mha    # MQA


def test_kv_bytes_fp8_halves():
    assert kc.kv_bytes(52, 2, 128, 4096, 8, bytes_per_el=1) * 2 == kc.kv_bytes(52, 2, 128, 4096, 8)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_kv_bytes_rejects_bad_ints(bad):
    with pytest.raises(ValueError):
        kc.kv_bytes(bad, 1, 1, 1, 1)


def test_scaling_book_int8_example():
    # transformers.md: 8k context, 64 layers, K*H = 8192, int8 -> 2 * 8192 * 64 * 8192 = 8 GiB
    assert kc.kv_bytes(64, 64, 128, 8192, 1, bytes_per_el=1) == 8 * 2**30


def test_muse_glimmer_kv_hand_checked():
    m = kc.MUSE_GLIMMER_30B
    assert (m.global_layers, m.window_layers) == (13, 39)
    assert kc.kv_bytes_per_token(52, 2, 128) == 53_248
    assert kc.model_kv_bytes(m, 1000, cap_window=False) == 53_248_000
    # Below the window every layer holds every position.
    assert kc.model_kv_bytes(m, 2048) == kc.model_kv_bytes(m, 2048, cap_window=False)
    # 4,096 tokens: 13 layers x 4,096 + 39 layers x 2,048 positions, 1,024 bytes per layer-position
    assert kc.model_kv_bytes(m, 4096) == 1024 * (13 * 4096 + 39 * 2048) == 136_314_880
    # Past the window each extra token adds only the global layers' 13,312 bytes.
    assert kc.model_kv_bytes(m, 4097) - kc.model_kv_bytes(m, 4096) == 13_312


# ---- parameters -------------------------------------------------------------------------------- #

def test_param_counts_match_chapter16():
    est = _load("ch16_estimate_for_ch17", ROOT / "code" / "ch16_case_study" / "estimate.py")
    p16 = est.param_counts()
    p17 = kc.param_counts(kc.MUSE_GLIMMER_30B)
    assert p17["total"] == p16["total"] == 27_854_780_928
    assert p17["active"] == p16["active"] == 26_509_949_440


def test_llama2_13b_parameters():
    p = kc.param_counts(kc.LLAMA2_13B)
    assert p["ffn"] == 3 * 5120 * 13824 * 40               # scaling book: 8.5e9
    assert p["attention"] == 4 * 5120 * 5120 * 40          # 4.2e9
    assert p["total"] == 13_015_864_320


def test_tied_embeddings_are_read():
    m = kc.dataclasses.replace(kc.LLAMA2_13B, tied_embeddings=True)
    p = kc.param_counts(m)
    assert p["head"] == 0 and p["active"] == p["total"]


# ---- time -------------------------------------------------------------------------------------- #

@pytest.mark.parametrize("batch,ms", [(1, 4.98), (8, 12.13), (16, 20.30), (32, 36.65), (64, 69.33),
                                      (240, 249.09)])
def test_scaling_book_llama13b_table(batch, ms):
    # https://jax-ml.github.io/scaling-book/inference/: (26 GB + batch * 6.7 GB) / (8 * 0.82e12 B/s)
    t = kc.decode_step_time(26e9, batch * 6.7e9, 8 * 0.82e12)
    assert t * 1e3 == pytest.approx(ms, abs=0.01)


def test_scaling_book_gqa_table_batch_64():
    # 1:5 GQA table: 26 + 85.76 GB at batch 64 -> 17.04 ms
    assert kc.decode_step_time(26e9, 85.76e9, 8 * 0.82e12) * 1e3 == pytest.approx(17.04, abs=0.01)


def test_scaling_book_pop_quiz():
    # 30B int8, v5e 4x4, 100 kB/token KV, 8192 context: batch 4 -> 2.5 ms; batch 256 -> about 21 ms
    kv = 100e3 * 8192
    t4 = kc.decode_step_time_general(4, 30e9, 30e9, 4 * kv, 16 * 1.97e14, 16 * 8.2e11)
    t256 = kc.decode_step_time_general(256, 30e9, 30e9, 256 * kv, 16 * 1.97e14, 16 * 8.2e11)
    assert t4 * 1e3 == pytest.approx(2.5, abs=0.05)
    assert t256 * 1e3 == pytest.approx(21, abs=0.5)


def test_decode_floor_muse_glimmer_v7x():
    v7 = kc.DEVICES["v7x"]
    wb = kc.weight_bytes_per_step(kc.MUSE_GLIMMER_30B)
    assert wb == 2 * 26_509_949_440
    t = kc.decode_step_time(wb, 0, v7.hbm_bw)
    assert t * 1e3 == pytest.approx(14.37, abs=0.01)                # 53.02 GB / 3,690 GB/s
    assert t * 1e3 / kc.CASE_STUDY_DECODE_MS == pytest.approx(0.61, abs=0.01)
    # if the case-study run had spanned both devices of the chip (2x bandwidth), the ratio is 30%
    t2 = kc.decode_step_time(wb, 0, 2 * v7.hbm_bw)
    assert t2 * 1e3 / kc.CASE_STUDY_DECODE_MS == pytest.approx(0.30, abs=0.01)


def test_general_step_reaches_compute_bound_at_ridge():
    v7 = kc.DEVICES["v7x"]
    p = kc.param_counts(kc.MUSE_GLIMMER_30B)["active"]
    wb = 2 * p
    # bf16 weights: 2 FLOPs and 2 bytes per parameter per token, so the crossover batch is the ridge.
    b_cross = wb / v7.hbm_bw / (2 * p / v7.bf16_flops)
    assert b_cross == pytest.approx(kc.ridge(v7)) and b_cross == pytest.approx(312.6, abs=0.1)
    small = kc.decode_step_time_general(8, p, wb, 0, v7.bf16_flops, v7.hbm_bw)
    big = kc.decode_step_time_general(1024, p, wb, 0, v7.bf16_flops, v7.hbm_bw)
    assert small == pytest.approx(wb / v7.hbm_bw)
    assert big == pytest.approx(2 * 1024 * p / v7.bf16_flops)


def test_prefill_time_compute_bound():
    v7 = kc.DEVICES["v7x"]
    p = kc.param_counts(kc.MUSE_GLIMMER_30B)["active"]
    t = kc.prefill_time(4096, p, 2 * p, v7.bf16_flops, v7.hbm_bw)
    assert t == pytest.approx(2 * p * 4096 / v7.bf16_flops)       # 188 ms
    assert t * 1e3 == pytest.approx(188.3, abs=0.1)
    assert kc.prefill_time(1, p, 2 * p, v7.bf16_flops, v7.hbm_bw) == pytest.approx(2 * p / v7.hbm_bw)


def test_prefill_attention_flops():
    # 3 tokens, full causal: pairs 1 + 2 + 3 = 6; 4 * 6 * heads * dim * layers
    assert kc.prefill_attention_flops(3, 1, 1, 1) == 24
    # window 2 over 4 tokens: pairs 1 + 2 + 2 + 2 = 7
    assert kc.prefill_attention_flops(4, 1, 1, 1, window=2) == 28


def test_published_prefill_mfu():
    p = kc.param_counts(kc.MUSE_GLIMMER_30B)["active"]
    mfu = kc.PREFILL_TPS_CHIP * 2 * p / 2307e12
    assert mfu == pytest.approx(0.59, abs=0.005)


# ---- memory and sharding ----------------------------------------------------------------------- #

def test_max_batch():
    assert kc.max_batch(100, 1.0, 40, 10, 5) == 10
    assert kc.max_batch(100, 0.5, 60, 0, 5) == 0


def test_kv_heads_per_device():
    assert kc.kv_heads_per_device(8, 1) == 8
    assert kc.kv_heads_per_device(8, 8) == 1
    assert kc.kv_heads_per_device(2, 4) == 1          # replicated beyond K-way


def test_tp_allreduce_matches_chapter13():
    for tp in (2, 4, 8):
        v = 64 * 6656 * 2
        want = cost_model.collective_time("all_reduce", v, tp, 90e9, bidirectional=True, hop_latency=1e-6)
        assert kc.tp_allreduce_time(64, 6656, tp) == pytest.approx(want)
    assert kc.tp_allreduce_time(64, 6656, 1) == 0.0


def test_tp_decode_step_kv_replication():
    m, v7 = kc.MUSE_GLIMMER_30B, kc.DEVICES["v7x"]
    r2 = kc.tp_decode_step(m, v7, 2, 64, 4096)
    r4 = kc.tp_decode_step(m, v7, 4, 64, 4096)
    assert r2["kv_per_device"] == r4["kv_per_device"]                 # only 2 KV heads to split
    assert r4["weights_per_device"] * 2 == r2["weights_per_device"]
    assert r4["t_step"] < r2["t_step"]


def test_devices_match_chapter2():
    for name in ("v5e", "v6e", "v7x"):
        c = roofline.CHIPS[name]
        d = kc.DEVICES[name]
        assert d.bf16_flops == pytest.approx(c.bf16_flops_per_device)
        assert d.hbm_bw == pytest.approx(c.hbm_bw_per_device)


def test_all_checks_pass():
    assert all(ok for ok, _ in kc.checks())


# ---- CLI --------------------------------------------------------------------------------------- #

def test_cli_smoke():
    r = subprocess.run([sys.executable, str(DIR / "kv_cache.py"), "--cpu-smoke"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.rstrip().endswith("cpu-smoke: OK")


def test_cli_predict():
    r = subprocess.run([sys.executable, str(DIR / "kv_cache.py"), "--model", "muse-glimmer-30b",
                        "--batch", "1", "--context", "27", "--measured-tpot-ms", "23.58"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "predicted step 14.3" in r.stdout and "61%" in r.stdout

"""Tests for code/ch19_sglang/launch_profiles.py.

Hand checks:
* `python -m benchmark.tpu.launch_server --config recipe/configs/gpt_oss_20b/server.py --dry-run`
  in the sglang-torchtpu repository prints the 20 flags of the gpt-oss-20b-server profile in this
  order, port 30000, page 64, TP 8 with EP 8.
* Radix reuse is floored to a page (gpt_oss_20b/server.py: "the granularity a radix prefix match is
  floored to"): a 1,000-token match at page 64 reuses 15 x 64 = 960 tokens; a 3,300-token prompt
  then prefills 3,300 - 960 = 2,340.
* README: a single TPU7x host has 8 TensorCores, TP up to 8; 2 hosts run TP 16.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "code" / "ch19_sglang" / "launch_profiles.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lp = _load("ch19_launch_profiles_t", PATH)

DRY_RUN_GPT_OSS_20B = (
    "--device tpu --dtype bfloat16 --host 127.0.0.1 --port 30000 --grammar-backend none "
    "--attention-backend pallas_tpu_rpa_v3 --page-size 64 --max-running-requests 64 "
    "--chunked-prefill-size 4096 --max-prefill-tokens 4096 --context-length 9236 "
    "--torch-compile-max-bs 64 --enable-torch-compile --kv-cache-dtype fp8_e4m3 "
    "--model-path openai/gpt-oss-20b --served-model-name gpt-oss-20b --tp-size 8 --ep-size 8 "
    "--mem-fraction-static 0.6 --tpu-compile-tracer direct").split()


def test_every_profile_builds_without_warnings():
    for name in lp.PROFILES:
        launch = lp.build(name)
        assert launch.command()[:3] == ["python", "-m", "sglang.launch_server"]
        assert launch.warnings == [], name


def test_server_profile_matches_recipe_dry_run():
    assert lp.build("gpt-oss-20b-server").command()[3:] == DRY_RUN_GPT_OSS_20B


def test_prefix_cache_profile_matches_recipe_dry_run_tail():
    cmd = lp.build("gpt-oss-20b-prefix-cache-offload").command()
    tail = ("--tpu-compile-bs 1 2 4 8 --tpu-compile-tokens 512 1024 2048 --max-total-tokens 8192 "
            "--enable-hierarchical-cache --hicache-io-backend raiden --hicache-mem-layout "
            "page_first_fused --hicache-ratio 3.0 --hicache-write-policy write_through "
            "--enable-cache-report --reasoning-parser gpt-oss").split()
    assert cmd[-len(tail):] == tail


def test_recipe_renderer_follows_config_eval_rules():
    out = lp.server_args_to_cli({"enable_torch_compile": True, "quantization": None,
                                 "disable_radix_cache": False, "tpu_compile_bs": [1, 4, 8],
                                 "kv_events_config": {"a": 1}, "page_size": 64})
    assert out == ["--enable-torch-compile", "--tpu-compile-bs", "1", "4", "8",
                   "--kv-events-config", '{"a": 1}', "--page-size", "64"]


def test_cli_round_trip():
    argv = lp.build("qwen3.8-27b-mtp-gate").command()[3:]
    assert lp.server_args_to_cli({}) == []
    again = lp.cli_to_args(argv)
    flat = []
    for f, v in again:
        flat.append(f)
        if isinstance(v, list):
            flat.extend(v)
        elif v is not None:
            flat.append(v)
    assert flat == argv


@pytest.mark.parametrize("matched,page,reused", [(1000, 64, 960), (63, 64, 0), (64, 64, 64),
                                                 (2048, 64, 2048), (1000, 1, 1000)])
def test_radix_reuse_is_floored_to_a_page(matched, page, reused):
    assert lp.radix_reusable_tokens(matched, page) == reused


def test_prefill_after_hit():
    assert lp.prefill_tokens(3300, 1000, 64) == 2340
    assert lp.prefill_tokens(3300, 0, 64) == 3300
    with pytest.raises(ValueError):
        lp.prefill_tokens(100, 200, 64)


@pytest.mark.parametrize("name,kw,needle", [
    ("gpt-oss-20b-server", {"overrides": [("--enable-prefix-caching", None)]}, "not a flag"),
    ("gpt-oss-20b-server", {"overrides": [("--tp-size", 16)]}, "has 8"),
    ("gpt-oss-20b-server", {"overrides": [("--ep-size", 3)]}, "must divide"),
    ("gpt-oss-20b-server", {"overrides": [("--attention-backend", "CUSTOM")]}, "not a TPU backend"),
    ("gpt-oss-20b-server", {"overrides": [("--kv-cache-dtype", "fp8")]}, "--kv-cache-dtype"),
    ("gpt-oss-120b-seq-along-lane", {"overrides": [("--page-size", 128)]}, "page-size >= 256"),
    ("qwen3.8-27b-mtp-gate", {"overrides": [("--speculative-eagle-topk", 4)]}, "eagle-topk 1"),
    ("qwen3.8-27b-mtp-gate", {"overrides": [("--speculative-algorithm", "NGRAM")]}, "TPU launch lists"),
    ("qwen3.8-27b-mtp-gate", {"overrides": [("--speculative-algorithm", "DFLASH")]},
     "speculative-draft-model-path"),
    ("gpt-oss-120b-pd-prefill", {"overrides": [("--disaggregation-transfer-backend", "nixl")]},
     "raiden or tpu"),
    ("gpt-oss-20b-prefix-cache-offload", {"overrides": [("--hicache-mem-layout", False)]},
     "page_first_fused"),
    ("gpt-oss-20b-prefix-cache-offload", {"overrides": [("--enable-hierarchical-cache", False)]},
     "needs --enable-hierarchical-cache"),
    ("gpt-oss-20b-server", {"env": {"SGLANG_PLATFORM": "cuda"}}, "tpu or tpu_oot"),
    ("gpt-oss-20b-server", {"env": {"VLLM_XLA_CACHE_PATH": "/x"}}, "environment variable"),
    ("gpt-oss-20b-server", {"overrides": [("--attn-cp-size", 2)]}, "pallas_tpu_rpa_batched"),
    ("qwen3-30b-a3b-tp8", {"env": {"SGLANG_TPU_USE_BLOCK_MAJOR_KV": "1",
                                   "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1"}}, "pick one KV layout"),
])
def test_rejections(name, kw, needle):
    with pytest.raises(lp.ProfileError, match=None) as e:
        lp.build(name, **kw)
    assert needle in str(e.value)


def test_block_major_rules():
    with pytest.raises(lp.ProfileError, match="speculative"):
        lp.build("qwen3.8-27b-mtp-gate", env={"SGLANG_TPU_USE_BLOCK_MAJOR_KV": "1"})
    ok = lp.build("gpt-oss-120b-pd-decode", env={"SGLANG_TPU_USE_BLOCK_MAJOR_KV": "1"})
    assert ok.env["SGLANG_TPU_USE_BLOCK_MAJOR_KV"] == "1"


def test_warnings_are_advice_not_errors():
    w = lp.build("gpt-oss-20b-prefix-cache-offload", overrides=[("--disable-radix-cache", None)]).warnings
    assert any("nothing will be cached" in x for x in w)
    w = lp.build("gpt-oss-20b-prefix-cache-offload", overrides=[("--tpu-compile-tokens", [512, 1024])]).warnings
    assert any("chunk size" in x for x in w)
    w = lp.build("gpt-oss-20b-server", overrides=[("--dp-size", 2), ("--enable-dp-attention", None)]).warnings
    assert any("--attn-dp-size" in x for x in w)
    assert lp.build("gpt-oss-20b-server", overrides=[("--attn-dp-size", 2)]).warnings == []


def test_two_host_slice_allows_tp16():
    launch = lp.build("gpt-oss-20b-server", slice_name="v7x-16", overrides=[("--tp-size", 16)])
    assert launch.get("--tp-size") == 16


def test_cache_root_and_ci_env():
    launch = lp.build("gpt-oss-20b-server", cache_root="/mnt/c", check_recompilation=True)
    assert launch.env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == "/mnt/c/torch_tpu"
    assert launch.env["SGLANG_TPU_CHECK_RECOMPILATION"] == "1"
    assert "export SGLANG_TPU_CHECK_RECOMPILATION=1" in launch.shell()


def test_cli_profile_and_error_exit_codes():
    py = sys.executable
    out = subprocess.run([py, str(PATH), "--profile", "gpt-oss-20b-agentic"], capture_output=True,
                         text=True, check=True).stdout
    assert "--enable-cache-report" in out and "--enable-metrics" in out
    bad = subprocess.run([py, str(PATH), "--profile", "gpt-oss-20b-server", "--set=--tp-size=16"],
                         capture_output=True, text=True)
    assert bad.returncode == 1 and "has 8" in bad.stderr


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(PATH), "--cpu-smoke"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout

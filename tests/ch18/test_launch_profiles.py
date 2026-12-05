"""Tests for code/ch18_vllm/launch_profiles.py.

Hand checks:
* Token buckets (vLLM-TorchTPU's `_get_token_paddings`): --max-num-batched-tokens 1024 gives
  16, 32, 64, 128, 256, 512, 1024 (7 sizes); 8192 gives 10 sizes; a 300-token step runs at 512.
* Device count (parallelism guide): DP x TP x PP x PCP. DP=8, TP=1 is 8; TP=4, PP=2 is 8.
* KV per token (chapter 17): 2 x L x K x H x bytes. Muse Glimmer 30B shapes, L=52, K=2, H=128,
  bf16: 53,248 bytes.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "code" / "ch18_vllm" / "launch_profiles.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lp = _load("ch18_launch_profiles", PATH)
kc = _load("ch17_kv_cache_for_ch18", ROOT / "code" / "ch17_inference_math" / "kv_cache.py")


# ---- every documented recipe builds ------------------------------------------------------------ #

@pytest.mark.parametrize("name", sorted(lp.PROFILES))
def test_every_profile_validates(name):
    launch = lp.build(name)
    cmd = launch.command()
    assert cmd[:3] == ["vllm", "serve", lp.PROFILES[name].model]
    assert launch.parallel_devices() <= lp.SLICES[launch.slice].devices
    for flag in (a for a in cmd[3:] if a.startswith("--")):
        assert flag in lp.FLAGS


def test_quickstart_command_matches_the_docs():
    # getting_started/quickstart.md, Single-Chip (TP=1)
    cmd = lp.build("quickstart-tp1").command()
    assert cmd == ["vllm", "serve", "meta-llama/Llama-3.2-1B-Instruct", "--tensor-parallel-size", "1",
                   "--max-model-len", "4096", "--port", "8000"]


def test_v7x_moe_recipe_keeps_its_env_and_flags():
    launch = lp.build("v7x-8-qwen3.5-397b-dp8-ep")
    env = dict(launch.env)
    assert env == {"USE_MOE_SPARSE_CORE": "1", "ONEHOT_MOE_PERMUTE_THRESHOLD": "32768"}
    assert launch.arg("--max-num-batched-tokens") == "1024"
    assert launch.arg("--block-size") == "256"
    assert launch.has("--no-enable-prefix-caching")
    assert launch.parallel_devices() == 8
    assert json.loads(launch.arg("--limit-mm-per-prompt")) == {"image": 0, "video": 0}


def test_shell_output_quotes_json_and_exports_env():
    sh = lp.build("v7x-8-qwen3.5-397b-dp8-ep").to_shell()
    assert sh.startswith("export USE_MOE_SPARSE_CORE=1\n")
    assert "--limit-mm-per-prompt '{\"image\":0,\"video\":0}'" in sh
    assert "--enable-expert-parallel \\\n" in sh


# ---- buckets ----------------------------------------------------------------------------------- #

def test_token_buckets_double_from_16_and_end_at_the_budget():
    assert lp.token_buckets(1024) == [16, 32, 64, 128, 256, 512, 1024]
    assert len(lp.token_buckets(8192)) == 10
    assert lp.token_buckets(3000)[-2:] == [2048, 3000]          # last bucket is the budget itself
    assert lp.token_buckets(1024, extra=[96, 5000]) == [16, 32, 64, 96, 128, 256, 512, 1024]


def test_padding():
    b = lp.token_buckets(1024)
    assert lp.padded_len(b, 300) == 512
    assert lp.padded_len(b, 16) == 16
    assert lp.padding_fraction(b, 257) == pytest.approx(255 / 512)
    with pytest.raises(ValueError):
        lp.padded_len(b, 1025)


def test_compile_sizes_replace_the_ladder():
    launch = lp.build("quickstart-tp8-ep",
                      overrides=[("--compilation-config", '{"compile_sizes": [1, 8, 8192]}')])
    assert launch.compiled_token_sizes() == [1, 8, 8192]
    assert lp.build("v7x-8-qwen3-coder-30b-guard").compiled_token_sizes()[-1] == 8192
    assert lp.build("quickstart-tp1").compiled_token_sizes() == []


def test_budget_above_largest_compile_size_is_rejected():
    with pytest.raises(lp.ProfileError, match="largest compile_sizes"):
        lp.build("quickstart-tp8-ep", overrides=[("--compilation-config", '{"compile_sizes": [1, 8, 4096]}')])


# ---- rules from the sources ------------------------------------------------------------------- #

def test_device_count_is_dp_tp_pp_pcp():
    assert lp.build("pp-llama3.1-70b").parallel_devices() == 8
    with pytest.raises(lp.ProfileError, match="8 devices, v6e-4 has 4"):
        lp.build("v6e-8-llama3.3-70b", slice_name="v6e-4")
    with pytest.raises(lp.ProfileError, match="16 devices"):
        lp.build("quickstart-tp8-ep", overrides=[("--prefill-context-parallel-size", "2")])


def test_undocumented_flags_and_values_are_rejected():
    with pytest.raises(lp.ProfileError, match="not documented"):
        lp.build("quickstart-tp1", overrides=[("--enforce-eager", None)])
    with pytest.raises(lp.ProfileError, match="kv-cache-dtype"):
        lp.build("quickstart-tp1", overrides=[("--kv-cache-dtype", "int4")])
    with pytest.raises(lp.ProfileError, match="--quantization"):
        lp.build("quickstart-tp1", overrides=[("--quantization", "bitsandbytes")])
    with pytest.raises(lp.ProfileError, match="fraction"):
        lp.build("quickstart-tp1", overrides=[("--gpu-memory-utilization", "1.5")])
    with pytest.raises(lp.ProfileError, match="takes no value"):
        lp.build("quickstart-tp1", overrides=[("--async-scheduling", "yes")])
    with pytest.raises(lp.ProfileError, match="contradict"):
        lp.build("v7x-8-qwen3-coder-30b-guard", overrides=[("--enable-prefix-caching", None)])
    with pytest.raises(lp.ProfileError, match="environment variable"):
        lp.build("quickstart-tp1", env=[("SOME_UNKNOWN_VAR", "1")])


def test_speculative_config_rules():
    ok = lp.build("spec-ngram-llama3.1-8b")
    assert json.loads(ok.arg("--speculative-config"))["method"] == "ngram"
    with pytest.raises(lp.ProfileError, match="draft checkpoint"):
        lp.build("spec-eagle3-qwen3-32b",
                 overrides=[("--speculative-config", '{"method": "eagle3", "num_speculative_tokens": 3}')])
    with pytest.raises(lp.ProfileError, match="not one of"):
        lp.build("spec-ngram-llama3.1-8b",
                 overrides=[("--speculative-config", '{"method": "medusa", "num_speculative_tokens": 3}')])
    with pytest.raises(lp.ProfileError, match="up to 16"):
        lp.build("spec-ngram-llama3.1-8b", overrides=[("--speculative-config",
                 '{"method": "dflash", "model": "z-lab/Qwen3-8B-DFlash-b16", "num_speculative_tokens": 20}')])


def test_precompile_env_rules():
    launch = lp.build("v7x-8-qwen3-coder-30b-guard",
                      env=[("TPU_PARALLEL_PRECOMPILE", "1"), ("TPU_PRECOMPILE_PEER_REPLAY", "1")])
    assert dict(launch.env)["TPU_PRECOMPILE_PEER_REPLAY"] == "1"
    with pytest.raises(lp.ProfileError, match="TPU_PARALLEL_PRECOMPILE"):
        lp.build("v7x-8-qwen3-coder-30b-guard", env=[("TPU_PRECOMPILE_PEER_REPLAY", "1")])
    with pytest.raises(lp.ProfileError, match="compile cache"):
        lp.build("v7x-8-qwen3-coder-30b-guard", env=[("TPU_PARALLEL_PRECOMPILE", "1"),
                                                     ("TPU_PRECOMPILE_PEER_REPLAY", "1"),
                                                     ("VLLM_DISABLE_COMPILE_CACHE", "1")])


def test_cache_root_and_ci_mode():
    env = dict(lp.build("quickstart-tp1", cache_root="/mnt/c/", ci=True).env)
    assert env == {"VLLM_XLA_CACHE_PATH": "/mnt/c/xla", "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "/mnt/c/torch_tpu",
                   "VLLM_CACHE_ROOT": "/mnt/c/vllm", "VLLM_XLA_CHECK_RECOMPILATION": "1"}


def test_v6e_without_fp8_kv_warns():
    launch = lp.build("v6e-8-llama3.3-70b", overrides=[("--kv-cache-dtype", False)])
    assert not launch.has("--kv-cache-dtype")
    assert any("fp8" in w for w in launch.warnings)
    assert not any("fp8" in w for w in lp.build("v6e-8-llama3.3-70b").warnings)


def test_overrides_replace_remove_and_add():
    launch = lp.build("v6e-1-qwen3-8b", overrides=[("--max-num-batched-tokens", "4096"),
                                                   ("--async-scheduling", False),
                                                   ("--max-num-seqs", "32")])
    assert launch.arg("--max-num-batched-tokens") == "4096"
    assert not launch.has("--async-scheduling")
    assert launch.command()[-2:] == ["--max-num-seqs", "32"]


# ---- KV capacity ------------------------------------------------------------------------------- #

def test_kv_bytes_per_token_matches_chapter_17():
    assert lp.kv_bytes_per_token(52, 2, 128) == 53_248
    assert lp.kv_bytes_per_token(52, 2, 128) * 4096 == kc.kv_bytes(52, 2, 128, 4096, 1)
    assert lp.kv_bytes_per_token(40, 40, 128, 1) * 2 == kc.kv_bytes(40, 40, 128, 1, 1)


def test_kv_capacity():
    # 96 GB device, 0.92 reserved = 88.32 GB; 53.02 GB of weights leaves 35.30 GB.
    # One 16,384-token bf16 sequence with 53,248 B/token = 0.872 GB -> 40 sequences.
    per_tok = lp.kv_bytes_per_token(52, 2, 128)
    assert lp.kv_capacity(96, 0.92, 53.02, per_tok, 16384) == 40
    assert lp.kv_capacity(96, 0.92, 53.02, per_tok // 2, 16384) == 80          # fp8 KV doubles it
    assert lp.kv_capacity(32, 0.90, 30.0, per_tok, 16384) == 0                 # does not fit at all


# ---- benchmark command and CLI ----------------------------------------------------------------- #

def test_bench_command_is_the_guide_recipe():
    cmd = lp.bench_command("Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8", input_len=1024, output_len=8192,
                           num_prompts=320, max_concurrency=64)
    assert cmd[:3] == ["vllm", "bench", "serve"]
    for flag, val in (("--dataset-name", "random"), ("--random-range-ratio", "0.8"),
                      ("--request-rate", "inf"), ("--seed", "42"),
                      ("--result-filename", "isl1024_osl8192_c64.json")):
        assert cmd[cmd.index(flag) + 1] == val
    assert "--ignore-eos" in cmd and "--save-result" in cmd


def _run(*args):
    return subprocess.run([sys.executable, str(PATH), *args], capture_output=True, text=True, timeout=120)


def test_cpu_smoke_exits_zero():
    r = _run("--cpu-smoke")
    assert r.returncode == 0, r.stderr
    assert r.stdout.rstrip().endswith("cpu-smoke: OK")


def test_cli_profile_set_and_error():
    r = _run("--profile", "v6e-1-qwen3-8b", "--set=--max-num-seqs=32", "--set=!--async-scheduling")
    assert r.returncode == 0, r.stderr
    assert "--max-num-seqs 32" in r.stdout and "--async-scheduling" not in r.stdout
    r = _run("--profile", "v6e-1-qwen3-8b", "--set=--enforce-eager")
    assert r.returncode == 1 and "not documented" in r.stderr


def test_launch_without_vllm_refuses_cleanly(monkeypatch):
    monkeypatch.setattr(lp.shutil, "which", lambda _: None)
    assert lp.main(["--launch", "quickstart-tp1"]) == 2

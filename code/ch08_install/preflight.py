#!/usr/bin/env python3
"""Preflight checks for a fresh TorchTPU install, on one host or across a slice (chapter 8).

What it checks on a TPU VM (or inside a TorchTPU container on GKE):
  python        Python version: TorchTPU supports 3.11 and later; the VM guide installs 3.12
                (torch_tpu/README.md, torch_tpu/pyproject.toml, torch_tpu/docs/get_started_on_a_vm.md)
  torch         torch version: torch_tpu 0.2.x requires torch>=2.11, and the torch.accelerator
                device APIs need 2.11 or later (pyproject.toml, docs/api_reference.md)
  cpu_build     torch.version.cuda is None. Installing without
                `--extra-index-url https://download.pytorch.org/whl/cpu` pulls the CUDA build of
                torch (torch_tpu/README.md)
  torch_tpu     the torch_tpu distribution is installed (importlib.metadata)
  autoload      TORCH_DEVICE_BACKEND_AUTOLOAD is not "0" (docs/api_reference.md)
  vfio          /dev/vfio/ exists and is not empty: the accelerator devices are visible to the VM
                (vLLM-TorchTPU Cloud TPU Setup, "Verify TPU Devices":
                https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/getting_started/tpu_setup/)
  accelerator   torch.accelerator.is_available() and current_accelerator().type == "tpu"
  devices       torch.accelerator.device_count(); with --chips N it must equal
                N * torch.tpu.get_device_properties().devices_per_chip
  compute       the VM guide's smoke test: ones + randn on the TPU, .cpu(), finite checksum
  launch_env    (--launch-env) runs `python3 -m torch.tpu.distributed` and checks its output:
                topology, slice builder addresses, WORLD_SIZE, NODE_RANK (and NNODES, MASTER_ADDR
                on multi-host). Output format from torch_tpu/src/torch_tpu/_internal/distributed/
                distributed.py (_print_launch_env).

Each run ends with one summary line that starts with "PREFLIGHT ". Run the script on every worker of
a multi-host slice (gcloud compute tpus tpu-vm ssh ... --worker=all --output-directory=DIR writes one
DIR/<worker>.log per worker), then `--aggregate DIR` checks that the workers agree.

Only standard PyTorch APIs and TorchTPU APIs from torch_tpu/docs/api_reference.md are used.
Paths written torch_tpu/... (or docs/..., pyproject.toml) are files in the TorchTPU repository,
https://github.com/google-pytorch/torch_tpu.

Usage:
  python code/ch08_install/preflight.py --cpu-smoke         # anywhere: parses the fixtures in
                                                            # fixtures/ and shows the checks
  python code/ch08_install/preflight.py --chips 4           # TPU VM: run the checks on this host
  python code/ch08_install/preflight.py --chips 4 --launch-env --json report.json
  python code/ch08_install/preflight.py --aggregate DIR --expect-hosts 4
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"

MIN_PYTHON = (3, 11)           # torch_tpu/README.md, pyproject.toml requires-python >= 3.11
MIN_TORCH = (2, 11)            # pyproject.toml torch>=2.11.0; api_reference.md torch.accelerator APIs
SUMMARY_PREFIX = "PREFLIGHT "

# Devices per chip that TorchTPU exposes, where the documentation states it:
#   v6e: one TensorCore per chip, one device (https://llm-d.ai/docs/infrastructure/providers/gke/tpu)
#   v7x: two TensorCores per chip, one device each (TorchTPU docs/get_started_on_gke.md, same llm-d page)
# For other generations the script asks the chip (torch.tpu.get_device_properties().devices_per_chip).
KNOWN_DEVICES_PER_CHIP = {"v6e": 1, "v7x": 2}

# GCE machine types end in "-<chips>t" (ct6e-standard-4t, ct5p-hightpu-4t, tpu7x-standard-4t).
_MACHINE_RE = re.compile(r"^(?P<family>ct6e|ct5p|ct5lp|tpu7x)-[a-z]+-(?P<chips>\d+)t$")
# Cloud TPU accelerator types: v6e-N and v5litepod-N count chips; tpu7x-N, v5p-N and v4-N count
# TensorCores, two per chip (PROVISION_DATA in
# https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/mkdocs/javascripts/interactive.js).
_ACCEL_RE = re.compile(r"^(?P<family>v6e|v5litepod|tpu7x|v5p|v4)-(?P<n>\d+)$")
_CORE_COUNTED = {"tpu7x", "v5p", "v4"}


# ------------------------------------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------------------------------------

def chips_from_type(name: str) -> int:
    """Number of chips in a GCE machine type or a Cloud TPU accelerator type.

    >>> chips_from_type("ct6e-standard-4t"), chips_from_type("tpu7x-32"), chips_from_type("v6e-16")
    (4, 16, 16)
    """
    m = _MACHINE_RE.match(name)
    if m:
        return int(m.group("chips"))
    m = _ACCEL_RE.match(name)
    if m:
        n = int(m.group("n"))
        return n // 2 if m.group("family") in _CORE_COUNTED else n
    raise ValueError(f"unknown machine or accelerator type: {name!r}")


def parse_topology(value: str) -> tuple[int, ...]:
    """Parse a topology written as "2,2,1,2" (TORCH_TPU_TOPOLOGY in the GKE manifests and the
    launcher output) or "2x2x1" (GKE topology labels, and the api_reference.md example)."""
    parts = re.split(r"[,x]", value.strip().strip('"'))
    if not value.strip() or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"not a topology: {value!r}")
    return tuple(int(p) for p in parts)


def topology_size(value: str) -> int:
    return math.prod(parse_topology(value))


def _version_tuple(v: str | None) -> tuple[int, int] | None:
    if not v:
        return None
    m = re.match(r"(\d+)\.(\d+)", v)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# ------------------------------------------------------------------------------------------------
# Parsing the output of documented commands
# ------------------------------------------------------------------------------------------------

_SIMPLE_KEYS = {
    "primary": re.compile(r"^TPU Initialization complete\. Primary device: (\S+)$"),
    "cpu_tensor": re.compile(r"^cpu_tensor is on: (\S+)$"),
    "tpu_tensor": re.compile(r"^tpu_tensor is on: (\S+)$"),
    "direct_tpu_tensor": re.compile(r"^direct_tpu_tensor is on: (\S+)$"),
}


def parse_simple_pytorch(text: str) -> dict[str, str]:
    """Parse the output of examples/simple_pytorch/simple_pytorch.py (and the VM guide's cells)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        for key, rx in _SIMPLE_KEYS.items():
            m = rx.match(line)
            if m:
                out[key] = m.group(1)
    return out


def check_simple_pytorch(parsed: dict[str, str]) -> list[str]:
    """Failures for parsed simple_pytorch.py output. The README's expected output prints tpu:0 for
    the primary device; torch.device("tpu") may also print as plain "tpu", so both are accepted."""
    fails = [f"simple_pytorch: missing line for {k}" for k in _SIMPLE_KEYS if k not in parsed]
    if fails:
        return fails
    if parsed["cpu_tensor"] != "cpu":
        fails.append(f"simple_pytorch: cpu_tensor is on {parsed['cpu_tensor']!r}, expected 'cpu'")
    for key in ("primary", "tpu_tensor", "direct_tpu_tensor"):
        if not re.fullmatch(r"tpu(:\d+)?", parsed[key]):
            fails.append(f"simple_pytorch: {key} is {parsed[key]!r}, expected 'tpu' or 'tpu:N'")
    return fails


def parse_launch_env(text: str) -> dict[str, str]:
    """Parse `python3 -m torch.tpu.distributed`: shell assignments, one per line, some quoted."""
    env: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        m = re.match(r"^([A-Z_][A-Z0-9_]*)=(.*)$", line)
        if not m:
            continue
        value = m.group(2)
        try:
            value = shlex.split(value)[0] if value else ""
        except (ValueError, IndexError):
            pass
        env[m.group(1)] = value
    return env


def check_launch_env(env: dict[str, str]) -> tuple[list[str], list[str]]:
    """(failures, warnings) for parsed launcher output.

    The rules follow _print_launch_env and set_tpu_launch_env in distributed.py: WORLD_SIZE is the
    number of slice builder addresses (one per device); on multi-host those addresses are the worker
    hostnames in order, devices_per_host each, NNODES is the number of hosts, and MASTER_ADDR
    defaults to the first worker. NODE_RANK is always printed.
    """
    fails: list[str] = []
    warns: list[str] = []
    required = ["TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES", "WORLD_SIZE", "NODE_RANK"]
    missing = [k for k in required if k not in env]
    if missing:
        return [f"launch_env: missing {', '.join(missing)}"], warns

    addresses = [a for a in env["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",") if a]
    try:
        world = int(env["WORLD_SIZE"])
    except ValueError:
        return [f"launch_env: WORLD_SIZE is {env['WORLD_SIZE']!r}, not an integer"], warns
    if world < 1:
        fails.append(f"launch_env: WORLD_SIZE is {world}; no TPU devices were found")
    if addresses and len(addresses) != world:
        fails.append(f"launch_env: WORLD_SIZE={world} but {len(addresses)} slice builder addresses")

    try:
        size = topology_size(env["TORCH_TPU_TOPOLOGY"])
        if size != world:
            warns.append(f"launch_env: TORCH_TPU_TOPOLOGY {env['TORCH_TPU_TOPOLOGY']} covers {size} "
                         f"devices but WORLD_SIZE is {world}")
    except ValueError as e:
        fails.append(f"launch_env: {e}")

    hosts = list(dict.fromkeys(a.rsplit(":", 1)[0] for a in addresses))
    node_rank = int(env["NODE_RANK"]) if env["NODE_RANK"].isdigit() else None
    if node_rank is None:
        fails.append(f"launch_env: NODE_RANK is {env['NODE_RANK']!r}, not an integer")
    if "NNODES" in env:                                   # multi-host
        nnodes = int(env["NNODES"])
        if nnodes != len(hosts):
            fails.append(f"launch_env: NNODES={nnodes} but addresses name {len(hosts)} hosts")
        if node_rank is not None and not 0 <= node_rank < nnodes:
            fails.append(f"launch_env: NODE_RANK={node_rank} is outside 0..{nnodes - 1}")
        if world % nnodes:
            fails.append(f"launch_env: WORLD_SIZE={world} is not a multiple of NNODES={nnodes}")
        if "MASTER_ADDR" not in env or "MASTER_PORT" not in env:
            fails.append("launch_env: multi-host output without MASTER_ADDR and MASTER_PORT")
        elif hosts and env["MASTER_ADDR"] != hosts[0]:
            warns.append(f"launch_env: MASTER_ADDR={env['MASTER_ADDR']} is not the first worker "
                         f"({hosts[0]}); fine only if you pinned it on purpose")
    else:                                                 # single host
        if hosts and hosts != ["localhost"]:
            warns.append(f"launch_env: single-host output with non-local addresses {hosts}")
        if node_rank not in (None, 0):
            fails.append(f"launch_env: single-host NODE_RANK is {node_rank}, expected 0")
    return fails, warns


# ------------------------------------------------------------------------------------------------
# Collecting and validating a report on this host
# ------------------------------------------------------------------------------------------------

def collect_report(run_launch_env: bool = False) -> dict:
    """Run the checks on this host and return a JSON-serializable report. Never raises for a
    missing TPU or missing torch_tpu: those become report values that validate_report() rejects."""
    rep: dict = {
        "schema": 1,
        "host": socket.gethostname(),
        "python": ".".join(map(str, sys.version_info[:3])),
        "torch_tpu": _dist_version("torch_tpu"),
        "autoload": os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD"),
    }
    vfio = Path("/dev/vfio")
    rep["vfio_entries"] = sorted(p.name for p in vfio.iterdir()) if vfio.is_dir() else None

    try:
        import torch
    except ImportError:
        rep.update(torch=None, cuda=None, accelerator=None, device_count=0, device_name=None,
                   devices_per_chip=None, checksum=None)
        return rep
    rep["torch"] = torch.__version__
    rep["cuda"] = torch.version.cuda

    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    rep["accelerator"] = acc.type if acc is not None else None
    if rep["accelerator"] == "tpu":
        rep["device_count"] = torch.accelerator.device_count()
        props = torch.tpu.get_device_properties()               # Experimental API
        rep["device_name"] = props.name
        rep["devices_per_chip"] = props.devices_per_chip
        # The VM guide's smoke test (get_started_on_a_vm.md, sections 3 and 4).
        a = torch.ones((5, 5)).to("tpu")
        b = torch.randn((5, 5), device="tpu")
        rep["checksum"] = float((a + b).cpu().sum())
    else:
        rep.update(device_count=0, device_name=None, devices_per_chip=None, checksum=None)

    if run_launch_env:
        r = subprocess.run([sys.executable, "-m", "torch.tpu.distributed"],
                           capture_output=True, text=True, timeout=600)
        rep["launch_env"] = parse_launch_env(r.stdout) if r.returncode == 0 else {}
        rep["launch_env_error"] = None if r.returncode == 0 else r.stderr.strip()[-400:]
    return rep


def expected_devices(chips: int, devices_per_chip: int | None) -> int | None:
    return chips * devices_per_chip if devices_per_chip else None


def validate_report(rep: dict, chips: int | None = None) -> tuple[list[str], list[str]]:
    """(failures, warnings) for a report from collect_report() or loaded from JSON."""
    fails: list[str] = []
    warns: list[str] = []

    py = _version_tuple(rep.get("python"))
    if py is None or py < MIN_PYTHON:
        fails.append(f"python: {rep.get('python')} is older than 3.11 (create the venv with python3.12)")
    if rep.get("torch") is None:
        fails.append("torch: not installed")
    else:
        tv = _version_tuple(rep["torch"])
        if tv is None or tv < MIN_TORCH:
            fails.append(f"torch: {rep['torch']} is older than 2.11, which torch_tpu requires")
        if rep.get("cuda"):
            warns.append(f"cpu_build: torch was built for CUDA {rep['cuda']}; reinstall with "
                         "--extra-index-url https://download.pytorch.org/whl/cpu")
    if not rep.get("torch_tpu"):
        fails.append("torch_tpu: not installed (pip install torch_tpu ...)")
    if rep.get("autoload") == "0":
        fails.append("autoload: TORCH_DEVICE_BACKEND_AUTOLOAD=0 stops torch from loading TorchTPU")
    if not rep.get("vfio_entries"):
        fails.append("vfio: /dev/vfio is missing or empty; this VM has no TPU attached (or this is "
                     "not a TPU VM)")

    if rep.get("accelerator") != "tpu":
        fails.append(f"accelerator: current accelerator is {rep.get('accelerator')!r}, expected 'tpu'")
    count = rep.get("device_count") or 0
    if rep.get("accelerator") == "tpu" and count < 1:
        fails.append("devices: device_count is 0")
    if chips is not None and rep.get("accelerator") == "tpu":
        exp = expected_devices(chips, rep.get("devices_per_chip"))
        if exp is None:
            warns.append("devices: devices_per_chip unknown, cannot check the device count")
        elif count != exp:
            fails.append(f"devices: {count} devices, expected {exp} ({chips} chips x "
                         f"{rep['devices_per_chip']} per chip). Another process may hold some "
                         "devices, or TPU_VISIBLE_DEVICES limits them")
    cs = rep.get("checksum")
    if rep.get("accelerator") == "tpu" and (cs is None or not math.isfinite(cs)):
        fails.append(f"compute: checksum is {cs!r}, expected a finite number")

    if "launch_env" in rep:
        if not rep["launch_env"]:
            fails.append(f"launch_env: python3 -m torch.tpu.distributed failed: {rep.get('launch_env_error')}")
        else:
            f2, w2 = check_launch_env(rep["launch_env"])
            fails += f2
            warns += w2
    return fails, warns


# ------------------------------------------------------------------------------------------------
# One summary line per host, and aggregation across a slice
# ------------------------------------------------------------------------------------------------

def summary_line(rep: dict, status: str) -> str:
    fields = {
        "host": rep.get("host"), "python": rep.get("python"), "torch": rep.get("torch"),
        "torch_tpu": rep.get("torch_tpu"), "accelerator": rep.get("accelerator"),
        "devices": rep.get("device_count"), "name": rep.get("device_name"), "status": status,
    }
    return SUMMARY_PREFIX + " ".join(f"{k}={shlex.quote(str(v))}" for k, v in fields.items())


def parse_summary_line(line: str) -> dict[str, str] | None:
    line = line.strip()
    if not line.startswith(SUMMARY_PREFIX):
        return None
    out = {}
    for tok in shlex.split(line[len(SUMMARY_PREFIX):]):
        key, _, value = tok.partition("=")
        out[key] = value
    return out


def summaries_from_logs(directory: Path) -> dict[str, dict[str, str]]:
    """Read DIR/<worker>.log files (gcloud ... --worker=all --output-directory=DIR) and return the
    last PREFLIGHT line of each, keyed by worker id."""
    found: dict[str, dict[str, str]] = {}
    for log in sorted(Path(directory).glob("*.log")):
        parsed = None
        for line in log.read_text(errors="replace").splitlines():
            parsed = parse_summary_line(line) or parsed
        found[log.stem] = parsed if parsed is not None else {}
    return found


def aggregate(summaries: dict[str, dict[str, str]], expect_hosts: int | None = None) -> list[str]:
    """Failures for a set of per-worker summaries. Every worker must pass, the workers must agree on
    versions and device counts, and each must be a distinct host."""
    fails: list[str] = []
    if expect_hosts is not None and len(summaries) != expect_hosts:
        fails.append(f"slice: {len(summaries)} worker logs, expected {expect_hosts}")
    for worker, s in summaries.items():
        if not s:
            fails.append(f"worker {worker}: no PREFLIGHT line (did the script run there?)")
        elif s.get("status") != "PASS":
            fails.append(f"worker {worker}: status {s.get('status')} on host {s.get('host')}")
    present = [s for s in summaries.values() if s]
    for key in ("python", "torch", "torch_tpu", "devices", "name"):
        values = sorted({s.get(key, "") for s in present})
        if len(values) > 1:
            fails.append(f"slice: workers disagree on {key}: {', '.join(values)}")
    hosts = [s.get("host") for s in present]
    if len(set(hosts)) != len(hosts):
        fails.append("slice: two logs come from the same host")
    return fails


# ------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------

def _print_verdict(fails: list[str], warns: list[str]) -> None:
    for f in fails:
        print(f"  FAIL  {f}")
    for w in warns:
        print(f"  WARN  {w}")
    print("  verdict: " + ("FAIL" if fails else "PASS"))


def _cpu_smoke() -> int:
    ok = True
    print("Preflight CPU smoke: parses fixture outputs of documented commands; runs no TPU code.\n")

    print("This machine:")
    print(f"  python     {'.'.join(map(str, sys.version_info[:3]))}")
    torch_v = _dist_version("torch")
    print(f"  torch      {torch_v or 'not installed'}")
    print(f"  torch_tpu  {_dist_version('torch_tpu') or 'not installed (expected on a laptop)'}")

    print("\nChips and expected devices per documented type:")
    for name, gen in [("ct6e-standard-4t", "v6e"), ("ct6e-standard-8t", "v6e"),
                      ("tpu7x-standard-4t", "v7x"), ("v6e-16", "v6e"), ("tpu7x-32", "v7x")]:
        chips = chips_from_type(name)
        print(f"  {name:<18} {chips:>3} chips x {KNOWN_DEVICES_PER_CHIP[gen]} = "
              f"{expected_devices(chips, KNOWN_DEVICES_PER_CHIP[gen]):>3} devices")
    ok &= chips_from_type("ct6e-standard-4t") == 4 and chips_from_type("tpu7x-32") == 16

    print("\nfixtures/simple_pytorch_expected.txt (the example README's expected output):")
    parsed = parse_simple_pytorch((FIXTURES / "simple_pytorch_expected.txt").read_text())
    f = check_simple_pytorch(parsed)
    print(f"  parsed {parsed}")
    _print_verdict(f, [])
    ok &= not f

    cases = [("launch_env_singlehost_v7x.txt", True), ("launch_env_multihost_v7x_rank1.txt", True),
             ("launch_env_bad_world_size.txt", False)]
    for name, should_pass in cases:
        print(f"\nfixtures/{name} (python3 -m torch.tpu.distributed, hand-written):")
        env = parse_launch_env((FIXTURES / name).read_text())
        f, w = check_launch_env(env)
        shown = {k: (v if len(v) < 60 else v[:57] + "...") for k, v in env.items()}
        print(f"  parsed {shown}")
        _print_verdict(f, w)
        ok &= (not f) == should_pass

    print("\nfixtures/report_v6e_host.json (a hand-written TPU report) with --chips 4:")
    rep = json.loads((FIXTURES / "report_v6e_host.json").read_text())
    f, w = validate_report(rep, chips=4)
    _print_verdict(f, w)
    print("  " + summary_line(rep, "FAIL" if f else "PASS"))
    ok &= not f
    f8, _ = validate_report(rep, chips=8)
    print(f"  same report with --chips 8: {'rejected' if f8 else 'accepted'}")
    ok &= bool(f8)

    for name, should_pass in [("workers_ok", True), ("workers_bad", False)]:
        print(f"\nfixtures/{name}/ (per-worker logs from --worker=all, hand-written), --expect-hosts 4:")
        sums = summaries_from_logs(FIXTURES / name)
        f = aggregate(sums, expect_hosts=4)
        _print_verdict(f, [])
        ok &= (not f) == should_pass

    print("\ncpu-smoke: " + ("OK, every fixture parsed and classified as expected" if ok
                              else "UNEXPECTED RESULT"))
    return 0 if ok else 1


def _tpu_run(chips: int | None, launch_env: bool, json_path: str | None) -> int:
    rep = collect_report(run_launch_env=launch_env)
    for k, v in rep.items():
        if k == "launch_env":
            for kk, vv in v.items():
                print(f"  launch_env.{kk:<34} {vv if len(vv) < 80 else vv[:77] + '...'}")
        else:
            print(f"  {k:<16} {v}")
    fails, warns = validate_report(rep, chips=chips)
    _print_verdict(fails, warns)
    if rep.get("accelerator") != "tpu":
        print("  (no TPU here: run this on a TPU VM with TorchTPU installed, or use --cpu-smoke)")
    if json_path:
        Path(json_path).write_text(json.dumps(rep, indent=2) + "\n")
    print(summary_line(rep, "FAIL" if fails else "PASS"))
    return 1 if fails else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="parse the fixtures; no TPU needed")
    ap.add_argument("--chips", type=int, help="chips attached to this host (ct6e-standard-4t: 4)")
    ap.add_argument("--machine-type", help="derive --chips from a GCE machine type")
    ap.add_argument("--launch-env", action="store_true", help="also run python3 -m torch.tpu.distributed")
    ap.add_argument("--json", metavar="PATH", help="write the report to PATH")
    ap.add_argument("--aggregate", metavar="DIR", help="check DIR/<worker>.log files from all workers")
    ap.add_argument("--expect-hosts", type=int, help="with --aggregate: number of workers in the slice")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return _cpu_smoke()
    if args.aggregate:
        fails = aggregate(summaries_from_logs(Path(args.aggregate)), args.expect_hosts)
        _print_verdict(fails, [])
        return 1 if fails else 0
    chips = args.chips if args.chips is not None else (
        chips_from_type(args.machine_type) if args.machine_type else None)
    return _tpu_run(chips, args.launch_env, args.json)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The four core collectives, a 2D DeviceMesh and DTensor placements, run for real (chapter 13).

CPU (laptop, no TPU):

    python code/ch13_collectives/collectives_demo.py --cpu-smoke

spawns 4 local processes joined by the gloo backend and

1. runs all_gather_into_tensor, reduce_scatter_tensor, all_reduce and all_to_all_single on small
   tensors whose values name their origin, prints every rank's input and output, and checks each
   against the closed-form answer;
2. builds a 2D DeviceMesh ("dp", "tp") of shape (2, 2), prints the process groups each mesh
   dimension creates, and redistributes DTensors between Shard, Replicate and Partial placements
   inside CommDebugMode to show which collective each redistribution issues;
3. checks the ring cost model (cost_model.py) against the scaling book's worked AllGather example.

It ends with "cpu-smoke: OK" and exits 0, or names the failed check and exits 1.

TPU (one process per TPU device, launched with torchrun after exporting the launch environment,
as "TorchTPU distributed support" shows, https://torchtpu.readthedocs.io/en/0.2.0/distributed_support/):

    eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE code/ch13_collectives/collectives_demo.py --tp 2

initializes the "tpu_dist" backend, repeats the correctness check of step 1 on the TPU, builds a
topology-aware ("dp", "tp") DeviceMesh with torch.tpu.distributed.topology_aware_mesh, and times
each collective on the default process group (warm-up, back-to-back calls, one
torch.accelerator.synchronize) against the cost model. The time it prints is wall-clock on rank 0;
the collective's device time is in an XProf trace (chapter 10). Without TorchTPU and without
--cpu-smoke it exits 2.

APIs: torch.distributed collectives, DeviceMesh and DTensor are upstream PyTorch; "tpu_dist",
torch.tpu.distributed.topology_aware_mesh and DeviceMesh(..., preserve_rank_order=True) are from
"TorchTPU distributed support" (above); torch.accelerator.synchronize is the TPU mapping of
torch.cuda.synchronize in the "TorchTPU API Reference",
https://torchtpu.readthedocs.io/en/0.2.0/api_reference/.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_model  # noqa: E402

WORLD = 4  # ranks in the CPU smoke run


# ---------------------------------------------------------------------------------------------- #
# 1. The four collectives on tensors whose values say where they came from
# ---------------------------------------------------------------------------------------------- #

def collective_inputs(rank: int, world: int) -> dict[str, torch.Tensor]:
    """Per-rank inputs. Values encode origin: 10 * rank + position."""
    return {
        # each rank contributes one shard of one element: its rank
        "all_gather": torch.tensor([float(rank)]),
        # each rank holds a full-length unreduced vector: 10 * rank + j
        "reduce_scatter": torch.tensor([10.0 * rank + j for j in range(world)]),
        # each rank holds one value to be summed: rank + 1
        "all_reduce": torch.tensor([float(rank + 1)]),
        # chunk j of rank r is meant for rank j: 10 * r + j
        "all_to_all": torch.tensor([10.0 * rank + j for j in range(world)]),
    }


def expected_outputs(rank: int, world: int) -> dict[str, list[float]]:
    """Closed-form answers for collective_inputs."""
    return {
        "all_gather": [float(r) for r in range(world)],
        # sum over r of (10 r + rank) = 10 * world (world - 1) / 2 + world * rank
        "reduce_scatter": [10.0 * world * (world - 1) / 2 + world * rank],
        "all_reduce": [world * (world + 1) / 2],
        # rank receives chunk `rank` from every r: 10 r + rank
        "all_to_all": [10.0 * r + rank for r in range(world)],
    }


def run_collectives(rank: int, world: int, device: torch.device,
                    group=None) -> dict[str, tuple[list[float], list[float]]]:
    """Runs the four collectives once; returns {kind: (input, output)} as Python lists."""
    ins = {k: v.to(device) for k, v in collective_inputs(rank, world).items()}
    out: dict[str, tuple[list[float], list[float]]] = {}

    gathered = torch.empty(world, device=device)
    dist.all_gather_into_tensor(gathered, ins["all_gather"], group=group)
    out["all_gather"] = (ins["all_gather"].tolist(), gathered.tolist())

    scattered = torch.empty(1, device=device)
    dist.reduce_scatter_tensor(scattered, ins["reduce_scatter"], op=dist.ReduceOp.SUM, group=group)
    out["reduce_scatter"] = (ins["reduce_scatter"].tolist(), scattered.tolist())

    summed = ins["all_reduce"].clone()
    dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=group)
    out["all_reduce"] = (ins["all_reduce"].tolist(), summed.tolist())

    exchanged = torch.empty(world, device=device)
    dist.all_to_all_single(exchanged, ins["all_to_all"], group=group)
    out["all_to_all"] = (ins["all_to_all"].tolist(), exchanged.tolist())
    return out


def _fmt(xs: list[float]) -> str:
    return "[" + ", ".join(f"{x:g}" for x in xs) + "]"


def report_collectives(per_rank: list[dict[str, tuple[list[float], list[float]]]]) -> list[str]:
    """Prints a table per collective; returns failure messages."""
    world = len(per_rank)
    failures = []
    for kind in cost_model.KINDS:
        print(f"   {kind}")
        for r, res in enumerate(per_rank):
            got_in, got_out = res[kind]
            want = expected_outputs(r, world)[kind]
            ok = got_out == want
            print(f"      rank {r}: in {_fmt(got_in):<22} out {_fmt(got_out):<22} {'ok' if ok else 'WRONG'}")
            if not ok:
                failures.append(f"{kind} on rank {r}: got {got_out}, expected {want}")
    return failures


# ---------------------------------------------------------------------------------------------- #
# 2. A 2D DeviceMesh and DTensor placements
# ---------------------------------------------------------------------------------------------- #

# (name, source placement, target placement, collective(s) PyTorch issues for it)
REDISTRIBUTIONS = (
    ("Shard(0) -> Replicate()", "shard0", "replicate", {"all_gather_into_tensor"}),
    ("Replicate() -> Shard(0)", "replicate", "shard0", set()),  # a local slice, no communication
    ("Partial() -> Shard(0)", "partial", "shard0", {"reduce_scatter_tensor"}),
    ("Partial() -> Replicate()", "partial", "replicate", {"all_reduce"}),
    # gloo has no all-to-all for DTensor; PyTorch falls back to all-gather + chunk on CPU
    ("Shard(0) -> Shard(1)", "shard0", "shard1", {"all_to_all_single", "all_gather_into_tensor"}),
)


def mesh_and_placements(rank: int, world: int, device_type: str, mesh_tensor: torch.Tensor,
                        preserve_rank_order: bool = False) -> dict:
    """Builds a ("dp", "tp") DeviceMesh and redistributes DTensors along "tp"."""
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor
    from torch.distributed.tensor.debug import CommDebugMode

    kw = {"preserve_rank_order": True} if preserve_rank_order else {}
    mesh = DeviceMesh(device_type, mesh=mesh_tensor, mesh_dim_names=("dp", "tp"), **kw)
    tp = mesh["tp"]
    groups = {d: dist.get_process_group_ranks(mesh[d].get_group()) for d in ("dp", "tp")}

    full = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    tp_size = tp.size()
    placements = {"shard0": [Shard(0)], "shard1": [Shard(1)], "replicate": [Replicate()]}
    results = []
    for name, src, dst, allowed in REDISTRIBUTIONS:
        if src == "partial":
            # every rank holds a full-size partial sum: (tp coordinate + 1) * ones
            local = torch.ones(4, 4) * (tp.get_local_rank() + 1)
            t = DTensor.from_local(local.to(device_type), tp, [Partial()],
                                   shape=torch.Size([4, 4]), stride=(4, 1))
            want_full = torch.ones(4, 4) * (tp_size * (tp_size + 1) / 2)
        else:
            t = distribute_tensor(full.to(device_type), tp, placements[src])
            want_full = full
        with CommDebugMode() as comm:
            y = t.redistribute(tp, placements[dst])
            local_out = y.to_local()
        counts = {str(k).split(".")[-1]: v for k, v in comm.get_comm_counts().items()}
        value_ok = torch.equal(y.full_tensor().cpu(), want_full)
        results.append({
            "name": name, "in_shape": tuple(t.to_local().shape), "out_shape": tuple(local_out.shape),
            "counts": counts,
            "ok": value_ok and (set(counts) <= allowed if allowed else not counts)
                  and (bool(counts) or not allowed),
        })
    return {"mesh": mesh_tensor.tolist(), "groups": groups, "results": results}


def report_mesh(info: dict) -> list[str]:
    failures = []
    print(f"   mesh (dp, tp) = {info['mesh']}")
    for d, ranks in info["groups"].items():
        print(f"   rank 0's {d} group: ranks {ranks}")
    for r in info["results"]:
        counts = ", ".join(f"{k} x{v}" for k, v in r["counts"].items()) or "none"
        print(f"   {r['name']:<26} local {str(r['in_shape']):<8} -> {str(r['out_shape']):<8} "
              f"collectives: {counts:<28} {'ok' if r['ok'] else 'WRONG'}")
        if not r["ok"]:
            failures.append(f"redistribution {r['name']}: {r}")
    return failures


# ---------------------------------------------------------------------------------------------- #
# 3. Cost model check
# ---------------------------------------------------------------------------------------------- #

def check_cost_model() -> list[str]:
    """The scaling book's AllGather example ("Sharded Matrices and How to Multiply Them", Pop Quiz 2,
    https://jax-ml.github.io/scaling-book/sharding/): bf16[2048, 8192] gathered
    over a v5e axis of 4 chips that has no wraparound link, 45 GB/s per link one way. The book's
    estimate is 3 hops x 8.4 MB / 4.5e10 = 560 us."""
    v = 2048 * 8192 * 2
    t = cost_model.collective_time("all_gather", v, 4, 45e9, bidirectional=False)
    print(f"   all_gather of bf16[2048, 8192] over 4 v5e chips, no wraparound: {t * 1e6:.0f} us "
          f"(scaling book: about 560 us)")
    fails = [] if abs(t * 1e6 - 560) / 560 < 0.02 else [f"cost model gave {t * 1e6:.0f} us"]
    with_wrap = cost_model.collective_time("all_gather", v, 4, 45e9)
    print(f"   the same with a wraparound link (both directions): {with_wrap * 1e6:.0f} us")
    return fails


# ---------------------------------------------------------------------------------------------- #
# CPU smoke: 4 gloo processes
# ---------------------------------------------------------------------------------------------- #

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _cpu_worker(rank: int, world: int, port: int, out_dir: str) -> None:
    import logging
    import pickle

    logging.getLogger("torch").setLevel(logging.ERROR)  # quiet the gloo all-to-all fallback note
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        device = torch.device("cpu")
        res = run_collectives(rank, world, device)
        mesh = mesh_and_placements(rank, world, "cpu", torch.arange(world).reshape(2, world // 2))
        gathered: list = [None] * world
        dist.all_gather_object(gathered, {"collectives": res, "mesh": mesh})
        if rank == 0:
            Path(out_dir, "results.pkl").write_bytes(pickle.dumps(gathered))
    finally:
        dist.destroy_process_group()


def cpu_smoke() -> int:
    import pickle
    import tempfile

    import torch.multiprocessing as mp

    print(f"== 1. four collectives, {WORLD} CPU processes, gloo backend")
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_cpu_worker, args=(WORLD, _free_port(), tmp), nprocs=WORLD, join=True)
        per_rank = pickle.loads(Path(tmp, "results.pkl").read_bytes())
    failures = report_collectives([p["collectives"] for p in per_rank])

    print("\n== 2. DeviceMesh(\"cpu\", [[0, 1], [2, 3]], mesh_dim_names=(\"dp\", \"tp\")), "
          "DTensor redistributions along tp")
    failures += report_mesh(per_rank[0]["mesh"])
    print("   note: on CPU, PyTorch emulates the all-to-all redistribution with all-gather + chunk")

    print("\n== 3. ring cost model")
    failures += check_cost_model()

    if failures:
        print("\ncpu-smoke: FAILED")
        for f in failures:
            print(f"   {f}")
        return 1
    print("\ncpu-smoke: OK")
    return 0


# ---------------------------------------------------------------------------------------------- #
# TPU path: one process per device under torchrun
# ---------------------------------------------------------------------------------------------- #

def _tpu_present() -> bool:
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "tpu")


def time_collective(kind: str, numel: int, world: int, device: torch.device, iters: int,
                    dtype: torch.dtype = torch.bfloat16) -> tuple[float, int]:
    """Mean wall time per call (s) and the buffer size passed to cost_model, in bytes."""
    elt = torch.tensor([], dtype=dtype).element_size()
    big = torch.ones(numel, dtype=dtype, device=device)
    small = torch.ones(numel // world, dtype=dtype, device=device)

    def once():
        if kind == "all_gather":
            dist.all_gather_into_tensor(big, small)
        elif kind == "reduce_scatter":
            dist.reduce_scatter_tensor(small, big)
        elif kind == "all_reduce":
            dist.all_reduce(big)
        else:
            dist.all_to_all_single(big.clone(), big)

    for _ in range(3):
        once()
    torch.accelerator.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        once()
    torch.accelerator.synchronize()
    return (time.perf_counter() - t0) / iters, numel * elt


def tpu_main(args: argparse.Namespace) -> int:
    if not _tpu_present():
        print("No TorchTPU installation found. Run with --cpu-smoke on a laptop, or on a TPU VM "
              "under torchrun after exporting the launch environment (see the module docstring).")
        return 2
    dist.init_process_group(backend="tpu_dist")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("tpu")
    say = print if rank == 0 else (lambda *a, **k: None)
    try:
        say(f"== 1. four collectives on {world} TPU ranks, backend {dist.get_backend()}")
        res = run_collectives(rank, world, device)
        gathered: list = [None] * world
        dist.all_gather_object(gathered, res)
        failures = report_collectives(gathered) if rank == 0 else []

        if world % args.tp == 0:
            dp = world // args.tp
            say(f"\n== 2. topology-aware mesh, mesh_shape=(dp={dp}, tp={args.tp})")
            rank_tensor = torch.tpu.distributed.topology_aware_mesh(mesh_shape=(dp, args.tp))
            info = mesh_and_placements(rank, world, "tpu", rank_tensor, preserve_rank_order=True)
            if rank == 0:
                failures += report_mesh(info)

        say(f"\n== 3. timing on the default process group ({world} ranks), "
            f"{args.mib} MiB bf16 buffers, {args.iters} calls each")
        say(f"   model: ring of {world}, {args.link_gbps:g} GB/s per link one way, "
            f"{'one direction' if args.one_way else 'bidirectional'}, 1 us per hop")
        numel = args.mib * 2**20 // 2
        numel -= numel % world
        for kind in cost_model.KINDS:
            t, nbytes = time_collective(kind, numel, world, device, args.iters)
            model = cost_model.collective_time(kind, nbytes, world, args.link_gbps * 1e9,
                                               bidirectional=not args.one_way,
                                               hop_latency=cost_model.HOP_LATENCY_S)
            say(f"   {kind:<15} measured {t * 1e3:8.3f} ms   model {model * 1e3:8.3f} ms   "
                f"model / measured {model / t:5.2f}")
        say("   A ratio well below 1 means the collective ran slower than the ring model: check "
            "the rank order, the link count, and whether the ring crossed DCN.")
        if failures:
            say("\nFAILED: " + "; ".join(failures))
            return 1
        return 0
    finally:
        dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="4 gloo processes on the CPU")
    ap.add_argument("--tp", type=int, default=2, help="TPU path: size of the tp mesh dimension")
    ap.add_argument("--mib", type=int, default=256, help="TPU path: buffer size per rank in MiB")
    ap.add_argument("--iters", type=int, default=10, help="TPU path: timed calls per collective")
    ap.add_argument("--link-gbps", type=float, default=90.0,
                    help="TPU path: one-way GB/s per ICI link for the model (chapter 1)")
    ap.add_argument("--one-way", action="store_true",
                    help="TPU path: model the ring without a wraparound link")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    return tpu_main(args)


if __name__ == "__main__":
    raise SystemExit(main())

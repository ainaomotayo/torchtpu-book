#!/usr/bin/env python3
"""SimpleFSDP-style sharding with loss parity, collective counts and a whole-step trace (chapter 14).

CPU (laptop, no TPU):

    python code/ch14_fsdp/simple_fsdp_demo.py --cpu-smoke

1. trains a three-layer MLP built from ``ShardedLinear`` for a few AdamW steps in one process
   (the reference), and checks that this reference matches the same MLP built from ``nn.Linear``;
2. trains the same model with its weights sharded over 2 and then 4 local processes joined by the
   gloo backend, each rank feeding its own slice of the global batch, and checks that every step's
   global loss and the final weights match the reference; it prints how many all-gathers and
   reduce-scatters one step issued and how many bytes of parameters, gradients and AdamW state
   each rank held, against ``fsdp_memory.memory_per_chip``;
3. traces forward, loss, backward and a functional AdamW update into one FX graph with ``make_fx``
   (the idea behind TorchTitan's Graph Trainer with ``optimizer_compile="in_graph"``) and checks
   three traced steps against eager ``torch.optim.AdamW``.

It ends with "cpu-smoke: OK" and exits 0, or names the failed check and exits 1.

TPU (one process per TPU device; export the launch environment first, as "TorchTPU distributed
support" shows, https://torchtpu.readthedocs.io/en/0.2.0/distributed_support/):

    eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
    torchrun --nproc_per_node=$WORLD_SIZE code/ch14_fsdp/simple_fsdp_demo.py --tpu

initializes ``backend="tpu_dist"``, trains the sharded model on TPU devices and compares each
step's loss on rank 0 with a single-process CPU reference computed in the same process. Without
TorchTPU and without --cpu-smoke it exits 2.

Where the pieces come from:
* ``_GatherReduce`` and ``ShardedLinear`` are based on ``_GatherInParamDtypeReduceInReduceDtype``
  and ``SimpleFSDPLinear`` in the author's sample code (Apache 2.0; see NOTICE),
  https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py.
  They follow SimpleFSDP's contract (``ReplicateComputation`` in TorchTPU's examples/fsdp/simple_fsdp.py,
  https://github.com/google-pytorch/torch_tpu/blob/main/examples/fsdp/): reading the weight
  all-gathers it in ``param_dtype``, the backward of that read reduce-scatters the gradient in
  ``reduce_dtype`` with a SUM, so the loss is scaled by ``1 / world_size``, as TorchTPU's FSDPv2 to
  SimpleFSDP tutorial does.
* Per-layer ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` frees the gathered
  weight after forward and gathers it again in backward ("FSDP best practices", item 2,
  https://torchtpu.readthedocs.io/en/0.2.0/case_studies_fsdp/), which is why a step issues two
  all-gathers per layer.
* ``functional_adamw`` and the whole-step trace are based on ``functional_adamw`` and
  ``CpuWholeStepTrainer`` in the same sample; on a TPU the traced graph would go to
  ``torch.compile(backend="tpu")`` (TorchTitan: experiments/tpu/compiled_optimizers/functional.py).
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F
from torch import nn
from torch.utils import checkpoint as checkpoint_utils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fsdp_memory  # noqa: E402

DIMS = (16, 32, 32, 8)    # in -> hidden -> hidden -> out; every out dim divides by 2 and 4
GLOBAL_BATCH = 8          # rows per step, split evenly over ranks
STEPS = 5
LR, BETAS, WD = 1e-2, (0.9, 0.95), 0.1
SEED = 0
FP32_ATOL = 1e-5          # sharded vs single process in fp32: only the summation order differs

# Collective calls counted by _GatherReduce in this process (multi-rank runs only).
COUNTS = {"all_gather": 0, "reduce_scatter": 0}


# --------------------------------------------------------------------------------------------- #
# 1. The SimpleFSDP contract in one autograd.Function
# --------------------------------------------------------------------------------------------- #

class _GatherReduce(torch.autograd.Function):
    """All-gather the shard in ``param_dtype``; reduce-scatter the gradient (SUM) in ``reduce_dtype``."""

    @staticmethod
    def forward(shard, group, world_size, param_dtype, reduce_dtype):
        w = shard.to(param_dtype)
        if world_size > 1:
            COUNTS["all_gather"] += 1
            w = funcol.wait_tensor(funcol.all_gather_single(w, gather_dim=0, group=group))
        return w

    @staticmethod
    def setup_context(ctx, inputs, output):
        shard, group, world_size, _param_dtype, reduce_dtype = inputs
        ctx.group, ctx.world_size = group, world_size
        ctx.reduce_dtype, ctx.shard_dtype = reduce_dtype, shard.dtype

    @staticmethod
    def backward(ctx, grad_full):
        g = grad_full.to(ctx.reduce_dtype)
        if ctx.world_size > 1:
            COUNTS["reduce_scatter"] += 1
            g = funcol.wait_tensor(funcol.reduce_scatter_single(g, "sum", scatter_dim=0, group=ctx.group))
        return g.to(ctx.shard_dtype), None, None, None, None


class ShardedLinear(nn.Module):
    """``nn.Linear`` (no bias) whose only parameter is a ``1 / world_size`` row shard of the weight."""

    def __init__(self, full_weight: torch.Tensor, *, group=None, param_dtype=torch.float32,
                 reduce_dtype=torch.float32, master_dtype=torch.float32, checkpoint: bool = True):
        super().__init__()
        self.group = group
        self.world_size = dist.get_world_size(group) if group is not None else 1
        rank = dist.get_rank(group) if group is not None else 0
        out_features = full_weight.shape[0]
        if out_features % self.world_size:
            raise ValueError(f"out_features={out_features} must divide by the FSDP degree {self.world_size} "
                             "(TorchTPU FSDP best practices, item 3)")
        self.param_dtype, self.reduce_dtype, self.checkpoint = param_dtype, reduce_dtype, checkpoint
        shard = full_weight.detach().chunk(self.world_size, dim=0)[rank]
        self.weight_shard = nn.Parameter(shard.clone().to(master_dtype))

    def unsharded_weight(self) -> torch.Tensor:
        return _GatherReduce.apply(self.weight_shard, self.group, self.world_size,
                                   self.param_dtype, self.reduce_dtype)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(self.param_dtype), self.unsharded_weight())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.checkpoint and torch.is_grad_enabled():
            return checkpoint_utils.checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


class MLP(nn.Module):
    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.silu(x)
        return x


def full_weights(seed: int = SEED) -> list[torch.Tensor]:
    """The unsharded weights every run starts from (one seed, then each rank takes its rows)."""
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(o, i, generator=g) / i**0.5 for i, o in zip(DIMS[:-1], DIMS[1:])]


def batch(step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The global batch of one step, identical in every process."""
    g = torch.Generator().manual_seed(1000 + step)
    return torch.randn(GLOBAL_BATCH, DIMS[0], generator=g), torch.randn(GLOBAL_BATCH, DIMS[-1], generator=g)


def build_sharded(group=None, *, param_dtype=torch.float32, checkpoint=True, device="cpu") -> MLP:
    return MLP([ShardedLinear(w, group=group, param_dtype=param_dtype, checkpoint=checkpoint)
                for w in full_weights()]).to(device)


def build_dense() -> MLP:
    layers = []
    for w in full_weights():
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
        with torch.no_grad():
            lin.weight.copy_(w)
        layers.append(lin)
    return MLP(layers)


# --------------------------------------------------------------------------------------------- #
# 2. One training loop for every case
# --------------------------------------------------------------------------------------------- #

def state_bytes(model: nn.Module, opt: torch.optim.Optimizer) -> int:
    """Bytes of parameters, gradients and optimizer moments this rank holds (the step counters excluded)."""
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
        if p.grad is not None:
            total += p.grad.numel() * p.grad.element_size()
        for k, v in opt.state[p].items():
            if k != "step" and torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total


def train(model: MLP, *, rank: int = 0, world: int = 1, group=None, steps: int = STEPS,
          device: str | torch.device = "cpu") -> dict:
    """AdamW steps on this rank's slice of each global batch; returns global losses and final weights."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WD, foreach=False)
    per = GLOBAL_BATCH // world
    losses, counts = [], []
    for step in range(steps):
        x, y = batch(step)
        x, y = x[rank * per:(rank + 1) * per].to(device), y[rank * per:(rank + 1) * per].to(device)
        before = dict(COUNTS)
        opt.zero_grad(set_to_none=True)
        local = F.mse_loss(model(x).float(), y)     # mean over this rank's rows
        (local / world).backward()                  # SUM reduce-scatter -> gradient of the global mean
        opt.step()
        counts.append({k: COUNTS[k] - before[k] for k in COUNTS})
        logged = local.detach().clone()
        if world > 1:                               # for logging only, off the training path
            dist.all_reduce(logged, op=dist.ReduceOp.SUM, group=group)
        losses.append(float(logged.cpu()) / world)
    return {
        "losses": losses,
        "counts": counts,
        "shards": [m.weight_shard.detach().cpu() if isinstance(m, ShardedLinear) else m.weight.detach().cpu()
                   for m in model.layers],
        "state_bytes": state_bytes(model, opt),
        "params_here": sum(p.numel() for p in model.parameters()),
    }


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, out_dir: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        group = dist.group.WORLD
        torch.save(train(build_sharded(group), rank=rank, world=world, group=group),
                   os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        dist.destroy_process_group()


def run_sharded_cpu(world: int) -> list[dict]:
    """Spawn ``world`` gloo processes, train, and return every rank's result."""
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(world, _free_port(), tmp), nprocs=world, join=True)
        return [torch.load(os.path.join(tmp, f"rank{r}.pt")) for r in range(world)]


# --------------------------------------------------------------------------------------------- #
# 3. Whole-step capture: forward + loss + backward + AdamW in one traced graph
# --------------------------------------------------------------------------------------------- #

def functional_adamw(params, grads, exp_avg, exp_avg_sq, step, *, lr=LR, beta1=BETAS[0], beta2=BETAS[1],
                     eps=1e-8, weight_decay=WD):
    """Out-of-place AdamW, numerically torch.optim.AdamW (non-fused). Out-of-place is what lets a
    tracer put the update in the same graph as the backward pass."""
    step = step + 1
    bc1 = 1 - beta1**step
    sqrt_bc2 = torch.sqrt(1 - beta2**step)
    new_p, new_m, new_v = {}, {}, {}
    for k, p in params.items():
        g = grads[k]
        m = exp_avg[k] * beta1 + g * (1 - beta1)
        v = exp_avg_sq[k] * beta2 + g * g * (1 - beta2)
        new_p[k] = p * (1 - lr * weight_decay) - (lr / bc1) * m / (v.sqrt() / sqrt_bc2 + eps)
        new_m[k], new_v[k] = m, v
    return new_p, new_m, new_v, step


def whole_step_check(steps: int = 3) -> dict:
    """Trace one whole training step with make_fx, run it ``steps`` times, compare with eager AdamW."""
    from torch.fx.experimental.proxy_tensor import make_fx

    model = build_sharded(checkpoint=False)   # one process: the collectives are skipped

    def whole_step(params, exp_avg, exp_avg_sq, step, x, y):
        def loss_of(p):
            return F.mse_loss(torch.func.functional_call(model, p, (x,)), y)
        grads, loss = torch.func.grad_and_value(loss_of)(params)
        return (loss, *functional_adamw(params, grads, exp_avg, exp_avg_sq, step))

    params = {k: v.detach().clone() for k, v in model.named_parameters()}
    m = {k: torch.zeros_like(v) for k, v in params.items()}
    v = {k: torch.zeros_like(t) for k, t in params.items()}
    step = torch.zeros(())
    x0, y0 = batch(0)
    graph = make_fx(whole_step)(params, m, v, step, x0, y0)
    nodes = [str(n.target) for n in graph.graph.nodes if n.op == "call_function"]

    eager = build_sharded(checkpoint=False)
    opt = torch.optim.AdamW(eager.parameters(), lr=LR, betas=BETAS, weight_decay=WD, foreach=False)
    traced_losses, eager_losses = [], []
    for s in range(steps):
        x, y = batch(s)
        loss, params, m, v, step = graph(params, m, v, step, x, y)
        traced_losses.append(float(loss))
        opt.zero_grad()
        e = F.mse_loss(eager(x), y)
        e.backward()
        opt.step()
        eager_losses.append(float(e.detach()))
    max_w = max((params[k] - p).abs().max().item() for k, p in eager.named_parameters())
    return {
        "nodes": len(nodes),
        "mm": sum(("mm" in n) or ("linear" in n) for n in nodes),
        "sqrt": sum(n.startswith("aten.sqrt") for n in nodes),
        "n_params": len(params),
        "traced_losses": traced_losses,
        "eager_losses": eager_losses,
        "max_weight_diff": max_w,
    }


# --------------------------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------------------------- #

def _fmt(xs) -> str:
    return " ".join(f"{x:.6f}" for x in xs)


def cpu_smoke() -> int:
    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        print(f"   {'ok' if cond else 'FAILED'}: {what}")
        ok &= bool(cond)

    print("== 1. single-process reference (world 1, collectives skipped)")
    ref = train(build_sharded())
    dense = train(build_dense())
    print(f"   losses  {_fmt(ref['losses'])}")
    check(max(abs(a - b) for a, b in zip(ref["losses"], dense["losses"])) < 1e-6,
          "ShardedLinear at world 1 trains exactly like nn.Linear")
    n_params = ref["params_here"]
    print(f"   {n_params} parameters, {ref['state_bytes']} bytes of params + grads + AdamW moments")

    for world in (2, 4):
        print(f"== 2. SimpleFSDP-style sharding over {world} gloo processes, {GLOBAL_BATCH // world} rows per rank")
        res = run_sharded_cpu(world)
        r0 = res[0]
        diff = max(abs(a - b) for a, b in zip(r0["losses"], ref["losses"]))
        print(f"   losses  {_fmt(r0['losses'])}   max |diff| vs reference {diff:.1e}")
        check(diff < FP32_ATOL, f"every step's global loss matches the reference within {FP32_ATOL:g}")
        wdiff = max((torch.cat([r["shards"][i] for r in res]) - ref["shards"][i]).abs().max().item()
                    for i in range(len(DIMS) - 1))
        check(wdiff < FP32_ATOL, f"gathered final weights match the reference (max |diff| {wdiff:.1e})")
        c = r0["counts"][-1]
        layers = len(DIMS) - 1
        print(f"   one step issued {c['all_gather']} all-gathers and {c['reduce_scatter']} reduce-scatters "
              f"for {layers} layers (checkpointed: gathered again in backward)")
        check(c["all_gather"] == 2 * layers and c["reduce_scatter"] == layers,
              "2 all-gathers and 1 reduce-scatter per layer per step")
        model_bytes = fsdp_memory.memory_per_chip(n_params, world, 4, 4, 8)
        print(f"   rank 0 holds {r0['params_here']} parameters and {r0['state_bytes']} bytes of state; "
              f"memory_per_chip({n_params}, {world}, 4, 4, 8) = {model_bytes:.0f}")
        check(r0["state_bytes"] == model_bytes and r0["state_bytes"] * world == ref["state_bytes"],
              f"each rank holds 1/{world} of the parameters, gradients and optimizer state")

    print("== 3. whole-step trace: forward + loss + backward + functional AdamW in one FX graph")
    ws = whole_step_check()
    print(f"   graph: {ws['nodes']} call_function nodes, {ws['mm']} matmul-like, {ws['sqrt']} aten.sqrt "
          f"({ws['n_params']} parameter tensors + 1 bias correction)")
    print(f"   traced  {_fmt(ws['traced_losses'])}")
    print(f"   eager   {_fmt(ws['eager_losses'])}")
    check(max(abs(a - b) for a, b in zip(ws["traced_losses"], ws["eager_losses"])) < 1e-6
          and ws["max_weight_diff"] < 1e-6, "three traced steps match eager torch.optim.AdamW")
    check(ws["sqrt"] == ws["n_params"] + 1, "the optimizer update is inside the traced graph")

    if ok:
        print("cpu-smoke: OK")
        return 0
    print("cpu-smoke: FAILED")
    return 1


def _tpu_present() -> bool:
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        return False
    return True


def tpu_main(steps: int) -> int:
    """Under torchrun with the TorchTPU launch environment exported."""
    dist.init_process_group(backend="tpu_dist")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("tpu")
    try:
        if 32 % world or GLOBAL_BATCH % world:
            print(f"world size {world} does not divide the toy dims; use 2, 4 or 8 devices")
            return 1
        out = train(build_sharded(dist.group.WORLD, device=device), rank=rank, world=world,
                    group=dist.group.WORLD, steps=steps, device=device)
        if rank == 0:
            ref = train(build_sharded(), steps=steps)
            diff = max(abs(a - b) for a, b in zip(out["losses"], ref["losses"]))
            print(f"tpu   losses {_fmt(out['losses'])}")
            print(f"cpu   losses {_fmt(ref['losses'])}")
            print(f"max |diff| {diff:.2e} (chapter 6 tolerances apply: the TPU's fp32 matmuls may use "
                  "bf16 passes)")
    finally:
        dist.destroy_process_group()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run on CPU with gloo processes")
    ap.add_argument("--tpu", action="store_true", help="run under torchrun on TPU devices")
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    if args.tpu and _tpu_present():
        return tpu_main(args.steps)
    print("TorchTPU is not installed: run with --cpu-smoke, or on a TPU VM with --tpu under torchrun.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

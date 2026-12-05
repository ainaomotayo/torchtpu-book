#!/usr/bin/env python3
"""Bucketing, padding waste, static KV caches and recompile counting (chapter 7).

What the TPU does (from the TorchTPU documentation, not from this script):
  * XLA compiles for static shapes. Under torch.compile(..., dynamic=False), Dynamo guards on exact
    sizes, so a KV cache that grows by one token per step recompiles on every step.
  * Bounded dynamism: with torch.compile(..., dynamic=None) (Dynamo marks a dimension dynamic after
    it first changes) or torch._dynamo.mark_dynamic(t, dim, min=..., max=...), TorchTPU splits the
    dimension's range into buckets aligned to bucket_size (default 128) up to num_dynamic_buckets
    (default 1, maximum 8), compiles one executable per bucket upper bound U, and at run time pads
    to U with identity values. Dynamo recompiles only when the size leaves the overall range.
  * torch.compile(..., dynamic=True) raises NotImplementedError on the TPU backend. When a TPU
    backend is selected and `dynamic` is not passed, TorchTPU sets dynamic=False, so pass
    dynamic=None explicitly to opt in to bounded dynamism.
  * The docs' decode loop (torch.cat on dim 2, seq_len 16 -> 26): dynamic=False costs about 38 to
    50 ms per step, every step; dynamic=None compiles on steps 1, 2 and 3 and then runs at about
    0.4 ms per step.

  Sources (https://github.com/google-pytorch/torch_tpu):
    docs/dynamic_shapes.md, "Dynamic shapes" (primary)
    docs/case_studies_muse_glimmer_30b_inference.md (StaticCache vs DynamicCache,
        dynamic=None opt-in, dynamic=True raises NotImplementedError)
    src/torch_tpu/_loader.py (dynamic=False default for TPU backends)
    src/torch_tpu/_internal/compile/_backend.py (options num_dynamic_buckets,
        bucket_size; dynamic=True check)
  A static cache and a counting backend of the same kind appear in the sample code at
  https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_01_torchtpu_execution_xprof_and_pallas.py

What this script does on the CPU (no TPU needed):
  1. bucket_for / padding_waste on a small example, and the padding-versus-compile-count trade-off
     for power-of-two and 128-step bucket sets over a fixed synthetic length distribution.
  2. bounded_dynamism_buckets: the bucket upper bounds the docs' rules give (simplified model).
  3. Counts Dynamo graph compilations with a counting backend (wrapping "eager") and, when present,
     torch._dynamo.utils.counters:
       growing torch.cat cache, dynamic=False    -> one compile per step
       growing torch.cat cache, dynamic=None     -> 2 on the CPU (static, then automatic dynamic)
       growing cache with mark_dynamic(min, max) -> 1
       static cache (prefill + decode)           -> 2, however many steps
       variable-length requests padded to buckets -> one compile per distinct bucket
  4. Checks that the static cache gives the same attention output as the growing cache.
  5. Shows torch.compiler.set_stance("fail_on_recompile") turning a recompile into an error.

The CPU has no TorchTPU bucketing, so step 3 shows Dynamo's guard behaviour, not XLA compile
times. The TPU path (no --cpu-smoke) reruns the docs' decode loop and prints per-step latency.

Usage:
  python code/ch07_dynamic_shapes/bucketing.py --cpu-smoke
  python code/ch07_dynamic_shapes/bucketing.py            # on a TPU VM with TorchTPU installed
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

BUCKET_SIZE = 128          # dynamic_shapes.md: default bucket_size, the TPU's 128-lane tile dimension
MAX_DYNAMIC_BUCKETS = 8    # dynamic_shapes.md: num_dynamic_buckets maximum (default 1)


# -------------------------------------------------------------------------------------------------
# Bucketing and padding waste
# -------------------------------------------------------------------------------------------------

def _check_buckets(buckets: Sequence[int]) -> None:
    if len(buckets) == 0:
        raise ValueError("buckets is empty")
    for b in buckets:
        if not isinstance(b, int) or isinstance(b, bool) or b <= 0:
            raise ValueError(f"buckets must be positive integers, got {b!r}")
    for lo, hi in zip(buckets, buckets[1:]):
        if hi <= lo:
            raise ValueError(f"buckets must be sorted in strictly increasing order, got {list(buckets)}")


def bucket_for(n: int, buckets: list[int]) -> int:
    """Smallest bucket >= n.

    Raises ValueError if `buckets` is empty, not strictly increasing or not positive integers, if n
    is negative, or if n exceeds the largest bucket (the request does not fit any compiled shape).
    """
    _check_buckets(buckets)
    if not isinstance(n, int) or isinstance(n, bool):
        raise ValueError(f"n must be an integer, got {n!r}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n > buckets[-1]:
        raise ValueError(f"n = {n} exceeds the largest bucket {buckets[-1]}")
    lo, hi = 0, len(buckets) - 1
    while lo < hi:                      # binary search for the first bucket >= n
        mid = (lo + hi) // 2
        if buckets[mid] >= n:
            hi = mid
        else:
            lo = mid + 1
    return buckets[lo]


def padding_waste(lengths: list[int], buckets: list[int]) -> float:
    """Fraction of padded slots that hold padding: sum(bucket - n) / sum(bucket).

    0.0 means every request filled its bucket exactly. Compute and HBM scale with the bucket size,
    not the real length, so this is also the fraction of that work spent on padding.
    """
    if len(lengths) == 0:
        raise ValueError("lengths is empty")
    padded = [bucket_for(n, buckets) for n in lengths]
    total = sum(padded)
    if total == 0:
        return 0.0
    return (total - sum(lengths)) / total


def buckets_used(lengths: list[int], buckets: list[int]) -> list[int]:
    """Distinct buckets that `lengths` land in: one compiled shape each under dynamic=False."""
    return sorted({bucket_for(n, buckets) for n in lengths})


def power_of_two_buckets(smallest: int, largest: int) -> list[int]:
    """smallest, 2 * smallest, ... up to the first value >= largest."""
    if smallest <= 0 or largest <= 0:
        raise ValueError("bounds must be positive")
    out = [smallest]
    while out[-1] < largest:
        out.append(out[-1] * 2)
    return out


def linear_buckets(step: int, largest: int) -> list[int]:
    """step, 2 * step, ... up to the first multiple of step >= largest."""
    if step <= 0 or largest <= 0:
        raise ValueError("bounds must be positive")
    return [step * k for k in range(1, math.ceil(largest / step) + 1)]


def pad_to_bucket(x: torch.Tensor, dim: int, buckets: list[int], value: float = 0.0) -> tuple[torch.Tensor, int]:
    """Pad `x` along `dim` up to its bucket. Returns (padded tensor, real length).

    Keep the real length (or a mask built from it) next to the tensor: the padded positions must
    not affect the result, for example by masking them out of attention or a loss.
    """
    n = x.shape[dim]
    target = bucket_for(n, buckets)
    if target == n:
        return x, n
    dim = dim % x.dim()
    pad = [0, 0] * (x.dim() - dim - 1) + [0, target - n]
    return F.pad(x, pad, value=value), n


def synthetic_lengths(count: int = 2000, seed: int = 0, low: int = 16, high: int = 2048) -> list[int]:
    """A fixed, skewed length distribution (log-uniform between low and high) for the trade-off.

    Synthetic: it stands in for prompt lengths, it is not measured from any workload.
    """
    rng = random.Random(seed)
    lo, hi = math.log(low), math.log(high)
    return [min(high, max(low, int(round(math.exp(rng.uniform(lo, hi)))))) for _ in range(count)]


def tradeoff(lengths: list[int], bucket_sets: dict[str, list[int]]) -> list[tuple[str, int, float]]:
    """(name, compiled shapes used, padding waste) per bucket set."""
    return [(name, len(buckets_used(lengths, b)), padding_waste(lengths, b)) for name, b in bucket_sets.items()]


# -------------------------------------------------------------------------------------------------
# A model of the documented bounded-dynamism buckets
# -------------------------------------------------------------------------------------------------

def bounded_dynamism_buckets(initial: int, num_buckets: int = 1, bucket_size: int = BUCKET_SIZE,
                             upper_bound: int | None = None) -> list[int]:
    """Bucket upper bounds U_1, U_2, ... that dynamic_shapes.md describes. A simplified model.

    U_1 is the next multiple of bucket_size at or after the initial runtime size S; each later
    bucket adds bucket_size, up to num_buckets (1 to 8). With a finite upper_bound: if the first
    bucket already reaches it (or num_buckets == 1) that bucket is capped at upper_bound; if a later
    bucket reaches it, the docs round the cap up to the 128k - c grid, where c is the constant
    offset of output shapes such as S + 1. This model takes c = 0, so a later bucket keeps its grid
    value. It ignores the 2 * S fallback the docs use when Dynamo shape constraints (divisibility
    from reshape or view) rule the buckets out. It is not TorchTPU's code.
    """
    if not 1 <= num_buckets <= MAX_DYNAMIC_BUCKETS:
        raise ValueError(f"num_buckets must be between 1 and {MAX_DYNAMIC_BUCKETS}, got {num_buckets}")
    if initial <= 0 or bucket_size <= 0:
        raise ValueError("initial and bucket_size must be positive")
    first = math.ceil(initial / bucket_size) * bucket_size
    bounds = [first + k * bucket_size for k in range(num_buckets)]
    if upper_bound is None:
        return bounds
    if upper_bound < initial:
        raise ValueError("upper_bound is below the initial size")
    if bounds[0] >= upper_bound or num_buckets == 1:
        return [upper_bound]
    out = []
    for b in bounds:
        out.append(b)
        if b >= upper_bound:
            break
    return out


# -------------------------------------------------------------------------------------------------
# Counting compilations
# -------------------------------------------------------------------------------------------------

class CompileCounter:
    """A torch.compile backend that counts Dynamo graph compilations, then delegates.

    Each call is one graph Dynamo hands to the backend: a first trace or a recompile after a guard
    failed. Wraps "eager" by default (CPU); pass backend="tpu" on a TPU. It does not see compiles a
    backend performs internally (for example per bucket, or for a new on-device layout).
    """

    def __init__(self, backend: str = "eager"):
        self.backend = backend
        self.count = 0

    def __call__(self, gm: torch.fx.GraphModule, example_inputs: list[Any]):
        self.count += 1
        return torch._dynamo.lookup_backend(self.backend)(gm, example_inputs)


def dynamo_unique_graphs() -> int | None:
    """torch._dynamo.utils.counters["stats"]["unique_graphs"], or None if this build lacks it."""
    try:
        from torch._dynamo.utils import counters
    except ImportError:
        return None
    try:
        return int(counters["stats"]["unique_graphs"])
    except (KeyError, TypeError):
        return None


def _reset_dynamo() -> None:
    torch._dynamo.reset()
    try:
        from torch._dynamo.utils import counters
        counters.clear()
    except ImportError:
        pass


def decode_step(kv_cache: torch.Tensor, new_token: torch.Tensor) -> torch.Tensor:
    """The docs' minimal autoregressive step: append one position along dim 2."""
    return torch.cat([kv_cache, new_token], dim=2)


def count_growing_cat(steps: int = 10, dynamic: bool | None = False, mark: tuple[int, int] | None = None,
                      prompt_len: int = 16, backend: str = "eager", device: str | torch.device = "cpu",
                      timings: list[float] | None = None) -> int:
    """Run the docs' growing torch.cat loop compiled with `dynamic`; return the compile count.

    `mark=(min, max)` calls torch._dynamo.mark_dynamic(kv_cache, 2, min=min, max=max) before the
    first step. `timings`, if given, receives per-step wall time in ms (synchronized).
    """
    _reset_dynamo()
    counter = CompileCounter(backend)
    with torch._dynamo.config.patch(recompile_limit=max(64, steps + 1)):
        step = torch.compile(decode_step, backend=counter, dynamic=dynamic)
        kv = torch.ones((1, 8, prompt_len, 128), device=device)
        new = torch.ones((1, 8, 1, 128), device=device)
        if mark is not None:
            torch._dynamo.mark_dynamic(kv, 2, min=mark[0], max=mark[1])
        _sync(device)
        for _ in range(steps):
            t0 = time.perf_counter()
            kv = step(kv, new)
            _sync(device)
            if timings is not None:
                timings.append((time.perf_counter() - t0) * 1000)
    return counter.count


def _sync(device: str | torch.device) -> None:
    if torch.device(device).type != "cpu":
        torch.accelerator.synchronize()


class StaticKVCache(torch.nn.Module):
    """A preallocated KV cache whose shapes never change, for one attention layer.

    The rules from the docs' StaticCache: fixed [B, H, max_len, D] buffers, the fill level as a 0-D
    tensor (not a Python int, so it is never a Dynamo guard), writes with index_copy_, and a mask
    over the fixed length instead of slicing the cache to its live length.
    """

    def __init__(self, batch: int, heads: int, max_len: int, head_dim: int, dtype=torch.float32):
        super().__init__()
        shape = (batch, heads, max_len, head_dim)
        self.register_buffer("k", torch.zeros(shape, dtype=dtype), persistent=False)
        self.register_buffer("v", torch.zeros(shape, dtype=dtype), persistent=False)
        self.register_buffer("length", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("slots", torch.arange(max_len), persistent=False)

    @torch.no_grad()
    def reset(self) -> None:
        self.k.zero_()
        self.v.zero_()
        self.length.zero_()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Write k, v ([B, H, T, D]) at the next T slots, then attend q over the whole buffer."""
        t = k.shape[2]
        positions = self.length + torch.arange(t, device=k.device)
        self.k.index_copy_(2, positions, k)
        self.v.index_copy_(2, positions, v)
        self.length.add_(t)
        mask = self.slots[None, :] <= positions[:, None]       # causal, and hides unfilled slots
        return F.scaled_dot_product_attention(q, self.k, self.v, attn_mask=mask)


def growing_attention(q: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor) -> torch.Tensor:
    """Reference: attention of the last q.shape[2] queries over a cache grown with torch.cat."""
    t, s = q.shape[2], k_all.shape[2]
    pos = torch.arange(s - t, s)
    mask = torch.arange(s)[None, :] <= pos[:, None]
    return F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)


def static_cache_run(prompt_len: int = 16, steps: int = 20, heads: int = 4, head_dim: int = 32,
                     backend: str = "eager", seed: int = 0) -> dict[str, Any]:
    """Prefill plus `steps` decode calls through a compiled StaticKVCache.

    Returns the compile count and the largest difference from the growing-cache reference.
    """
    _reset_dynamo()
    g = torch.Generator().manual_seed(seed)
    total = prompt_len + steps
    qs, ks, vs = (torch.randn(1, heads, total, head_dim, generator=g) for _ in range(3))
    cache = StaticKVCache(1, heads, total, head_dim)
    counter = CompileCounter(backend)
    with torch._dynamo.config.patch(recompile_limit=max(64, steps + 1)):
        step = torch.compile(cache, backend=counter, dynamic=False, fullgraph=True)
        worst = 0.0
        out = step(qs[:, :, :prompt_len].contiguous(), ks[:, :, :prompt_len].contiguous(),
                   vs[:, :, :prompt_len].contiguous())
        ref = growing_attention(qs[:, :, :prompt_len], ks[:, :, :prompt_len], vs[:, :, :prompt_len])
        worst = max(worst, (out - ref).abs().max().item())
        for i in range(prompt_len, total):
            sl = slice(i, i + 1)
            out = step(qs[:, :, sl].contiguous(), ks[:, :, sl].contiguous(), vs[:, :, sl].contiguous())
            ref = growing_attention(qs[:, :, sl], ks[:, :, :i + 1], vs[:, :, :i + 1])
            worst = max(worst, (out - ref).abs().max().item())
    return {"compiles": counter.count, "max_abs_diff": worst, "filled": int(cache.length)}


def bucketed_requests(lengths: list[int], buckets: list[int] | None, hidden: int = 16,
                      backend: str = "eager") -> int:
    """Run a small compiled layer over requests of the given lengths; return the compile count.

    With `buckets`, each request is padded to its bucket first; without, it runs at its own length.
    Compiled with dynamic=False, so each distinct shape is one compile.
    """
    _reset_dynamo()
    torch.manual_seed(0)
    layer = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.GELU())
    counter = CompileCounter(backend)
    with torch._dynamo.config.patch(recompile_limit=max(64, len(lengths) + 1)):
        fn = torch.compile(layer, backend=counter, dynamic=False)
        for n in lengths:
            x = torch.randn(1, n, hidden)
            if buckets is not None:
                x, _ = pad_to_bucket(x, 1, buckets)
            fn(x)
    return counter.count


def fail_on_recompile_demo() -> str:
    """Warm up a compiled step, then forbid recompiles: a new shape raises instead of compiling."""
    _reset_dynamo()
    step = torch.compile(decode_step, backend="eager", dynamic=False)
    new = torch.ones((1, 8, 1, 128))
    kv = step(torch.ones((1, 8, 16, 128)), new)              # warm-up: compiles for seq_len 16
    try:
        set_stance = torch.compiler.set_stance
    except AttributeError:
        return "torch.compiler.set_stance is not available in this PyTorch build"
    with set_stance("fail_on_recompile"):
        step(torch.ones((1, 8, 16, 128)), new)                # same shape: fine
        try:
            step(kv, new)                                     # seq_len 17: would recompile
        except RuntimeError as e:
            return "RuntimeError: " + str(e).splitlines()[0].split(" filename:")[0]
    return "no error raised"


# -------------------------------------------------------------------------------------------------
# CPU smoke
# -------------------------------------------------------------------------------------------------

def _section(title: str) -> None:
    print(f"\n== {title}")


def cpu_smoke() -> int:
    ok = True
    _section("1. bucket_for and padding_waste")
    buckets = [128, 256, 512, 1024]
    reqs = [17, 130, 600, 1000, 90]
    print(f"   buckets {buckets}")
    for n in reqs:
        print(f"   length {n:5d} -> bucket {bucket_for(n, buckets)}")
    w = padding_waste(reqs, buckets)
    print(f"   padding waste for {reqs}: {w:.1%}")
    ok &= bucket_for(17, buckets) == 128 and bucket_for(1000, buckets) == 1024

    lengths = synthetic_lengths()
    sets = {"powers of 2 from 16": power_of_two_buckets(16, 2048),
            "powers of 2 from 128": power_of_two_buckets(128, 2048),
            "multiples of 128": linear_buckets(128, 2048),
            "one bucket, 2048": [2048]}
    print(f"   synthetic lengths: {len(lengths)} requests, log-uniform 16..2048 (not a real workload)")
    for name, used, waste in tradeoff(lengths, sets):
        print(f"   {name:22s} {used:3d} compiled shapes   padding waste {waste:.1%}")

    _section("2. Bounded-dynamism buckets from the docs' rules (model, c = 0)")
    for kw in ({"initial": 17}, {"initial": 17, "num_buckets": 4}, {"initial": 16, "upper_bound": 128},
               {"initial": 300, "num_buckets": 8, "upper_bound": 700}):
        print(f"   {kw} -> {bounded_dynamism_buckets(**kw)}")

    _section("3. Dynamo compilations on the CPU (counting backend wrapping 'eager')")
    n_static = count_growing_cat(10, dynamic=False)
    g_static = dynamo_unique_graphs()
    n_auto = count_growing_cat(10, dynamic=None)
    n_mark = count_growing_cat(10, dynamic=None, mark=(16, 128))
    sc = static_cache_run(prompt_len=16, steps=20)
    lens = [17, 130, 600, 1000, 90, 400, 31, 700, 129, 1024]
    n_unpadded = bucketed_requests(lens, None)
    n_bucketed = bucketed_requests(lens, buckets)
    graphs = "unavailable" if g_static is None else str(g_static)
    print(f"   growing cat, dynamic=False, 10 steps        -> {n_static} compiles "
          f"(torch._dynamo counters unique_graphs: {graphs})")
    print(f"   growing cat, dynamic=None, 10 steps         -> {n_auto} compiles")
    print(f"   growing cat, mark_dynamic(min=16, max=128)  -> {n_mark} compile(s)")
    print(f"   static cache, 1 prefill + 20 decode steps   -> {sc['compiles']} compiles")
    print(f"   10 requests at their own lengths            -> {n_unpadded} compiles")
    print(f"   10 requests padded to {buckets} -> {n_bucketed} compiles "
          f"({len(buckets_used(lens, buckets))} buckets used)")
    ok &= n_static == 10 and n_mark == 1 and sc["compiles"] == 2
    ok &= n_bucketed == len(buckets_used(lens, buckets)) and n_unpadded == len(set(lens))

    _section("4. Static cache gives the same attention output as the growing cache")
    print(f"   max |static - growing| = {sc['max_abs_diff']:.2e}   (slots filled: {sc['filled']})")
    ok &= sc["max_abs_diff"] < 1e-5

    _section("5. torch.compiler.set_stance('fail_on_recompile') after warm-up")
    print(f"   {fail_on_recompile_demo()}")

    print("\nCPU smoke:", "OK" if ok else "UNEXPECTED RESULT (see above)")
    return 0 if ok else 1


# -------------------------------------------------------------------------------------------------
# TPU path
# -------------------------------------------------------------------------------------------------

def tpu_available() -> bool:
    try:
        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu"


def _print_steps(label: str, ms: list[float]) -> None:
    print(f"   {label}: " + ", ".join(f"{t:.2f}" for t in ms) + " ms")


def tpu_main(steps: int = 10) -> int:
    from torch._functorch._aot_autograd import autograd_cache

    device = torch.device("tpu")
    results = {}
    for label, kw in (("dynamic=False", {"dynamic": False}),
                      ("dynamic=None", {"dynamic": None}),
                      ("mark_dynamic(min=16, max=128)", {"dynamic": None, "mark": (16, 128)})):
        autograd_cache.AOTAutogradCache.clear()        # cold start, as in dynamic_shapes.md
        ms: list[float] = []
        n = count_growing_cat(steps, backend="tpu", device=device, timings=ms, **kw)
        results[label] = (n, ms)
        _section(f"docs decode loop, {label}: {n} Dynamo graph compile(s)")
        _print_steps("per step", ms)
    # Healthy: after warm-up, steps are much faster than the first step and stay flat.
    n_none, ms_none = results["dynamic=None"]
    tail = ms_none[3:]
    flat = bool(tail) and max(tail) < 0.1 * ms_none[0]
    print(f"\n   dynamic=None steps 4..{steps}: max {max(tail):.2f} ms vs step 1 {ms_none[0]:.2f} ms ->",
          "flat after warm-up" if flat else "NOT flat: look for recompiles")
    print("   Dynamo counts graph captures only. TorchTPU compiles per bucket and again for a new"
          " on-device layout\n   inside the backend, which per-step latency shows and Dynamo's count"
          " may not.")
    return 0 if flat else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the CPU checks; no TPU needed")
    ap.add_argument("--steps", type=int, default=10, help="TPU path: decode steps")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    if not tpu_available():
        print("This path needs a TPU with TorchTPU installed. On a laptop, run with --cpu-smoke.")
        return 2
    return tpu_main(args.steps)


if __name__ == "__main__":
    sys.exit(main())

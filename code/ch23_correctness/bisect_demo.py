#!/usr/bin/env python3
"""Inject a bug into one layer of a small model and find it from captured activations (chapter 23).

The model is a 12-block pre-norm residual MLP stack: an input projection, 12 blocks of
x + fc2(gelu(fc1(norm(x)))), a final norm and a head. Unit-initialized norm weights are perturbed
with 1 + 0.1 * randn, as TorchTitan's TPU onboarding skill asks, so a dropped multiply would show.

The reference is the model in float32 on the CPU. Two candidates stand in for "another numeric
path" (a TPU, a compiled graph, a new kernel), because a laptop has no second device:

  A. float32, the same weights, every matmul summed in a different order (like with like). Judged
     elementwise at float32's assert_close tolerance; tol_ratio <= 1 passes.
  B. bfloat16, the same weights (a bf16 candidate against an fp32 reference). Judged by
     peak-relative error against the 5% bound of the TPU Agent Suite's compare_parity.py.

The bug: block 7's fc1 weight multiplied by 1.10, the size of fault compare_parity.py's 5% bound
is calibrated against. Activations are captured with forward hooks, one row per block plus the head, and one
row per module for the finer search.

What it shows:
  1. Candidate A, clean: tol_ratio grows through the stack (summation-order noise accumulates) and
     stays under 1. With the bug: the first row over 1 is block 7, and every row after it fails.
  2. bisect_layers finds block 7 in 3 capture runs instead of 13, because a like-with-like failure
     persists downstream.
  3. Candidate B: the clean run's peak_rel also grows, under 5%. The bug reads under 5% at block 7
     and at the head: the residual stream dilutes it, so block-level and end-to-end gates pass.
  4. Module rows: the first breach in execution order is block 7's fc1.

Usage:
  python code/ch23_correctness/bisect_demo.py --cpu-smoke
  python code/ch23_correctness/bisect_demo.py --bug-layer 7       # TPU VM: candidate on the TPU
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity  # noqa: E402

N_BLOCKS = 12
BUG_LAYER = 7
BUG_SCALE = 1.10


class Linear(nn.Linear):
    """nn.Linear that can sum its contracting dimension in another order (candidate A)."""

    reorder = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.reorder:
            return parity.reordered_linear(x, self.weight, self.bias)
        return super().forward(x)


class Block(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = Linear(d, h)
        self.act = nn.GELU()
        self.fc2 = Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class TinyNet(nn.Module):
    def __init__(self, n_blocks: int = N_BLOCKS, d_in: int = 32, d: int = 64, h: int = 256, vocab: int = 128):
        super().__init__()
        self.inp = Linear(d_in, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(d)
        self.head = Linear(d, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h))


def build(seed: int = 0) -> tuple[TinyNet, torch.Tensor]:
    torch.manual_seed(seed)
    net = TinyNet()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.mul_(1 + 0.1 * torch.randn_like(m.weight))
                m.bias.add_(0.1 * torch.randn_like(m.bias))
    return net.eval(), torch.randn(16, 32)


def layer_names(model: TinyNet) -> list[str]:
    return [f"block {i}" for i in range(len(model.blocks))] + ["head"]


def capture(model: nn.Module, x: torch.Tensor, granularity: str = "block") -> tuple[list[str], list[torch.Tensor]]:
    """Run one forward and return (names, outputs) in execution order.

    "block": one row per residual block, then the head. "module": every leaf module and every block,
    in the order their forward hooks fire (children before the block that contains them).
    """
    names, outs = [], []
    if granularity == "block":
        targets = [(f"block {i}", b) for i, b in enumerate(model.blocks)] + [("head", model.head)]
    else:
        targets = [(n, m) for n, m in model.named_modules()
                   if n and (len(list(m.children())) == 0 or isinstance(m, Block))]

    def hook(name):
        def fn(_m, _inp, out):
            names.append(name)
            outs.append(out.detach().to("cpu").clone())
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in targets]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for hd in handles:
            hd.remove()
    return names, outs


def candidate_a(ref_model: TinyNet) -> TinyNet:
    """Same weights, float32, every Linear summed in another order."""
    m = copy.deepcopy(ref_model)
    for mod in m.modules():
        if isinstance(mod, Linear):
            mod.reorder = True
    return m


def candidate_b(ref_model: TinyNet) -> TinyNet:
    """Same weights in bfloat16."""
    return copy.deepcopy(ref_model).to(torch.bfloat16)


def inject_bug(model: TinyNet, layer: int = BUG_LAYER, scale: float = BUG_SCALE) -> TinyNet:
    """Return a copy whose block `layer` multiplies its fc1 weight by `scale`."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.blocks[layer].fc1.weight.mul_(scale)
    return m


def run(device: torch.device | None = None, bug_layer: int = BUG_LAYER) -> dict:
    """Every measurement this demo prints, as numbers (the tests read it)."""
    ref_model, x = build()
    names, ref = capture(ref_model, x)
    dev = device or torch.device("cpu")

    def on(model, dtype):
        return capture(model.to(dev), x.to(dev, dtype))[1]

    a_clean = on(candidate_a(ref_model), torch.float32)
    a_bug = on(inject_bug(candidate_a(ref_model), bug_layer), torch.float32)
    b_clean = on(candidate_b(ref_model), torch.bfloat16)
    b_bug = on(inject_bug(candidate_b(ref_model), bug_layer), torch.bfloat16)
    f32, bf16 = torch.float32, torch.bfloat16

    probes: list[int] = []
    found = parity.bisect_layers(
        lambda i: parity.layer_failed(parity.parity_report(ref[i], a_bug[i], f32)), len(ref), probes)

    m_names, m_ref = capture(ref_model, x, "module")
    _, m_bug = capture(inject_bug(candidate_b(ref_model), bug_layer).to(dev), x.to(dev, bf16), "module")
    _, m_clean = capture(candidate_b(ref_model).to(dev), x.to(dev, bf16), "module")
    tol = parity.BF16_VS_FP32_PEAK_TOL
    return {
        "names": names,
        "a_clean_ratio": [parity.parity_report(r, o, f32)["tol_ratio"] for r, o in zip(ref, a_clean)],
        "a_bug_ratio": [parity.parity_report(r, o, f32)["tol_ratio"] for r, o in zip(ref, a_bug)],
        "a_first_clean": parity.first_divergent_layer(ref, a_clean, f32),
        "a_first_bug": parity.first_divergent_layer(ref, a_bug, f32),
        "probes": probes,
        "bisect_found": found,
        "b_clean_peak": [parity.parity_report(r, o, bf16)["peak_rel"] for r, o in zip(ref, b_clean)],
        "b_bug_peak": [parity.parity_report(r, o, bf16)["peak_rel"] for r, o in zip(ref, b_bug)],
        "b_first_clean": parity.first_divergent_layer(ref, b_clean, bf16, peak_tol=tol),
        "b_first_bug": parity.first_divergent_layer(ref, b_bug, bf16, peak_tol=tol),
        "b_head_allclose": parity.parity_report(ref[-1], b_clean[-1], bf16)["allclose"],
        "module_names": m_names,
        "module_clean_peak": [parity.parity_report(r, o, bf16)["peak_rel"] for r, o in zip(m_ref, m_clean)],
        "module_bug_peak": [parity.parity_report(r, o, bf16)["peak_rel"] for r, o in zip(m_ref, m_bug)],
        "module_first_clean": parity.first_divergent_layer(m_ref, m_clean, bf16, peak_tol=tol),
        "module_first_bug": parity.first_divergent_layer(m_ref, m_bug, bf16, peak_tol=tol),
        "bug_layer": bug_layer,
    }


def report(res: dict) -> bool:
    names, k = res["names"], res["bug_layer"]
    print(f"Reference: TinyNet ({N_BLOCKS} residual blocks) in float32 on the CPU. "
          f"Bug: block {k} fc1 weight x {BUG_SCALE}.")

    print("\n1. Candidate A: float32, summation order changed (like with like). tol_ratio <= 1 passes.")
    print(f"   {'layer':8s} {'clean':>10s} {'bug':>10s}")
    for n, c, b in zip(names, res["a_clean_ratio"], res["a_bug_ratio"]):
        print(f"   {n:8s} {c:10.3g} {b:10.3g}{'   <- fails' if b > 1 else ''}")
    fc, fb = res["a_first_clean"], res["a_first_bug"]
    print(f"   first_divergent_layer: clean {fc}, bug {fb} ({names[fb] if fb is not None else '-'})")

    print("\n2. bisect_layers on candidate A with the bug, one capture run per probe")
    print(f"   probes {res['probes']} -> {names[res['bisect_found']]} "
          f"({len(res['probes'])} runs instead of {len(names)})")

    tol = parity.BF16_VS_FP32_PEAK_TOL
    print(f"\n3. Candidate B: bfloat16 vs the float32 reference, peak_rel bound {tol:.0%}")
    print(f"   {'layer':8s} {'clean':>8s} {'bug':>8s}")
    for n, c, b in zip(names, res["b_clean_peak"], res["b_bug_peak"]):
        print(f"   {n:8s} {c:8.2%} {b:8.2%}{'   <- fails' if b > tol else ''}")
    print(f"   first_divergent_layer: clean {res['b_first_clean']}, bug {res['b_first_bug']}"
          f"   (head allclose at bf16 tolerance, clean run: {res['b_head_allclose']})")

    print(f"\n4. Module rows of block {k} (bf16 vs fp32, first breach in execution order)")
    mn = res["module_names"]
    for i, n in enumerate(mn):
        if n.startswith(f"blocks.{k}"):
            c, b = res["module_clean_peak"][i], res["module_bug_peak"][i]
            print(f"   {n:16s} clean {c:7.2%}   bug {b:7.2%}{'   <- breach' if b > tol else ''}")
    mf = res["module_first_bug"]
    print(f"   first_divergent_layer over {len(mn)} module rows: clean {res['module_first_clean']}, "
          f"bug {mf} ({mn[mf] if mf is not None else '-'})")

    return (fc is None and fb == k and res["bisect_found"] == k and len(res["probes"]) <= 4
            and res["b_first_clean"] is None and res["module_first_clean"] is None
            and mf is not None and mn[mf] == f"blocks.{k}.fc1")


def tpu_available() -> bool:
    try:
        acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    except (AttributeError, RuntimeError):
        return False
    return acc is not None and acc.type == "tpu"


def tpu_main(bug_layer: int) -> int:
    """Candidates on the TPU against the CPU float32 reference.

    Candidate A runs under torch.set_float32_matmul_precision("highest") so the comparison is
    float32 against float32. Its summation order differs from the CPU's on its own, so the
    reorder flag adds little; the row-by-row numbers are what you record. The TPU's highest mode
    is not bit-identical to the CPU, so if clean rows exceed float32's default tolerance, rerun
    with the onboarding skill's "highest" logits bound (rtol 1e-4, atol 1e-4) via parity_report.
    """
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        res = run(torch.device("tpu"), bug_layer)
    finally:
        torch.set_float32_matmul_precision(prev)
    report(res)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run on the CPU; no TPU needed")
    ap.add_argument("--bug-layer", type=int, default=BUG_LAYER, help="block whose fc1 gets the bug")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        ok = report(run(bug_layer=args.bug_layer))
        print("\ncpu-smoke:", "OK" if ok else "FAILED")
        return 0 if ok else 1
    if not tpu_available():
        print("This path needs a TPU with TorchTPU installed. On a laptop, run with --cpu-smoke.")
        return 2
    return tpu_main(args.bug_layer)


if __name__ == "__main__":
    sys.exit(main())

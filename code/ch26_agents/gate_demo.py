#!/usr/bin/env python3
# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Chapter 26: the agent ladder as a gated pipeline, on a CPU.

`code/samples/agent_suite/run_workflow.py` runs the CPU-checkable half of each
step of the TPU Agent Suite ladder (onboard, parity, profile, roofline,
kernel) and prints what a reviewer reads. It reports; it does not decide.
This script wraps it in the gates chapter 26 asks you to put around any agent
result, and stops at the first gate that fails:

  gate         what it checks                                     rule taken from
  schema       every request validates against its schema         the runtime's validate-schema hook
  parity       module-level max_rel under 5%, and a known fault   compare_parity.py (5% rule);
               must FAIL (a negative control)                     chapter 23 (a gate must be able to fail)
  artifact     the profile capture wrote files that exist         check_completed_has_artifact only checks
                                                                  that a list is non-empty; open the files
  roofline     the modelled result is schema-valid, labelled      roofline-result.json (provenance const
               "modeled", and the fused prefill point clears      "modeled"); chapter 2's ridge point
               the ridge (there is headroom to chase)
  kernel       a bounded hill climb: propose, test parity,        tpu-kernel-development (max_iterations is
               measure, accept or reject; something accepted      the only stop condition), journal.py rules
  performance  a speed claim is a win only outside the noise      framework/study.py::compute_arm_verdict,
               floor, with enough replicates and gates passed     via run_workflow.noise_floor_verdict

On a CPU, "measure" in the kernel loop is the modelled VMEM plan and grid step
count from plan_pallas_tiles() in code/samples/sample_01_torchtpu_execution_xprof_and_pallas.py;
latency exists only on a TPU, so the
loop never reports one. The speed claim the last gate judges is an input you
supply (an agent's claimed throughput), not something measured here.

Run (from the repository root):

  python code/ch26_agents/gate_demo.py --cpu-smoke          # clean run accepted, broken runs blocked
  python code/ch26_agents/gate_demo.py                      # one clean pipeline, exit 0 when accepted
  python code/ch26_agents/gate_demo.py --break-parity fc1   # fc1 weight x1.10: blocked at parity, exit 1
  python code/ch26_agents/gate_demo.py --break-schema       # input_language "cuda": blocked at schema
  python code/ch26_agents/gate_demo.py --claim 1000 1015 3  # baseline, claimed, replicates: a tie
  python code/ch26_agents/gate_demo.py --hill-climb         # only the bounded kernel loop

TPU path: none of its own. On a TPU host, run the suite itself (chapter 26,
"Running the workflow on a TPU") and feed the measured numbers from its
kernel-result and benchmark files to --claim.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
AGENT_DIR = ROOT / "code" / "samples" / "agent_suite"


def _load(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


wf = _load("ch26_run_workflow", AGENT_DIR / "run_workflow.py")
base_kernel = _load("ch26_base_kernel", AGENT_DIR / "base_kernel.py")

GATES = ("schema", "parity", "artifact", "roofline", "kernel", "performance")
NEGATIVE_CONTROL = ("fc1", 1.10)  # the fault compare_parity.py was calibrated with: 10% in one layer


@dataclasses.dataclass
class GateResult:
    name: str
    status: str            # "pass", "fail", "skipped" or "not run"
    detail: str
    evidence: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Claim:
    """A speed claim to judge, in the optimizing direction of `direction`."""
    baseline: float
    candidate: float
    replicates: int
    required_replicates: int = 3
    noise_floor_pct: float = 2.0
    direction: str = "maximize"
    unit: str = "output tok/s"


# The chapter's worked example (chapter 26, "The gates"): an illustrative claim, not a measurement.
EXAMPLE_CLAIM = Claim(baseline=1000.0, candidate=1150.0, replicates=3)


# --------------------------------------------------------------------------- #
# The kernel candidate: one row block per grid step, like the Pallas kernel    #
# --------------------------------------------------------------------------- #

def blocked_fused_rmsnorm_swiglu(x, residual, norm_weight, w_gate, w_up, block_rows: int,
                                 eps: float = 1e-6, bug: str | None = None):
    """Pure-PyTorch stand-in for a Pallas candidate: the same math, one row block at a time.

    Each loop body is what one grid step of the sample code's fused Pallas kernel computes for
    its `block_rows` rows. `bug="drop_norm_weight"` leaves out the RMSNorm
    scale, the kind of plausible "saves a load" edit a tuning loop can propose.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    outs = []
    for start in range(0, x.shape[0], block_rows):
        rows = slice(start, start + block_rows)
        h = x[rows].float() + residual[rows].float()
        y = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
        if bug != "drop_norm_weight":
            y = y * norm_weight.float()
        y = y.to(w_gate.dtype)
        g = torch.matmul(y.float(), w_gate.float())
        u = torch.matmul(y.float(), w_up.float())
        outs.append((F.silu(g) * u).to(x.dtype))
    return torch.cat(outs)


DEFAULT_CANDIDATES: tuple[tuple[int, str | None], ...] = (
    (2048, None), (1024, None), (512, None), (256, "drop_norm_weight"), (256, None), (128, None),
)


def _label(block_rows: int, bug: str | None) -> str:
    return f"block_rows={block_rows}" + (", norm weight dropped" if bug == "drop_norm_weight" else "")


def hill_climb(out: Path, candidates=DEFAULT_CANDIDATES, budget: int | None = None,
               verbose: bool = True) -> dict[str, Any]:
    """The bounded propose, test parity, measure, accept-or-reject loop.

    Reads the served prefill shape, atol, rtol and max_iterations from the
    agent-suite workflow's kernel request. Parity compares each candidate with the base
    kernel (`base_kernel.computation`, the extracted PyTorch reference) at that
    shape with the request's atol and rtol. A candidate that fails parity is
    never measured. "Measure" is plan_pallas_tiles(): aligned and within the
    32 MiB scoped VMEM limit, and fewer grid steps than the best so far (the
    agent-suite workflow's CPU proxy). The loop stops at the budget whether or not
    candidates remain, and logs what it did not try.
    """
    import torch  # noqa: PLC0415
    say = print if verbose else (lambda *a, **k: None)
    s1 = wf.load_sample("s1")
    req = json.loads((AGENT_DIR / "requests" / "05-kernel-request.json").read_text())
    budget = budget or req.get("max_iterations", 5)
    atol, rtol = req["atol"], req["rtol"]
    prefill = next(c for c in req["served_calls"]["cases"] if c.get("phase") == "prefill")
    rows, hidden = wf._dims(prefill["call_shapes"]["operands"][0])
    inter = wf._dims(prefill["call_shapes"]["outputs"][0])[1]
    inputs = base_kernel.get_dummy_inputs(rows, hidden, inter)
    ref = base_kernel.computation(*inputs).float()
    work = out / "kernel"
    journal = wf.Journal(work)
    journal.add("tpu-kernel-development", "note",
                f"budget {budget} iterations, atol {atol} rtol {rtol}, shape rows={rows} "
                f"hidden={hidden} inter={inter} bf16; measure = VMEM plan and grid steps (CPU proxy)")
    table: list[dict[str, Any]] = []
    best = None
    for it, (br, bug) in enumerate(candidates, start=1):
        if it > budget:
            rest = [_label(b, g) for b, g in candidates[it - 1:]]
            journal.add("tpu-kernel-development", "decision",
                        f"budget of {budget} iterations reached; not tried: {rest}")
            break
        label = _label(br, bug)
        h = journal.add("kernel-worker", "hypothesis",
                        f"{label} matches the base kernel within atol {atol}, rtol {rtol} and "
                        f"beats the best so far without leaving the 32 MiB scoped VMEM limit")
        it_dir = work / f"iter{it}"
        it_dir.mkdir(parents=True, exist_ok=True)
        # 1. Test parity against the base kernel.
        cand = blocked_fused_rmsnorm_swiglu(*inputs, block_rows=br, bug=bug).float()
        err = (cand - ref).abs()
        ok_elems = err <= atol + rtol * ref.abs()
        parity = "PASS" if bool(ok_elems.all()) else "FAIL"
        max_rel = err.max().item() / max(ref.abs().max().item(), 1e-6)
        parity_file = it_dir / "parity.json"
        parity_file.write_text(json.dumps({"candidate": label, "verdict": parity, "atol": atol,
                                           "rtol": rtol, "max_abs": err.max().item(),
                                           "max_rel": max_rel,
                                           "elements_outside": int((~ok_elems).sum())}, indent=2))
        journal.add("kernel-worker", "experiment",
                    f"run {label} on the served shape and compare with base_kernel.computation",
                    parent=h["id"])
        row = {"iteration": it, "block_rows": br, "bug": bug, "label": label, "parity": parity,
               "max_rel": max_rel, "vmem_mib": None, "fits": None, "grid_steps": None,
               "decision": "reject", "reason": "", "latency_ms": None}
        evidence = [str(parity_file)]
        if parity == "FAIL":
            row["reason"] = f"parity FAIL (max_rel {max_rel:.1%}); not measured"
        else:
            # 2. Measure (CPU proxy): the modelled VMEM plan and grid steps.
            plan = s1.plan_pallas_tiles(rows, hidden, inter, torch.bfloat16, block_rows=br)
            plan_file = it_dir / "tile_plan.json"
            plan_file.write_text(json.dumps(dataclasses.asdict(plan), indent=2))
            evidence.append(str(plan_file))
            fits = plan.aligned and plan.vmem_bytes <= wf.V7X_SCOPED_VMEM_BYTES
            grid = rows // plan.block_rows
            row.update(vmem_mib=plan.vmem_mib, fits=fits, grid_steps=grid)
            # 3. Accept or reject.
            if not fits:
                row["reason"] = f"VMEM {plan.vmem_mib:.1f} MiB > 32 MiB scoped limit"
            elif best is not None and grid >= best["grid_steps"]:
                row["reason"] = f"no gain: {grid} grid steps vs best {best['grid_steps']}"
            else:
                row["decision"] = "accept"
                row["reason"] = f"fits ({plan.vmem_mib:.1f} MiB), {grid} grid steps: new best"
                best = row
        journal.add("kernel-worker", "result", row["reason"], parent=h["id"],
                    verdict="supported" if row["decision"] == "accept" else "refuted",
                    evidence=evidence,
                    metrics={k: row[k] for k in ("max_rel", "vmem_mib", "grid_steps")
                             if row[k] is not None})
        table.append(row)
    if best:
        journal.add("tpu-kernel-development", "decision",
                    f"keep {best['label']}; latency and speedup need the TPU autotune sweep")
    say(f"{'iter':>4}  {'candidate':<36} {'parity':<6} {'VMEM MiB':>8} {'grid':>4}  decision")
    for r in table:
        vm = f"{r['vmem_mib']:8.1f}" if r["vmem_mib"] is not None else f"{'-':>8}"
        gr = f"{r['grid_steps']:>4}" if r["grid_steps"] is not None else f"{'-':>4}"
        say(f"{r['iteration']:>4}  {r['label']:<36} {r['parity']:<6} {vm} {gr}  "
            f"{r['decision'].upper()}: {r['reason']}")
    say(f"kept: {best['label'] if best else 'nothing'}; latency: TPU only; "
        f"journal {work / 'journal.jsonl'} ({len(journal.entries)} entries)")
    return {"table": table, "best": best, "budget": budget, "journal": list(journal.entries),
            "journal_path": str(work / "journal.jsonl"), "shape": (rows, hidden, inter)}


# --------------------------------------------------------------------------- #
# The gated pipeline                                                           #
# --------------------------------------------------------------------------- #

def _schema_gate(break_schema: bool) -> GateResult:
    rows = wf.validate_requests(verbose=False)
    if break_schema:
        bad = json.loads((AGENT_DIR / "requests" / "05-kernel-request.json").read_text())
        bad["input_language"] = "cuda"  # refused by design: a CUDA kernel goes in reference_paths
        validator, errors = wf.validate(bad, wf.load_schema("kernel-request.json"))
        rows.append({"file": "05-kernel-request.json with input_language='cuda'",
                     "schema": "kernel-request.json", "validator": validator, "errors": errors})
    bad = [r for r in rows if r["errors"]]
    evidence = [r["file"] for r in rows]
    if bad:
        first = bad[0]
        return GateResult("schema", "fail", f"{first['file']}: {first['errors'][0]}", evidence)
    validators = ", ".join(sorted({r["validator"] for r in rows}))
    return GateResult("schema", "pass", f"{len(rows)}/{len(rows)} payloads valid ({validators})",
                      evidence)


def _parity_gate(out: Path, break_parity: str | None) -> tuple[GateResult, dict[str, Any]]:
    import torch  # noqa: PLC0415
    s1 = wf.load_sample("s1")
    torch.manual_seed(0)
    block = s1.TinyTransformerBlock(256, 4).eval()
    x = torch.randn(2, 32, 256)
    ref = wf.capture_modules(block, x, torch.float32)
    cand = wf.module_parity(ref, wf.capture_modules(block, x, torch.bfloat16, inject=break_parity))
    control = wf.module_parity(ref, wf.capture_modules(block, x, torch.bfloat16,
                                                       inject=NEGATIVE_CONTROL[0],
                                                       scale=NEGATIVE_CONTROL[1]))
    path = out / "parity" / "parity_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"candidate": cand, "negative_control": control,
              "injected": break_parity, "parity_verdict": cand["verdict"]}
    path.write_text(json.dumps(report, indent=2, default=float))
    worst = max(cand["rows"], key=lambda r: r["max_rel"])
    if control["verdict"] != "FAIL":
        return GateResult("parity", "fail", "negative control (fc1 x1.10) did not fail: "
                          "this gate cannot fail", [str(path)]), report
    if cand["verdict"] == "FAIL":
        detail = (f"FAIL, first breach {cand['first_breach']} "
                  f"(max_rel {next(r for r in cand['rows'] if r['module'] == cand['first_breach'])['max_rel']:.2%}); "
                  f"output-only check: {cand['output_only_verdict']}")
        return GateResult("parity", "fail", detail, [str(path)]), report
    return GateResult("parity", "pass", f"PASS, worst module {worst['module']} "
                      f"{worst['max_rel']:.2%} < 5%; negative control FAIL as it must",
                      [str(path)]), report


def _artifact_gate(out: Path) -> GateResult:
    prof = wf.step_profile(out, verbose=False)
    files = [Path(prof["log_dir"]) / f if not Path(f).is_absolute() else Path(f) for f in prof["files"]]
    existing = [str(f) for f in files if f.is_file() and f.stat().st_size > 0]
    if not existing:
        return GateResult("artifact", "fail", f"trace listed {len(files)} file(s), none exists on disk")
    return GateResult("artifact", "pass", f"{len(existing)} trace file(s) exist and are non-empty",
                      existing)


def _roofline_gate(out: Path) -> GateResult:
    r = wf.step_roofline(out, verbose=False)
    res = r["result"]
    v7 = [p for p in r["points"] if p["rows"] == 2048 and p["kind"] == "fused"
          and p["chip"].startswith("TPU v7")]
    if r["result_errors"] or res.get("provenance") != "modeled":
        return GateResult("roofline", "fail", f"result invalid: {r['result_errors']}")
    if not v7 or v7[0]["bound"] != "compute":
        return GateResult("roofline", "fail", "the fused prefill point does not clear the ridge")
    return GateResult("roofline", "pass", res["summary"], res["artifacts"])


def run_pipeline(out: Path, break_parity: str | None = None, break_schema: bool = False,
                 claim: Claim | None = None, verbose: bool = True) -> dict[str, Any]:
    """Runs the gates in order and stops at the first that fails.

    Stages after a failed gate are reported as skipped. A speed claim, when
    given, is still classified, with gates_passed=False, so you can see that a
    faster result that failed a gate is inadmissible rather than a win.
    """
    say = print if verbose else (lambda *a, **k: None)
    out.mkdir(parents=True, exist_ok=True)
    gates: list[GateResult] = []
    extra: dict[str, Any] = {}
    blocked_by: str | None = None

    def _skip(name: str) -> None:
        gates.append(GateResult(name, "skipped", f"blocked by the {blocked_by} gate"))

    stages = (
        ("schema", lambda: _schema_gate(break_schema)),
        ("parity", lambda: _parity_gate(out, break_parity)),
        ("artifact", lambda: _artifact_gate(out)),
        ("roofline", lambda: _roofline_gate(out)),
        ("kernel", lambda: _kernel_gate(out, extra)),
    )
    for name, fn in stages:
        if blocked_by:
            _skip(name)
            continue
        res = fn()
        if isinstance(res, tuple):
            res, extra[name] = res
        gates.append(res)
        if res.status == "fail":
            blocked_by = name

    gates_passed = blocked_by is None
    if claim is None:
        gates.append(GateResult("performance", "not run",
                                "no speed claim given; latency is measured on a TPU only"))
        verdict = None
    else:
        verdict, delta = wf.noise_floor_verdict(
            claim.candidate, claim.baseline, claim.direction, claim.noise_floor_pct,
            gates_passed=gates_passed, replicates=claim.replicates,
            required_replicates=claim.required_replicates)
        detail = (f"claim {claim.candidate:g} vs {claim.baseline:g} {claim.unit} "
                  f"({delta:+.1f}%), {claim.replicates}/{claim.required_replicates} replicates, "
                  f"noise floor {claim.noise_floor_pct:g}%: {verdict}")
        gates.append(GateResult("performance", "pass" if verdict == "win" else "fail", detail))
        if verdict != "win" and blocked_by is None:
            blocked_by = "performance"

    if blocked_by:
        decision = f"REJECT: blocked at the {blocked_by} gate"
    elif claim is None:
        decision = "ACCEPT for correctness; no speed claim to judge"
    else:
        decision = "ACCEPT: correct, and faster beyond the noise floor"
    accepted = blocked_by is None

    say(f"{'gate':<12} {'status':<8} detail")
    for g in gates:
        say(f"{g.name:<12} {g.status:<8} {g.detail}")
    say(f"decision: {decision}")
    summary = {"accepted": accepted, "decision": decision, "blocked_by": blocked_by,
               "claim_verdict": verdict, "gates": [dataclasses.asdict(g) for g in gates]}
    (out / "gates.json").write_text(json.dumps(summary, indent=2, default=str))
    summary["extra"] = extra
    return summary


def _kernel_gate(out: Path, extra: dict[str, Any]) -> GateResult:
    hc = hill_climb(out, verbose=False)
    extra["hill_climb"] = hc
    n = len(hc["table"])
    if not hc["best"]:
        return GateResult("kernel", "fail", f"{n}/{hc['budget']} iterations, nothing accepted",
                          [hc["journal_path"]])
    rejected = sum(r["decision"] == "reject" for r in hc["table"])
    return GateResult("kernel", "pass", f"{n}/{hc['budget']} iterations, kept {hc['best']['label']}, "
                      f"{rejected} rejected; latency TPU only", [hc["journal_path"]])


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def cpu_smoke(out: Path) -> bool:
    """Three runs whose outcomes are known in advance; True when all three come out right."""
    print("== clean run, with the illustrative claim (1000 -> 1150 output tok/s, 3 replicates) ==")
    clean = run_pipeline(out / "clean", claim=EXAMPLE_CLAIM)
    print("\n== broken parity: fc1 weight x1.10 in the candidate, same claim ==")
    broken = run_pipeline(out / "broken_parity", break_parity="fc1", claim=EXAMPLE_CLAIM)
    print("\n== schema drift: kernel request with input_language 'cuda' ==")
    drift = run_pipeline(out / "broken_schema", break_schema=True)
    ok = (clean["accepted"] and broken["blocked_by"] == "parity"
          and broken["claim_verdict"] == "invalid" and drift["blocked_by"] == "schema")
    print(f"\ncpu-smoke: {'OK' if ok else 'FAILED'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cpu-smoke", action="store_true",
                    help="clean run accepted, broken parity and broken schema blocked")
    ap.add_argument("--break-parity", choices=wf.MODULES, default=None,
                    help="scale this module's weight by 1.10 in the candidate")
    ap.add_argument("--break-schema", action="store_true",
                    help="validate a kernel request with input_language 'cuda'")
    ap.add_argument("--claim", nargs=3, type=float, metavar=("BASELINE", "CANDIDATE", "REPLICATES"),
                    help="a claimed speed result to judge (higher is better)")
    ap.add_argument("--noise-floor-pct", type=float, default=2.0)
    ap.add_argument("--required-replicates", type=int, default=3)
    ap.add_argument("--hill-climb", action="store_true", help="run only the bounded kernel loop")
    ap.add_argument("--out", default=None, help="artifact directory (default: a temp dir)")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="ch26-gates-"))
    if args.cpu_smoke:
        return 0 if cpu_smoke(out) else 1
    if args.hill_climb:
        hc = hill_climb(out)
        return 0 if hc["best"] else 1
    claim = None
    if args.claim:
        claim = Claim(args.claim[0], args.claim[1], int(args.claim[2]),
                      required_replicates=args.required_replicates,
                      noise_floor_pct=args.noise_floor_pct)
    res = run_pipeline(out, break_parity=args.break_parity, break_schema=args.break_schema,
                       claim=claim)
    print(f"artifacts: {out}")
    return 0 if res["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())

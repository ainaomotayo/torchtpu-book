#!/usr/bin/env python3
"""Render a benchmark report (Markdown) from a JSON spec in which every field names its source
(book chapter 24).

A performance number is defensible when a reader can see what was run, on what, with which
software, how it was timed, what was left out, and where each of those facts came from. The spec
is that list. Each field is ``{"value": ..., "source": "..."}``; a field whose value is unknown is
``{"value": null, "source": "not stated: why"}`` and is listed under Gaps. A field with no source
is an error, and so is a missing required field: the report refuses to render a number whose
provenance it cannot print.

The report computes the results itself, reusing earlier chapters' code rather than restating it:

* steady-state statistics with ``steady_state`` from ``bench.py`` (nearest-rank percentiles from
  chapter 21's ``slo_check.py``);
* MFU with chapter 16's ``mfu`` (6N) from ``code/ch16_case_study/mfu.py``, or chapter 14's ``mfu``
  (``code/ch14_fsdp/fsdp_memory.py``) when the spec gives FLOPs per token on another convention;
* the compute floor, FLOPs per step over peak, with chapter 2's ``estimate``
  (``code/ch02_rooflines/roofline.py``; the HBM term is left at 0 because the spec counts FLOPs only);
* serving percentiles and the SLO verdict with chapter 21's ``slo_check.evaluate``, and goodput with
  ``bench.goodput``.

It also flags what TorchTPU perflab and the vLLM-TorchTPU gates would flag: fewer than 10 steady steps (TorchTPU
perflab times 10 post-warm-up steps by default), one run only (no run-to-run variance), an MFU above
1 (perflab's ``check_utilization``: the FLOPs or the step time are wrong), and throughput that
includes compiling steps.

Usage:
  python code/ch24_evidence/report.py --cpu-smoke            # renders both examples, checks them
  python code/ch24_evidence/report.py SPEC.json [-o OUT.md]  # your own run
Exit status 0 when the spec is complete, 1 when it has errors, 2 on unreadable input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  (same directory)

slo_check = bench.slo_check
mfu16 = bench._load("ch16_mfu", CODE / "ch16_case_study" / "mfu.py")
fsdp_memory = sys.modules["ch14_fsdp_memory"]          # loaded by chapter 16's mfu.py
roofline = bench._load("ch02_roofline", CODE / "ch02_rooflines" / "roofline.py")

EXAMPLES = HERE / "examples"
PERFLAB_POST_WARMUP_STEPS = 10  # torch_tpu perflab/measure.py, flag post_warmup_steps

REQUIRED = {
    "training": {
        "workload": ["model", "step", "tokens_per_step", "precision", "compile"],
        "hardware": ["accelerator", "topology", "rate_unit"],
        "software": ["versions"],
        "method": ["timer", "excluded", "repetitions", "timings"],
        "efficiency": ["convention", "peak_flops"],
    },
    "serving": {
        "workload": ["model", "dataset", "isl_osl", "concurrency"],
        "hardware": ["accelerator", "topology"],
        "software": ["versions"],
        "method": ["client", "excluded", "repetitions", "records", "duration_s"],
        "slo": ["ttft_ms", "tpot_ms", "quantile"],
    },
}
TITLES = {"workload": "Workload", "hardware": "Hardware", "software": "Software",
          "method": "Method", "efficiency": "FLOP convention and peak", "slo": "SLO",
          "published": "Published claim", "correctness": "Correctness"}


def validate(spec: dict) -> tuple[list[str], list[str]]:
    """Return (errors, gaps). Errors block the report; gaps are unknown values with a reason."""
    errors, gaps = [], []
    kind = spec.get("kind")
    if kind not in REQUIRED:
        return [f"kind must be one of {sorted(REQUIRED)}"], []
    for section, names in REQUIRED[kind].items():
        for name in names:
            if name not in spec.get(section, {}):
                errors.append(f"{section}.{name}: missing")
    for section in TITLES:
        for name, f in spec.get(section, {}).items():
            if not isinstance(f, dict) or not str(f.get("source", "")).strip():
                errors.append(f"{section}.{name}: no source")
            elif f.get("value") is None and "values" not in f:
                gaps.append(f"{section}.{name}: {f['source']}")
    eff = spec.get("efficiency", {})
    if kind == "training" and "params" not in eff and "flops_per_token" not in eff:
        errors.append("efficiency: give params (6N) or flops_per_token")
    return errors, gaps


def _v(spec: dict, section: str, name: str):
    return spec[section][name]["value"]


def _fmt_value(f: dict) -> str:
    if "values" in f:
        return ", ".join(f"{x:g}" for x in f["values"]) + f" {f.get('unit', '')}".rstrip()
    v = f.get("value")
    if v is None:
        return "**not stated**"
    if isinstance(v, float) and v >= 1e6:
        return f"{v:.4g}" + (f" per {f['per']}" if "per" in f else "")
    if isinstance(v, (int, float)):
        return f"{v:,}" + (f" per {f['per']}" if "per" in f else "")
    return str(v)


def _section_table(spec: dict, section: str) -> list[str]:
    rows = [f"### {TITLES[section]}", "", "| Field | Value | Source |", "| :- | :- | :- |"]
    for name, f in spec[section].items():
        val = _fmt_value(f).replace("|", "\\|")
        src = str(f["source"]).replace("|", "\\|")
        rows.append(f"| {name.replace('_', ' ')} | {val} | {src} |")
    return rows + [""]


def training_results(spec: dict) -> tuple[list[tuple[str, str, str]], list[str], dict]:
    t = spec["method"]["timings"]
    times, warmup, unit = t["values"], int(t["warmup"]), t.get("unit", "s")
    scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6}[unit]
    secs = [x * scale for x in times]
    st = bench.steady_state(secs, warmup)
    tokens = _v(spec, "workload", "tokens_per_step")
    per = spec["workload"]["tokens_per_step"].get("per", "step")
    tps = tokens / st["mean"]
    naive = bench.naive_throughput(secs, tokens)
    eff = spec["efficiency"]
    peak = _v(spec, "efficiency", "peak_flops")
    if "flops_per_token" in eff:
        fpt = _v(spec, "efficiency", "flops_per_token")
        mfu = fsdp_memory.mfu(tps, fpt, peak)
        how_mfu = "chapter 14 mfu(): tokens/s x FLOPs per token / peak"
    else:
        fpt = 6 * _v(spec, "efficiency", "params")
        mfu = mfu16.mfu(tps, _v(spec, "efficiency", "params"), peak)
        how_mfu = "chapter 16 mfu(): tokens/s x 6N / peak"
    floor = roofline.estimate(fpt * tokens, 0.0, peak, 1.0).t_math
    rows = [
        ("steady steps (n)", f"{st['n']} (dropped {warmup} warm-up)", "bench.steady_state"),
        ("step time p50 / p90 / p99", f"{st['p50']:.3f} / {st['p90']:.3f} / {st['p99']:.3f} s",
         "nearest-rank, steady window"),
        ("step time mean ± std", f"{st['mean']:.3f} ± {st['std']:.3f} s (cv {st['cv']:.2%})",
         "steady window, sample std"),
        (f"throughput per {per}", f"{tps:,.0f} tokens/s", "tokens per step / mean steady step"),
        ("throughput, stopwatch over all steps", f"{naive:,.0f} tokens/s ({naive / tps - 1:+.1%})",
         "includes the warm-up steps: do not report"),
        (f"MFU per {per}", f"{mfu:.1%}", how_mfu),
        ("compute floor", f"{floor:.2f} s per step; measured mean is {st['mean'] / floor:.2f}x",
         "chapter 2 estimate(): model FLOPs per step / peak"),
    ]
    flags = []
    if st["n"] < PERFLAB_POST_WARMUP_STEPS:
        flags.append(f"only {st['n']} steady steps; perflab times {PERFLAB_POST_WARMUP_STEPS} by default")
    if warmup == 0:
        flags.append("no warm-up excluded: the first step of a compiled program compiles")
    if mfu > 1:
        flags.append(f"MFU {mfu:.2f} > 1: the FLOPs or the step time are wrong (perflab check_utilization)")
    return rows, flags, {"steady": st, "tps": tps, "naive_tps": naive, "mfu": mfu, "floor_s": floor}


def serving_results(spec: dict, base: Path) -> tuple[list[tuple[str, str, str]], list[str], dict]:
    path = (base / _v(spec, "method", "records")).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    recs = data["requests"] if isinstance(data, dict) else data
    ttft, tpot = slo_check.load_records(path)
    q = int(_v(spec, "slo", "quantile"))
    s_ttft, s_tpot = _v(spec, "slo", "ttft_ms"), _v(spec, "slo", "tpot_ms")
    rep = slo_check.evaluate(ttft, tpot, ttft_slo_ms=s_ttft, tpot_slo_ms=s_tpot, quantile=q)
    dur = _v(spec, "method", "duration_s")
    gp = bench.goodput(recs, dur, s_ttft, s_tpot)
    out_tok = sum(int(r.get("completion_tokens", 0)) for r in recs)
    rows = [
        ("requests", f"{rep.n_requests} ({rep.n_tpot} with a TPOT)", "chapter 21 load_records"),
        ("TTFT p50 / p90 / p99", " / ".join(f"{rep.ttft_ms[k]:.0f}" for k in (50, 90, 99)) + " ms",
         "nearest-rank"),
        ("TPOT p50 / p90 / p99", " / ".join(f"{rep.tpot_ms[k]:.1f}" for k in (50, 90, 99)) + " ms",
         "nearest-rank; requests with under 2 tokens left out"),
        (f"SLO at p{q}", f"{'met' if rep.meets_slo else 'BREACHED'} (s_raw {rep.s_raw:.2f})",
         "chapter 21 evaluate(): max(TTFT/S_ttft, TPOT/S_tpot)"),
        ("throughput", f"{gp['throughput_rps']:.2f} req/s, {out_tok / dur:,.0f} output tokens/s",
         "completed requests / duration"),
        ("goodput", f"{gp['goodput_rps']:.2f} req/s ({gp['fraction']:.1%} of requests within both SLOs)",
         "bench.goodput(): per request, TTFT and TPOT both within SLO"),
    ]
    flags = [f"the SLO is judged at p{q}; p99 TTFT is {rep.ttft_ms[99] / rep.ttft_ms[q]:.2f}x p{q}"]
    return rows, flags, {"slo": rep, "goodput": gp}


def render(spec: dict, base: Path = EXAMPLES) -> tuple[str, dict]:
    errors, gaps = validate(spec)
    if errors:
        raise ValueError("spec is incomplete:\n  " + "\n  ".join(errors))
    if spec["kind"] == "training":
        rows, flags, numbers = training_results(spec)
    else:
        rows, flags, numbers = serving_results(spec, base)
    reps = str(spec["method"]["repetitions"].get("value") or "")
    if "one" in reps.lower() or reps.strip() == "1":
        flags.append("one run: run-to-run variance unknown, so a difference under 5% cannot be called")
    lines = [f"# Benchmark report: {spec['title']}", ""]
    if spec.get("note"):
        lines += [f"> {spec['note']}", ""]
    lines += ["## Results", "", "| Metric | Value | How it was computed |", "| :- | :- | :- |"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows] + [""]
    lines += ["## Provenance", ""]
    for section in TITLES:
        if section in spec:
            lines += _section_table(spec, section)
    lines += ["## Gaps and flags", ""]
    lines += [f"- Gap: {g}" for g in gaps] + [f"- Flag: {f}" for f in flags]
    if not gaps and not flags:
        lines.append("- None.")
    numbers.update({"gaps": gaps, "flags": flags})
    return "\n".join(lines) + "\n", numbers


def cpu_smoke() -> int:
    ok = True
    md, num = render(json.loads((EXAMPLES / "glimmer_training.json").read_text()))
    print(md)
    ok &= abs(num["tps"] - 2395) < 2 and abs(num["mfu"] - 0.330) < 0.002
    ok &= abs(num["floor_s"] - 5.648) < 0.01 and len(num["gaps"]) == 2
    md2, num2 = render(json.loads((EXAMPLES / "serving_synthetic.json").read_text()))
    print(md2)
    ok &= num2["slo"].meets_slo and 0 < num2["goodput"]["fraction"] <= 1
    bad = json.loads((EXAMPLES / "glimmer_training.json").read_text())
    bad["hardware"]["topology"]["source"] = ""
    del bad["method"]["timer"]
    errs, _ = validate(bad)
    print("A spec with an unsourced field and a missing one is refused:")
    print("\n".join(f"  {e}" for e in errs))
    ok &= errs == ["method.timer: missing", "hardware.topology: no source"]
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spec", nargs="?", help="JSON spec (see examples/)")
    ap.add_argument("-o", "--out", help="write the Markdown here instead of stdout")
    ap.add_argument("--cpu-smoke", action="store_true", help="render and check both examples")
    a = ap.parse_args(argv)
    if a.cpu_smoke:
        return cpu_smoke()
    if not a.spec:
        ap.error("give a spec file or --cpu-smoke")
    try:
        path = Path(a.spec)
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        md, _ = render(spec, path.resolve().parent)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

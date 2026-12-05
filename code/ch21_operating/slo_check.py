#!/usr/bin/env python3
"""Check a benchmark's TTFT and TPOT percentiles against latency SLOs, the way chapter 21 reads them.

Input: a JSON file of per-request records, either a list or an object with a "requests" list. Each
record carries TTFT and TPOT in milliseconds (`ttft_ms`, `tpot_ms`, as chapter 19's
`agentic_client.py run --json` writes) or in seconds (`ttft_s`, `tpot_s`, as chapter 18's client
measures). A TPOT of 0, or a record with `completion_tokens` (or `tokens`) below 2, has no
inter-token interval and is left out of the TPOT percentiles, as chapter 18's client does.

Output: p50, p90 and p99 of TTFT and TPOT (nearest-rank percentiles, as in chapter 18), the SLO
verdict at the chosen quantile, and the saturation ratio the llm-d SLO-aware autoscaler would form
from the same two percentiles:

    s_raw = max(P90 TTFT / S_ttft, P90 TPOT / S_tpot)      (https://llm-d.ai/docs/architecture/autoscaling/slo-aware-keda)

`s_raw < 1` means the tail is within SLO, `> 1` means it is breached. With `--replicas N` the script
also prints the replica count that autoscaler's control law asks for at that saturation
(`desired_replicas`). The defaults, 3 s P90 TTFT and 100 ms P90 TPOT, are the example SLO pair of the
llm-d SLO-aware autoscaling guide; set your own.

Usage:
  python code/ch21_operating/slo_check.py --cpu-smoke
  python code/ch21_operating/slo_check.py results.json --ttft-slo-ms 3000 --tpot-slo-ms 100
  python code/ch21_operating/slo_check.py results.json --replicas 4 --ready 4

Exit status 0 when the SLO is met at the chosen quantile, 1 when it is breached, 2 on bad input.
No TPU is needed: the TPU path is running it on the JSON a benchmark against your TPU deployment
wrote.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"

# https://llm-d.ai/docs/operations/autoscaling/slo-aware: "keep P90 time-to-first-token under 3 s and P90
# time-per-output-token under 100 ms"; tunables table: 3000 ms / 100 ms, P90.
DEFAULT_TTFT_SLO_MS = 3000.0
DEFAULT_TPOT_SLO_MS = 100.0
DEFAULT_QUANTILE = 90.0
# https://llm-d.ai/docs/architecture/autoscaling/slo-aware-keda: theta_up = 0.55, theta_dn = 0.40, clamp C = 2.0
THETA_UP = 0.55
THETA_DN = 0.40
CLAMP = 2.0


def percentile(xs: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100] (the same rule as chapter 18's client)."""
    s = sorted(xs)
    if not s:
        raise ValueError("no values")
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))
    return s[k]


def _ms(rec: dict, key: str) -> float | None:
    if f"{key}_ms" in rec and rec[f"{key}_ms"] is not None:
        return float(rec[f"{key}_ms"])
    if f"{key}_s" in rec and rec[f"{key}_s"] is not None:
        return float(rec[f"{key}_s"]) * 1e3
    return None


def load_records(path: Path) -> tuple[list[float], list[float]]:
    """Return (ttft_ms, tpot_ms) lists from a per-request JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    recs = data.get("requests") if isinstance(data, dict) else data
    if not isinstance(recs, list) or not recs:
        raise ValueError(f"{path}: expected a non-empty list of per-request records")
    ttft, tpot = [], []
    for i, r in enumerate(recs):
        t = _ms(r, "ttft")
        if t is None:
            raise ValueError(f"{path}: record {i} has no ttft_ms or ttft_s")
        ttft.append(t)
        tokens = r.get("completion_tokens", r.get("tokens"))
        p = _ms(r, "tpot")
        if p is not None and p > 0 and (tokens is None or tokens >= 2):
            tpot.append(p)
    return ttft, tpot


@dataclasses.dataclass
class SloReport:
    n_requests: int
    n_tpot: int
    ttft_ms: dict[int, float]
    tpot_ms: dict[int, float]
    quantile: float
    ttft_slo_ms: float
    tpot_slo_ms: float

    @property
    def ttft_at_q(self) -> float:
        return self.ttft_ms[int(self.quantile)]

    @property
    def tpot_at_q(self) -> float:
        return self.tpot_ms[int(self.quantile)]

    @property
    def s_raw(self) -> float:
        """max(TTFT_q / S_ttft, TPOT_q / S_tpot): below 1 the tail is within SLO."""
        return max(self.ttft_at_q / self.ttft_slo_ms, self.tpot_at_q / self.tpot_slo_ms)

    @property
    def meets_slo(self) -> bool:
        return self.s_raw <= 1.0

    def lines(self) -> list[str]:
        q = int(self.quantile)
        out = [f"{self.n_requests} requests ({self.n_tpot} with a TPOT)",
               f"           p50        p90        p99      SLO at p{q}",
               f"TTFT ms  {self.ttft_ms[50]:9.1f}  {self.ttft_ms[90]:9.1f}  {self.ttft_ms[99]:9.1f}"
               f"   {self.ttft_slo_ms:9.1f}  {'ok' if self.ttft_at_q <= self.ttft_slo_ms else 'BREACH'}",
               f"TPOT ms  {self.tpot_ms[50]:9.1f}  {self.tpot_ms[90]:9.1f}  {self.tpot_ms[99]:9.1f}"
               f"   {self.tpot_slo_ms:9.1f}  {'ok' if self.tpot_at_q <= self.tpot_slo_ms else 'BREACH'}",
               f"saturation s_raw = max({self.ttft_at_q:.0f}/{self.ttft_slo_ms:.0f}, "
               f"{self.tpot_at_q:.1f}/{self.tpot_slo_ms:.0f}) = {self.s_raw:.2f}"
               f"  ->  {'within SLO' if self.meets_slo else 'SLO breached'}"]
        return out


def evaluate(ttft: Sequence[float], tpot: Sequence[float], *, ttft_slo_ms: float = DEFAULT_TTFT_SLO_MS,
             tpot_slo_ms: float = DEFAULT_TPOT_SLO_MS, quantile: float = DEFAULT_QUANTILE) -> SloReport:
    if int(quantile) not in (50, 90, 99):
        raise ValueError("quantile must be 50, 90 or 99")
    if not tpot:
        raise ValueError("no request produced two or more tokens; TPOT is undefined")
    qs = (50, 90, 99)
    return SloReport(len(ttft), len(tpot), {q: percentile(ttft, q) for q in qs},
                     {q: percentile(tpot, q) for q in qs}, quantile, ttft_slo_ms, tpot_slo_ms)


def desired_replicas(s: float, n: int, r: int, theta_up: float = THETA_UP,
                     theta_dn: float = THETA_DN) -> int:
    """The SLO-aware control law, as written in https://llm-d.ai/docs/architecture/autoscaling/slo-aware-keda.

    s: smoothed saturation; n: provisioned replicas; r: ready replicas.
      s > theta_up : n + ceil(n * (s * c / theta_up - 1)), with in-flight credit c = r / n when
                     0 < r < n, else 1 (scale up, credited)
      s < theta_dn : n - floor(n * (1 - s / theta_dn))   (scale down, uncredited)
      otherwise    : n                                   (hysteresis band)
    The KEDA-generated HPA then clips the result to [minReplicaCount, maxReplicaCount] and applies
    its rate limits and stabilization windows. As written, a heavily credited ask on the scale-up
    branch can come out below n; the HPA's scale-down window (max over 180 s in the guide) is what
    keeps such a dip from shedding warming pods.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if s > theta_up:
        c = r / n if 0 < r < n else 1.0
        return n + math.ceil(n * (s * c / theta_up - 1))
    if s < theta_dn:
        return n - math.floor(n * (1 - s / theta_dn))
    return n


def check_file(path: Path, **kw) -> SloReport:
    ttft, tpot = load_records(path)
    return evaluate(ttft, tpot, **kw)


def cpu_smoke() -> int:
    ok = True
    for name, expect in (("bench_healthy.json", True), ("bench_breach.json", False)):
        rep = check_file(FIXTURES / name)
        print(f"== {name} (synthetic)")
        print("\n".join(rep.lines()))
        d = desired_replicas(min(rep.s_raw, CLAMP), 4, 4)
        print(f"SLO-aware control law at n = 4 ready replicas: asks for {d}")
        good = rep.meets_slo == expect
        print(f"expected {'within SLO' if expect else 'breach'}: {'yes' if good else 'NO'}\n")
        ok &= good
    # Hand checks of the control law (see tests/ch21/test_slo_check.py for the arithmetic).
    ok &= desired_replicas(0.8, 4, 4) == 6
    ok &= desired_replicas(0.30, 8, 8) == 6
    ok &= desired_replicas(0.50, 5, 5) == 5
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="?", help="per-request JSON (list, or {'requests': [...]})")
    ap.add_argument("--cpu-smoke", action="store_true", help="check the two synthetic fixtures")
    ap.add_argument("--ttft-slo-ms", type=float, default=DEFAULT_TTFT_SLO_MS)
    ap.add_argument("--tpot-slo-ms", type=float, default=DEFAULT_TPOT_SLO_MS)
    ap.add_argument("--quantile", type=float, default=DEFAULT_QUANTILE, choices=(50.0, 90.0, 99.0))
    ap.add_argument("--replicas", type=int, help="provisioned replicas, to print the control law's ask")
    ap.add_argument("--ready", type=int, help="ready replicas (default: --replicas)")
    a = ap.parse_args(argv)
    if a.cpu_smoke:
        return cpu_smoke()
    if not a.results:
        ap.error("give a results JSON file or --cpu-smoke")
    try:
        rep = check_file(Path(a.results), ttft_slo_ms=a.ttft_slo_ms, tpot_slo_ms=a.tpot_slo_ms,
                         quantile=a.quantile)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print("\n".join(rep.lines()))
    if a.replicas:
        r = a.ready if a.ready is not None else a.replicas
        s = min(rep.s_raw, CLAMP)
        print(f"SLO-aware control law at n = {a.replicas}, r = {r}, s = {s:.2f}: asks for "
              f"{desired_replicas(s, a.replicas, r)} (before the HPA's bounds and rate limits)")
    return 0 if rep.meets_slo else 1


if __name__ == "__main__":
    sys.exit(main())

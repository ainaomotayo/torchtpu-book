#!/usr/bin/env python3
"""Check the PromQL queries chapter 21 recommends against what the llm-d docs define.

Reads `promql.md` (one query per ```promql block, each starting with `# Qnn  title` and naming its
source in `# source:` lines) and checks every query:

* it is non-empty and its (), {} and [] balance outside string literals;
* every metric it names appears in `metrics_allowlist.txt`, a list built from the llm-d docs by the
  grep documented in that file (histogram `_bucket`, `_sum` and `_count` series map to their base
  name; `up` is allowed as Prometheus' own scrape-health series, which the TPU page queries);
* `histogram_quantile` is applied to an aggregation that keeps `le` (the PromQL reference's rule);
* no aggregation operator (`sum`, `max`, ...) is called with two arguments: `max(a, b)` is not
  PromQL, two series are combined with `or` or a binary operator instead;
* no Grafana variable (`$namespace`, `$__rate_interval`) is left in.

This is a static check, not a full PromQL parser: it catches the mistakes that make a copied query
fail or silently return nothing. `--prometheus URL` additionally runs each query against a live
Prometheus HTTP API and reports how many series came back, which is the check that matters once
the stack is deployed.

Usage:
  python code/ch21_operating/check_queries.py --cpu-smoke
  python code/ch21_operating/check_queries.py [promql.md]
  python code/ch21_operating/check_queries.py --prometheus http://localhost:9090
  LLM_D_DOCS_DIR=/path/to/llm-d-docs python code/ch21_operating/check_queries.py --rebuild-allowlist

`--rebuild-allowlist [DIR]` regenerates the committed `metrics_allowlist.txt` from a local copy of
the llm-d operations and autoscaling pages (https://llm-d.ai/docs/operations/... and
https://llm-d.ai/docs/architecture/autoscaling/...), saved as Markdown with the URL path after
`/docs/` flattened into the file name: https://llm-d.ai/docs/operations/observability/promql is
`llm_d_operations_observability_promql.md`. DIR defaults to the LLM_D_DOCS_DIR environment
variable. Everything else uses the committed allowlist.

No TPU or cluster is needed for the CPU path; `--prometheus` needs a reachable Prometheus.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMQL_MD = HERE / "promql.md"
ALLOWLIST = HERE / "metrics_allowlist.txt"

# The documented grep, run inside $LLM_D_DOCS_DIR (also printed in the allowlist header):
DOCS_DIR_ENV = "LLM_D_DOCS_DIR"
GREP_COMMAND = (
    "grep -ohE '(vllm|sglang|lmcache):[a-z_]+|llm_d_[a-z0-9_]+|"
    "llm_(total_hourly_cost|cost_per_million_tokens|cache_savings_fraction)|"
    "\\b(tensorcore_utilization|memory_bandwidth_utilization|duty_cycle|memory_used|memory_total)\\b' "
    "llm_d_operations*.md llm_d_architecture_autoscaling*.md "
    "| sed -E 's/_(bucket|sum|count)$//' | grep -v '_$' | sort -u"
)
SOURCE_GLOBS = ("llm_d_operations*.md", "llm_d_architecture_autoscaling*.md")
_GREP_RE = re.compile(
    r"(?:vllm|sglang|lmcache):[a-z_]+|llm_d_[a-z0-9_]+|"
    r"llm_(?:total_hourly_cost|cost_per_million_tokens|cache_savings_fraction)|"
    r"(?<![A-Za-z0-9_])(?:tensorcore_utilization|memory_bandwidth_utilization|duty_cycle|memory_used"
    r"|memory_total)(?![A-Za-z0-9_])")
_SUFFIX_RE = re.compile(r"_(?:bucket|sum|count)$")

# Prometheus' own series that the sources query; not defined by llm-d.
BUILTIN_SERIES = {"up"}

AGGREGATIONS = {"sum", "min", "max", "avg", "group", "stddev", "stdvar", "count"}
KEYWORDS = {"by", "without", "on", "ignoring", "group_left", "group_right", "and", "or", "unless",
            "offset", "bool", "inf", "nan", "atan2"}

# Every `# source:` must name an llm-d documentation page.
SOURCE_PREFIX = "https://llm-d.ai/docs/"


def doc_filename(url: str) -> str:
    """The local Markdown file name of an llm-d docs page, as $LLM_D_DOCS_DIR stores it.

    https://llm-d.ai/docs/operations/observability/router-metrics ->
    llm_d_operations_observability_router_metrics.md
    """
    if not url.startswith(SOURCE_PREFIX):
        raise ValueError(f"not an llm-d docs URL: {url}")
    path = url[len(SOURCE_PREFIX):].strip("/")
    return "llm_d_" + re.sub(r"[/-]", "_", path) + ".md"


# ----------------------------------------------------------------------------------------------- #
# Allowlist                                                                                         #
# ----------------------------------------------------------------------------------------------- #


def build_allowlist(src_dir: Path) -> list[str]:
    """The Python form of GREP_COMMAND over the llm-d operations and autoscaling docs in `src_dir`."""
    files = sorted({p for g in SOURCE_GLOBS for p in Path(src_dir).glob(g)})
    if not files:
        raise FileNotFoundError(f"no llm-d docs matching {SOURCE_GLOBS} in {src_dir}")
    names = set()
    for f in files:
        for m in _GREP_RE.finditer(f.read_text(encoding="utf-8")):
            name = _SUFFIX_RE.sub("", m.group(0))
            if not name.endswith("_"):
                names.add(name)
    return sorted(names)


def write_allowlist(names: list[str], path: Path = ALLOWLIST) -> None:
    header = ["# Metric names defined in the llm-d 1.0 docs, one per line.",
              "# Generated by: python code/ch21_operating/check_queries.py --rebuild-allowlist [DIR]",
              "# from the pages under https://llm-d.ai/docs/operations/ and",
              "# https://llm-d.ai/docs/architecture/autoscaling/, saved as Markdown in DIR ($LLM_D_DOCS_DIR).",
              "# Equivalent grep, run inside that directory:",
              f"#   {GREP_COMMAND}"]
    path.write_text("\n".join(header + names) + "\n", encoding="utf-8")


def load_allowlist(path: Path = ALLOWLIST) -> set[str]:
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")}


# ----------------------------------------------------------------------------------------------- #
# Parsing promql.md                                                                                 #
# ----------------------------------------------------------------------------------------------- #


@dataclasses.dataclass
class Query:
    qid: str
    title: str
    sources: list[str]
    text: str
    line: int


def parse_promql_md(text: str) -> list[Query]:
    out = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "```promql":
            start = i + 1
            body = []
            i += 1
            while i < len(lines) and lines[i].strip() != "```":
                body.append(lines[i])
                i += 1
            comments = [b.strip()[1:].strip() for b in body if b.strip().startswith("#")]
            query = " ".join(b.strip() for b in body if b.strip() and not b.strip().startswith("#"))
            qid, title = "", ""
            if comments:
                m = re.match(r"(Q\d+)\s+(.*)", comments[0])
                if m:
                    qid, title = m.group(1), m.group(2)
            sources = [c[len("source:"):].strip() for c in comments if c.startswith("source:")]
            out.append(Query(qid, title, sources, query, start))
        i += 1
    return out


# ----------------------------------------------------------------------------------------------- #
# Static checks                                                                                     #
# ----------------------------------------------------------------------------------------------- #


def strip_strings(q: str) -> str:
    return re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', '""', q)


def balanced(q: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in strip_strings(q):
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def _name_matchers(q: str) -> set[str]:
    """Metric names given as __name__="x" or __name__=~"a|b" inside label matchers."""
    names = set()
    for m in re.finditer(r'__name__\s*=~?\s*"([^"]*)"', q):
        for part in m.group(1).split("|"):
            if re.fullmatch(r"[A-Za-z_:][A-Za-z0-9_:]*", part):
                names.add(part)
    return names


def metric_names(q: str) -> set[str]:
    """Identifiers in metric position: not functions, keywords, labels, durations or numbers."""
    names = _name_matchers(q)
    s = strip_strings(q)
    prev = None
    while prev != s:                       # label matchers may not nest, but be safe
        prev = s
        s = re.sub(r"\{[^{}]*\}", " ", s)
    s = re.sub(r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^()]*\)", " ", s)
    s = re.sub(r"\[[^\[\]]*\]", " ", s)                          # range and subquery selectors
    s = re.sub(r"\boffset\s+-?\d+[smhdwy]\w*", " ", s)
    s = re.sub(r"(?<![A-Za-z0-9_:.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", " ", s)
    for m in re.finditer(r"[A-Za-z_:][A-Za-z0-9_:]*", s):
        tok = m.group(0)
        rest = s[m.end():].lstrip()
        if rest.startswith("(") or tok in KEYWORDS:
            continue
        names.add(tok)
    return names


def _matching_paren(s: str, open_idx: int) -> int:
    depth = 0
    for j in range(open_idx, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return -1


def two_argument_aggregations(q: str) -> list[str]:
    """Aggregation operators called with a top-level comma, such as max(a, b)."""
    s = strip_strings(q)
    bad = []
    for m in re.finditer(r"\b(" + "|".join(sorted(AGGREGATIONS)) + r")\b", s):
        j = m.end()
        rest = s[j:]
        # skip an optional `by (...)` or `without (...)` clause before the argument
        mm = re.match(r"\s*(?:by|without)\s*\(", rest)
        if mm:
            k = _matching_paren(s, j + mm.end() - 1)
            if k < 0:
                continue
            j = k + 1
            rest = s[j:]
        mm = re.match(r"\s*\(", rest)
        if not mm:
            continue
        open_idx = j + mm.end() - 1
        close = _matching_paren(s, open_idx)
        if close < 0:
            continue
        depth = 0
        for ch in s[open_idx + 1:close]:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 0:
                bad.append(m.group(1))
                break
    return bad


def quantile_without_le(q: str) -> bool:
    s = strip_strings(q)
    if "histogram_quantile" not in s:
        return False
    clauses = re.findall(r"\bby\s*\(([^()]*)\)", s)
    return not any("le" in [c.strip() for c in cl.split(",")] for cl in clauses)


def check_query(q: str, allow: set[str]) -> list[str]:
    """Return a list of problems; empty means the query passes."""
    problems = []
    if not q.strip():
        return ["empty query"]
    if not balanced(q):
        problems.append("unbalanced brackets")
    if "$" in strip_strings(q):
        problems.append("Grafana variable left in the query")
    names = metric_names(q)
    if not names:
        problems.append("names no metric")
    for n in sorted(names):
        if n in allow or n in BUILTIN_SERIES or _SUFFIX_RE.sub("", n) in allow:
            continue
        problems.append(f"metric '{n}' is not defined in the llm-d docs")
    for agg in two_argument_aggregations(q):
        problems.append(f"{agg}() called with two arguments; use `or` or a binary operator")
    if quantile_without_le(q):
        problems.append("histogram_quantile without `by (le)`")
    return problems


def check_file(path: Path = PROMQL_MD, allow: set[str] | None = None) -> list[tuple[Query, list[str]]]:
    allow = load_allowlist() if allow is None else allow
    results = []
    for q in parse_promql_md(path.read_text(encoding="utf-8")):
        problems = check_query(q.text, allow)
        if not q.qid:
            problems.append("block does not start with `# Qnn  title`")
        if not q.sources:
            problems.append("no `# source:` line")
        for s in q.sources:
            if not s.startswith(SOURCE_PREFIX):
                problems.append(f"source '{s}' is not an llm-d docs page")
        results.append((q, problems))
    return results


# ----------------------------------------------------------------------------------------------- #
# Live check against a Prometheus HTTP API                                                          #
# ----------------------------------------------------------------------------------------------- #


def run_live(base_url: str, queries: list[Query], timeout_s: float = 10.0) -> list[tuple[str, str]]:
    """Run each query at /api/v1/query; return (qid, outcome) with series counts or the error.

    An empty result is not a zero: the llm-d docs warn that a missing series usually means a
    missing scrape target, a feature gate that is off, or a counter that has not fired yet.
    """
    rows = []
    for q in queries:
        url = f"{base_url.rstrip('/')}/api/v1/query?" + urllib.parse.urlencode({"query": q.text})
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:
                body = json.loads(resp.read())
        except Exception as e:  # noqa: BLE001 - report any transport or HTTP error per query
            rows.append((q.qid, f"error: {e}"))
            continue
        if body.get("status") != "success":
            rows.append((q.qid, f"error: {body.get('error', body.get('status'))}"))
            continue
        result = body.get("data", {}).get("result", [])
        n = len(result) if isinstance(result, list) else 1
        rows.append((q.qid, f"{n} series" if n else "no data (check target, gate or traffic)"))
    return rows


# ----------------------------------------------------------------------------------------------- #
# CLI                                                                                               #
# ----------------------------------------------------------------------------------------------- #

BROKEN_EXAMPLES = [
    ("aggregation with two arguments",
     "max(histogram_quantile(0.9, sum by(le) (rate(llm_d_epp_request_ttft_seconds_bucket[1m]))) / 3, "
     "histogram_quantile(0.9, sum by(le) (rate(llm_d_epp_request_streaming_tpot_seconds_bucket[1m]))) / 0.1)"),
    ("metric the docs do not define",
     "sum(rate(llm_d_epp_kv_cache_events_dropped_total[5m]))"),
    ("quantile that drops le",
     "histogram_quantile(0.99, sum by(model_name) (rate(vllm:time_to_first_token_seconds_bucket[5m])))"),
    ("unbalanced parentheses",
     "sum(rate(vllm:prefix_cache_hits_total[5m])) / sum(rate(vllm:prefix_cache_queries_total[5m])"),
    ("Grafana variable",
     "sum(rate(llm_d_epp_request_total[$__rate_interval]))"),
]


def _report(results) -> bool:
    ok = True
    for q, problems in results:
        status = "OK" if not problems else "FAIL"
        print(f"{q.qid or '?':<4} {status:<4} {q.title}")
        for p in problems:
            print(f"       - {p}")
        ok &= not problems
    return ok


def cpu_smoke() -> int:
    allow = load_allowlist()
    results = check_file(PROMQL_MD, allow)
    print(f"{len(results)} queries in {PROMQL_MD.name}, {len(allow)} metric names in the allowlist")
    ok = _report(results)
    print("\nbroken queries, each must be rejected:")
    for label, q in BROKEN_EXAMPLES:
        problems = check_query(q, allow)
        print(f"  {label}: {'rejected' if problems else 'ACCEPTED (wrong)'}")
        for p in problems:
            print(f"    ... {p}")
        ok &= bool(problems)
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("promql_md", nargs="?", default=str(PROMQL_MD))
    ap.add_argument("--allowlist", default=str(ALLOWLIST))
    ap.add_argument("--cpu-smoke", action="store_true", help="check promql.md and show rejections")
    ap.add_argument("--rebuild-allowlist", metavar="DIR", nargs="?", const="",
                    help="regenerate metrics_allowlist.txt from the llm-d docs saved in DIR "
                         f"(default: ${DOCS_DIR_ENV})")
    ap.add_argument("--prometheus", metavar="URL", help="also run every query against this Prometheus")
    a = ap.parse_args(argv)
    if a.cpu_smoke:
        return cpu_smoke()
    if a.rebuild_allowlist is not None:
        src = a.rebuild_allowlist or os.environ.get(DOCS_DIR_ENV, "")
        if not src:
            ap.error(f"--rebuild-allowlist needs DIR or ${DOCS_DIR_ENV}")
        names = build_allowlist(Path(src))
        write_allowlist(names, Path(a.allowlist))
        print(f"wrote {len(names)} names to {a.allowlist}")
        return 0
    results = check_file(Path(a.promql_md), load_allowlist(Path(a.allowlist)))
    ok = _report(results)
    if a.prometheus:
        print(f"\nlive results from {a.prometheus}:")
        for qid, outcome in run_live(a.prometheus, [q for q, _ in results]):
            print(f"  {qid:<4} {outcome}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Tests for code/ch21_operating/check_queries.py and promql.md.

Every query chapter 21 recommends must be non-empty, balanced, keep `le` under histogram_quantile,
avoid two-argument aggregations, and name only metrics that the llm-d docs define. The allowlist is
committed (CI has no copy of the docs); when LLM_D_DOCS_DIR names a directory holding the llm-d
operations and autoscaling pages as Markdown, the test rebuilds the allowlist from them and requires
an exact match, so the committed file cannot drift from the docs.
"""
from __future__ import annotations

import http.server
import importlib.util
import json
import os
import subprocess
import sys
import threading
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch21_operating"
DOCS = Path(os.environ["LLM_D_DOCS_DIR"]) if os.environ.get("LLM_D_DOCS_DIR") else None


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cq = _load("ch21_check_queries_t", CODE / "check_queries.py")
ALLOW = cq.load_allowlist(CODE / "metrics_allowlist.txt")
QUERIES = cq.parse_promql_md((CODE / "promql.md").read_text(encoding="utf-8"))


def test_promql_md_has_the_chapter_queries():
    assert len(QUERIES) >= 30
    ids = [q.qid for q in QUERIES]
    assert len(ids) == len(set(ids)), "duplicate query ids"
    assert ids == [f"Q{i:02d}" for i in range(1, len(ids) + 1)], "ids must run Q01, Q02, ... in order"


@pytest.mark.parametrize("q", QUERIES, ids=lambda q: q.qid)
def test_every_query_passes(q):
    assert q.text.strip(), "empty query"
    assert cq.balanced(q.text)
    assert q.sources, "every query names its source"
    names = cq.metric_names(q.text)
    assert names, "every query names at least one metric"
    for n in names:
        assert n in ALLOW or n in cq.BUILTIN_SERIES or cq._SUFFIX_RE.sub("", n) in ALLOW, n
    assert cq.check_query(q.text, ALLOW) == []


@pytest.mark.parametrize("q", QUERIES, ids=lambda q: q.qid)
def test_sources_are_llm_d_docs(q):
    for s in q.sources:
        url = s.split(" (")[0]
        assert url.startswith("https://llm-d.ai/docs/"), s
        if DOCS is not None:
            assert (DOCS / cq.doc_filename(url)).exists(), f"page missing from LLM_D_DOCS_DIR: {url}"


def test_doc_filename_flattens_the_url_path():
    assert (cq.doc_filename("https://llm-d.ai/docs/operations/observability/router-metrics")
            == "llm_d_operations_observability_router_metrics.md")
    assert (cq.doc_filename("https://llm-d.ai/docs/architecture/autoscaling/slo-aware-keda")
            == "llm_d_architecture_autoscaling_slo_aware_keda.md")


def test_allowlist_has_the_core_names():
    for n in ("vllm:num_requests_waiting", "vllm:kv_cache_usage_perc", "vllm:time_to_first_token_seconds",
              "llm_d_epp_inflight_requests", "llm_d_epp_inflight_tokens", "llm_d_epp_ready_endpoints",
              "llm_d_epp_flow_control_queue_size", "tensorcore_utilization", "llm_total_hourly_cost"):
        assert n in ALLOW, n
    assert not any(n.endswith("_") for n in ALLOW)
    assert not any(n.endswith(("_bucket", "_sum", "_count")) for n in ALLOW)


@pytest.mark.skipif(DOCS is None, reason="set LLM_D_DOCS_DIR to a copy of the llm-d docs")
def test_allowlist_matches_a_fresh_grep_of_the_docs():
    assert cq.build_allowlist(DOCS) == sorted(ALLOW)


def test_metric_not_in_docs_is_rejected():
    # llm_d_epp_kv_cache_events_dropped_total is not among the router metrics the llm-d docs define.
    assert "llm_d_epp_kv_cache_events_dropped_total" not in ALLOW
    probs = cq.check_query("sum(rate(llm_d_epp_kv_cache_events_dropped_total[5m]))", ALLOW)
    assert any("not defined" in p for p in probs)


def test_metric_names_ignores_labels_functions_and_numbers():
    q = ('label_replace(histogram_quantile(0.90, sum by(le) (rate(llm_d_epp_request_ttft_seconds_bucket'
         '{namespace="llm-d-baseline"}[1m]))) / 3, "slo", "ttft", "", "") offset 15m')
    assert cq.metric_names(q) == {"llm_d_epp_request_ttft_seconds_bucket"}
    assert cq.metric_names("x / 1e-9 > 0.05 and y > 1") == {"x", "y"}
    q2 = 'count by (__name__, instance) ({job="j",__name__=~"tensorcore_utilization|memory_used"})'
    assert cq.metric_names(q2) == {"tensorcore_utilization", "memory_used"}


def test_two_argument_aggregation_is_caught():
    assert cq.two_argument_aggregations("max(a / 3, b / 0.1)") == ["max"]
    assert cq.two_argument_aggregations("max(label_replace(a, \"x\", \"y\", \"\", \"\") or b)") == []
    assert cq.two_argument_aggregations("sum by (pod, model_name) (x)") == []
    assert cq.two_argument_aggregations("topk(5, x)") == []
    assert cq.two_argument_aggregations("clamp_max(max(a), 2)") == []


def test_balance_and_quantile_rules():
    assert cq.balanced('sum(rate(x{a="(("}[5m]))')
    assert not cq.balanced("sum(rate(x[5m])")
    assert cq.quantile_without_le("histogram_quantile(0.9, sum by(model_name) (rate(x_bucket[5m])))")
    assert not cq.quantile_without_le("histogram_quantile(0.9, sum by(le, model_name) (rate(x_bucket[5m])))")


def test_broken_examples_are_all_rejected():
    for label, q in cq.BROKEN_EXAMPLES:
        assert cq.check_query(q, ALLOW), label


def test_live_check_reports_series_counts_and_no_data():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)["query"][0]
            result = [] if "slo_violation" in query else [{"metric": {}, "value": [0, "1"]}]
            body = json.dumps({"status": "success", "data": {"resultType": "vector", "result": result}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        rows = dict(cq.run_live(f"http://127.0.0.1:{srv.server_port}", QUERIES[:8]))
    finally:
        srv.shutdown()
    assert rows["Q01"] == "1 series"
    assert rows["Q07"].startswith("no data")


def test_cpu_smoke_exits_zero():
    r = subprocess.run([sys.executable, str(CODE / "check_queries.py"), "--cpu-smoke"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "cpu-smoke: OK" in r.stdout

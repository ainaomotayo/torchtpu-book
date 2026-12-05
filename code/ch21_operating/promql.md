# PromQL for operating llm-d on TPU

The queries [chapter 21](../../docs/book/part5/ch21-operating-llm-d.md) recommends, one per fenced
block. Each block starts with `# Qnn` and a title, names the llm-d documentation page it comes
from in `# source:` lines (a URL under `https://llm-d.ai/docs/` and the section), and may add
`# note:` lines. Everything
else in the block is the query.

Selectors use chapter 20's baseline deployment (`code/ch20_llm_d/manifests/baseline-v6e/`):
namespace `llm-d-baseline`, InferencePool `qwen3-32b-pool`, EPP Service `qwen3-32b-pool-epp`,
model `Qwen/Qwen3-32B`. Label values depend on your scrape configuration: inspect the live series
before you copy a selector, as the KEDA guide insists.

`python code/ch21_operating/check_queries.py` checks every block: it is non-empty, its brackets
balance, every metric it names is in `metrics_allowlist.txt` (built from the llm-d docs by the grep
in that file's header), `histogram_quantile` aggregates by `le`, no aggregation operator is called
with two arguments, and no Grafana variable is left in.

## Latency SLOs

```promql
# Q01  TTFT P90 at the router
# source: https://llm-d.ai/docs/operations/observability/router-metrics (llm_d_epp_request_ttft_seconds)
# source: https://llm-d.ai/docs/architecture/autoscaling/slo-aware-keda (P90 over 1-minute bucket rates)
histogram_quantile(0.90, sum by(le) (rate(llm_d_epp_request_ttft_seconds_bucket{namespace="llm-d-baseline"}[1m])))
```

```promql
# Q02  Streaming TPOT P90 at the router
# source: https://llm-d.ai/docs/operations/observability/router-metrics (llm_d_epp_request_streaming_tpot_seconds)
histogram_quantile(0.90, sum by(le) (rate(llm_d_epp_request_streaming_tpot_seconds_bucket{namespace="llm-d-baseline"}[1m])))
```

```promql
# Q03  TTFT P99 per model at the engine
# source: https://llm-d.ai/docs/operations/observability/promql (Tier 1, TTFT P99 per model)
histogram_quantile(0.99, sum by(le, model_name) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
```

```promql
# Q04  Inter-token latency P99 per model at the engine
# source: https://llm-d.ai/docs/operations/observability/promql (Tier 1, Inter-Token Latency P99)
histogram_quantile(0.99, sum by(le, model_name) (rate(vllm:inter_token_latency_seconds_bucket[5m])))
```

```promql
# Q05  End-to-end request latency P99 at the router
# source: https://llm-d.ai/docs/operations/observability/promql (Tier 1, Overall Latency P99)
histogram_quantile(0.99, sum by(le) (rate(llm_d_epp_request_duration_seconds_bucket[5m])))
```

```promql
# Q06  Flow-control queue wait P99
# source: https://llm-d.ai/docs/operations/observability/promql (Flow Control, Queue wait time P99)
histogram_quantile(0.99, sum by(le) (rate(llm_d_epp_flow_control_request_queue_duration_seconds_bucket[5m])))
```

```promql
# Q07  Requests violating a configured latency SLO, per second
# source: https://llm-d.ai/docs/operations/observability/router-metrics (Predicted Latency & SLO)
sum(rate(llm_d_epp_request_slo_violation_total[5m]))
```

## Availability and failure

```promql
# Q08  Error ratio above 5%, silent below 1 request per second
# source: https://llm-d.ai/docs/operations/observability/alerting (EPPHighErrorRatio; request-rate floor)
# source: https://llm-d.ai/docs/operations/observability/promql (Tier 1, Overall Error Rate)
# note: the floor of 1 request per second is an example value
sum(rate(llm_d_epp_request_error_total[5m])) / sum(rate(llm_d_epp_request_total[5m])) > 0.05
  and sum(rate(llm_d_epp_request_total[5m])) > 1
```

```promql
# Q09  A pool with no routable endpoints
# source: https://llm-d.ai/docs/operations/observability/alerting (EPPNoReadyEndpoints)
llm_d_epp_ready_endpoints == 0
```

```promql
# Q10  A pool whose EPP metrics vanished in the last 15 minutes
# source: https://llm-d.ai/docs/operations/observability/alerting (per-pool coverage note)
llm_d_epp_ready_endpoints offset 15m unless llm_d_epp_ready_endpoints
```

```promql
# Q11  KV-cache preemptions per pod
# source: https://llm-d.ai/docs/operations/observability/promql (Tier 1, Request Preemptions)
sum by(pod, instance) (rate(vllm:num_preemptions_total[5m]))
```

## Demand and saturation

```promql
# Q12  Requests waiting in each engine's queue
# source: https://llm-d.ai/docs/operations/observability/promql (Basic Model Serving, Request Queue Depth)
sum by(pod, model_name) (vllm:num_requests_waiting)
```

```promql
# Q13  KV cache utilization per pod
# source: https://llm-d.ai/docs/operations/observability/promql (Basic Model Serving, KV Cache Utilization)
avg by(pod, model_name) (vllm:kv_cache_usage_perc)
```

```promql
# Q14  Decode KV cache utilization (P/D)
# source: https://llm-d.ai/docs/operations/observability/promql (Prefill/Decode Disaggregation)
avg by(pod) (vllm:kv_cache_usage_perc{pod=~".*decode.*"})
```

```promql
# Q15  KEDA in-flight signal (the default; no flow control)
# source: https://llm-d.ai/docs/operations/autoscaling/keda-epp (inflight query; AverageValue target 16)
sum(llm_d_epp_inflight_requests{namespace="llm-d-baseline",producer_name="inflight-load-producer"})
```

```promql
# Q16  KEDA queue signal (needs flow control)
# source: https://llm-d.ai/docs/operations/autoscaling/keda-epp (queue query; AverageValue target 1)
sum(llm_d_epp_flow_control_queue_size{namespace="llm-d-baseline",service="qwen3-32b-pool-epp",model_name="Qwen/Qwen3-32B"})
```

```promql
# Q17  KEDA running-request signal, paired with Q16
# source: https://llm-d.ai/docs/operations/autoscaling/keda-epp (running query; AverageValue target 16)
sum(llm_d_epp_request_running{namespace="llm-d-baseline",service="qwen3-32b-pool-epp",model_name="Qwen/Qwen3-32B"})
```

```promql
# Q18  KEDA pool-saturation signal (needs flow control; experimental)
# source: https://llm-d.ai/docs/operations/autoscaling/keda-epp (saturation query; threshold 0.7)
max(llm_d_epp_flow_control_pool_saturation{inference_pool="qwen3-32b-pool",namespace="llm-d-baseline"})
```

```promql
# Q19  Token-aware prefill backlog in seconds
# source: https://llm-d.ai/docs/operations/autoscaling/token-aware (queued tokens / peakPrefillThroughput)
# note: 15928 is the guide's Qwen3-32B H100 TP=2 reference; calibrate V_P on your TPU serving path
sum(llm_d_epp_inflight_tokens{namespace="llm-d-baseline",producer_name="inflight-load-producer"}) / 15928
```

```promql
# Q20  Token-aware decode occupancy, in pods' worth of full KV cache
# source: https://llm-d.ai/docs/operations/autoscaling/token-aware (vllm:kv_cache_usage_perc, threshold 0.8)
sum(vllm:kv_cache_usage_perc{namespace="llm-d-baseline"})
```

```promql
# Q21  SLO-aware raw saturation from measured latency: max(P90 TTFT / 3 s, P90 TPOT / 100 ms), clamped at 2
# source: https://llm-d.ai/docs/architecture/autoscaling/slo-aware-keda (s_raw, clamp C = 2.0)
# source: https://llm-d.ai/docs/operations/autoscaling/slo-aware (3 s TTFT and 100 ms TPOT SLO targets)
# note: max() is an aggregation, so the two ratios are joined with `or` after label_replace gives them
# note: distinct label sets. The guide smooths this over 45 s in a recording rule and prefers the
# note: predicted histograms; its prometheus-rule.yaml is the authority for the exact rule.
clamp_max(
  max(
    label_replace(histogram_quantile(0.90, sum by(le) (rate(llm_d_epp_request_ttft_seconds_bucket{namespace="llm-d-baseline"}[1m]))) / 3, "slo", "ttft", "", "")
    or
    label_replace(histogram_quantile(0.90, sum by(le) (rate(llm_d_epp_request_streaming_tpot_seconds_bucket{namespace="llm-d-baseline"}[1m]))) / 0.1, "slo", "tpot", "", "")
  ),
  2
)
```

## Router health and routing

```promql
# Q22  Ready endpoints per pool, the router's view of the pool
# source: https://llm-d.ai/docs/operations/autoscaling (Convergence: llm_d_epp_ready_endpoints)
llm_d_epp_ready_endpoints
```

```promql
# Q23  Requests per second routed to each endpoint
# source: https://llm-d.ai/docs/operations/observability/promql (Routing & Load Balancing, QPS per endpoint)
sum by(endpoint_name) (rate(llm_d_epp_scheduler_attempts_total{status="success"}[5m]))
```

```promql
# Q24  Prefix cache hit rate across the pool
# source: https://llm-d.ai/docs/operations/observability/promql (Prefix Caching, Cache hit rate)
sum(rate(vllm:prefix_cache_hits_total[5m])) / sum(rate(vllm:prefix_cache_queries_total[5m]))
```

```promql
# Q25  EPP scheduling latency P99
# source: https://llm-d.ai/docs/operations/observability/promql (Tier 1, EPP E2E Latency P99)
histogram_quantile(0.99, sum by(le) (rate(llm_d_epp_scheduler_e2e_duration_seconds_bucket[5m])))
```

```promql
# Q26  Failed data-layer polls in the last 10 minutes (stale endpoint state)
# source: https://llm-d.ai/docs/operations/observability/alerting (EPPDataLayerPollErrors)
sum(increase(llm_d_epp_datalayer_poll_errors_total[10m]))
```

## Flow control

```promql
# Q27  Queued requests by priority band
# source: https://llm-d.ai/docs/operations/observability/promql (Flow Control, Queue size by priority)
sum by(priority) (llm_d_epp_flow_control_queue_size)
```

```promql
# Q28  Pool saturation by stage
# source: https://llm-d.ai/docs/operations/observability/promql (Flow Control, Pool saturation)
llm_d_epp_flow_control_pool_saturation
```

```promql
# Q29  Flow-control outcomes per second (rejections show as outcome="RejectedCapacity")
# source: https://llm-d.ai/docs/operations/observability/router-metrics (llm_d_epp_flow_control_requests_total)
sum by(outcome) (rate(llm_d_epp_flow_control_requests_total[5m]))
```

## TPU hardware

```promql
# Q30  The TPU metrics exporter is scraped
# source: https://llm-d.ai/docs/operations/observability/tpu (Check the exporter)
up{job="kube-system/tpu-metrics-exporter"}
```

```promql
# Q31  Which TPU metrics each exporter instance actually exports
# source: https://llm-d.ai/docs/operations/observability/tpu (Check the exporter)
count by (__name__, instance) ({job="kube-system/tpu-metrics-exporter",__name__=~"tensorcore_utilization|memory_bandwidth_utilization|duty_cycle|memory_used|memory_total"})
```

```promql
# Q32  TensorCore utilization, percent
# source: https://llm-d.ai/docs/operations/observability/tpu (Metric interface)
# source: https://llm-d.ai/docs/operations/observability/promql (Tier 2, GKE TPU Hardware)
tensorcore_utilization{job="kube-system/tpu-metrics-exporter",make="cloud-tpu"}
```

```promql
# Q33  HBM bandwidth utilization, percent (not capacity)
# source: https://llm-d.ai/docs/operations/observability/tpu (Metric interface)
memory_bandwidth_utilization{job="kube-system/tpu-metrics-exporter",make="cloud-tpu"}
```

```promql
# Q34  HBM capacity used, fraction (runtime-dependent series; absent is not zero)
# source: https://llm-d.ai/docs/operations/observability/tpu (memory_used and memory_total, bytes)
memory_used{job="kube-system/tpu-metrics-exporter",make="cloud-tpu"} / memory_total{job="kube-system/tpu-metrics-exporter",make="cloud-tpu"}
```

## Cost

```promql
# Q35  Hourly infrastructure cost per model, chargeback basis
# source: https://llm-d.ai/docs/operations/observability/inference-cost (llm_total_hourly_cost)
sum by(model_name) (llm_total_hourly_cost{cost_basis="allocation"})
```

```promql
# Q36  Cost per million generated tokens
# source: https://llm-d.ai/docs/operations/observability/inference-cost (llm_cost_per_million_tokens, phase)
llm_cost_per_million_tokens{phase="generation",cost_basis="allocation"}
```

```promql
# Q37  Fraction of prompt tokens served from the prefix cache
# source: https://llm-d.ai/docs/operations/observability/inference-cost (llm_cache_savings_fraction)
llm_cache_savings_fraction
```

## Rollouts and disaggregation

```promql
# Q38  Traffic share per DisaggregatedSet revision during a rollout
# source: https://llm-d.ai/docs/operations/disaggregation/safe-rollouts (Verify a Rollout)
llm_d_epp_disaggregatedset_revision_gating_share
```

```promql
# Q39  Requests that failed closed because no revision was complete
# source: https://llm-d.ai/docs/operations/disaggregation/safe-rollouts (strict revision no-match counter)
sum(increase(llm_d_epp_disaggregatedset_strict_revision_no_match_total[5m]))
```

```promql
# Q40  Share of requests the EPP disaggregated
# source: https://llm-d.ai/docs/operations/observability/promql (Prefill/Decode Disaggregation)
sum(rate(llm_d_epp_disagg_decision_total{decision_type="prefill-decode"}[5m])) / sum(rate(llm_d_epp_disagg_decision_total[5m]))
```

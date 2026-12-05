# Chapter 20 companion code: llm-d on GKE TPU

Code for [chapter 20](../../docs/book/part5/ch20-llm-d-architecture.md): the Kubernetes objects of
three llm-d deployments on GKE TPU, a validator that checks them against what the llm-d and
vLLM-TorchTPU sources state, and a pure-Python simulation of prefix-cache-aware routing. Nothing here
needs a TPU or a cluster to run; the manifests need a GKE cluster with TPU node pools to apply.
The manifests follow the llm-d 1.0 well-lit paths. Parts of this code derive from the sample
code in [`code/samples`](../samples) (Apache 2.0; see `NOTICE`).

| Path | What it is | CPU path | Cluster path |
| :- | :- | :- | :- |
| `manifests/baseline-v6e/` | `Qwen/Qwen3-32B` on two TPU v6e `2x4` slices (`Deployment`, TP=8) behind a GKE `Gateway`, an `HTTPRoute`, an `InferencePool`, an `EndpointPickerConfig` in a `ConfigMap` (prefix-cache, KV-utilization and queue scorers, weights 3, 2, 2) and two `InferenceObjective`s | validated by `validate_manifests.py` | `kubectl apply -f manifests/baseline-v6e/` after the namespace, the `llm-d-hf-token` Secret and the EPP from the router Helm chart exist |
| `manifests/pd-tpu7x/` | `Qwen/Qwen3.5-397B-A17B-FP8` disaggregated on TPU7x `2x2x1` slices: a `DisaggregatedSet` with a prefill role (PCP=8, `TPUMultiConnector` = `TPURaidenOffloadingConnector` with a 64 GiB host tier + `TPURaidenConnector` producer) and a decode role (DP=8, `TPURaidenConnector` consumer, routing sidecar on 8000, engine on 8200), the Raiden controller `Deployment` and `Service`, and an EPP config with `disagg-profile-handler` and `prefix-based-pd-decider` | validated | needs the LeaderWorkerSet controller with DisaggregatedSet enabled |
| `manifests/multihost-tpu7x/` | the same model as one TP=16 engine on a two-host `2x2x2` slice, a `LeaderWorkerSet` of size 2 whose leader serves HTTP and whose worker runs `--headless`; only the leader is in the pool | validated | needs the LeaderWorkerSet controller |
| `validate_manifests.py` | Loads every YAML document; checks apiVersion and kind against the pairs the sources use; checks every TPU pod's node selectors, chip count (requests equal to limits) and engine parallelism against the GKE machine shapes; checks that each `InferencePool` selects pods that expose its target ports and no headless workers; checks the `HTTPRoute`, `InferenceObjective` and EPP config references, the role labels and routing sidecar a disaggregating EPP needs, and the KV connector class names and environment | `python validate_manifests.py --cpu-smoke` prints the inventory, validates the three directories, shows four broken variants rejected, ends `cpu-smoke: OK` | `python validate_manifests.py my-manifests/` before you apply your own |
| `scorer_sim.py` | Five routers over pods with LRU prefix caches of chained 64-token blocks: round-robin, least-loaded, prefix-aware with an approximate index (learns from its own decisions) or a precise one (reads the pods' caches, as KV events would), and an affinity filter with a saturation override. Reports cache hit rate, TTFT percentiles and requests per pod | `python scorer_sim.py --cpu-smoke` runs three scenarios (multi-turn sessions, one hot prefix, a pod restart) and ends `cpu-smoke: OK` | none: it is a model of the router, not a client |

```bash
python code/ch20_llm_d/validate_manifests.py --cpu-smoke
python code/ch20_llm_d/scorer_sim.py --cpu-smoke
pytest tests/ch20 -q
```

Notes:

- **The supported install is the llm-d guides.** llm-d deploys the router with Helm
  (`oci://ghcr.io/llm-d/charts/llm-d-router-gateway` in Gateway mode, `...-standalone` in standalone
  mode), which creates the EPP `Deployment`, its `Service` and an `InferencePool`, and deploys model
  servers with the Kustomize overlays under `guides/<path>/modelserver/tpu/...` of the `llm-d/llm-d`
  repository. These manifests spell the objects out so you can read every field; when you deploy,
  start from the guide and use the validator on what you change.
- **What depends on the release.** The routing sidecar's arguments (connector protocol, engine port)
  and the Raiden controller's working directory change with the llm-d release; copy them from the
  release overlay (`guides/pd-disaggregation/modelserver/tpu/v7`). The compile cache host
  path in `baseline-v6e/modelserver.yaml` is this book's choice.
- **Probes and drain.** Every serving container has a `startupProbe` and `readinessProbe` on
  `/v1/models` and a `livenessProbe` on `/health`: the readiness probe guide says `/health` only shows
  that the process is up, while the vLLM model server page says it is ready after the model loads, so
  the manifests take the safe endpoint (decode pods probe the engine port 8200, not the sidecar). The
  baseline and multi-host manifests use the graceful-shutdown guide's drain values (`preStop` sleep 15 s,
  `--shutdown-timeout=45`, `terminationGracePeriodSeconds: 75`). The P/D manifest deliberately keeps the
  disaggregation rollout guide's 20 s, 90 s and 150 s, because a prefill pod must stay up until decode has
  pulled its KV cache. The baseline `Deployment` uses `strategy: Recreate`, so any template change is a full
  outage (chapter 21, rollouts). The validator rejects a `/health` readiness or startup probe, a missing
  probe, and missing or inconsistent drain settings.
- **Connector names.** The vLLM-TorchTPU user guide writes `TpuRaidenConnector` in a module
  `...kv_transfer.raiden.raiden_connector`. Neither exists in the code: the class is
  `TPURaidenConnector` in `vllm_torchtpu.distributed.kv_transfer.tpu_connector`, which is what the
  llm-d guide, the repository's `examples/disagg/*.sh` and these manifests use. The validator rejects
  the guide's spelling, and `tests/ch20/test_manifests.py` checks the classes exist in a local
  `vllm-torchtpu` checkout when one is present.
- **The simulation's numbers are illustrative.** The per-token prefill time is one v7x chip on Muse
  Glimmer 30B (about 25.7k tokens per second, chapter 17), and the workloads are synthetic. Use it to
  see the mechanism, then measure your own deployment as chapter 20's "Verifying the result" shows.

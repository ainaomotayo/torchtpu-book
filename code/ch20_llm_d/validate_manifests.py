#!/usr/bin/env python3
"""Check the chapter 20 GKE TPU manifests against what the llm-d and vLLM-TorchTPU sources state.

Each directory under manifests/ is one namespace's worth of objects for one deployment shape:

  baseline-v6e/     Qwen/Qwen3-32B, two Deployment replicas on v6e 2x4 slices, prefix-aware routing
  pd-tpu7x/         Qwen/Qwen3.5-397B-A17B-FP8, prefill/decode DisaggregatedSet on TPU7x 2x2x1
                    slices with TPU Sync (TPURaidenConnector) and a host DRAM KV tier on prefill
  multihost-tpu7x/  the same model as one TP=16 engine on a two-host 2x2x2 slice, a LeaderWorkerSet

The checks are the mistakes that keep a deployment from working without an obvious error:

* apiVersion and kind: only the pairs the sources use (KINDS below).
* TPU scheduling: a pod that requests google.com/tpu must carry both GKE node selectors, the pair
  must be a known machine shape, the chip count must equal that shape's chips per host, requests
  must equal limits, and the engine's TP x DP x PCP must equal the slice's devices
  (https://llm-d.ai/docs/infrastructure/providers/gke/tpu: "All three must agree with the node's machine type,
  or the pod stays Pending without a clear error"; "The engine's TP x DP must equal the number of
  devices in the slice, otherwise part of the slice stays idle").
* The InferencePool must select at least one pod template, every selected template must expose
  every target port, and a multi-host pool must not select the headless workers.
* HTTPRoute, InferenceObjective and the EPP config must reference objects and plugins that exist;
  a two-profile EPP config needs a profile handler, prefill/decode role labels on the pods and a
  routing sidecar on the decode pods.
* KV connectors must be the classes the vLLM-TorchTPU code defines, with the environment they need.

Standard library plus PyYAML. Usage (from the repository root):
  python code/ch20_llm_d/validate_manifests.py --cpu-smoke
  python code/ch20_llm_d/validate_manifests.py code/ch20_llm_d/manifests/pd-tpu7x
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

import yaml

HERE = Path(__file__).resolve().parent
MANIFESTS = HERE / "manifests"

# apiVersion/kind pairs used by the llm-d docs:
KINDS = {
    ("gateway.networking.k8s.io/v1", "Gateway"),            # https://llm-d.ai/docs/architecture/router/proxy
    ("gateway.networking.k8s.io/v1", "HTTPRoute"),          # https://llm-d.ai/docs/architecture/router/proxy
    ("inference.networking.k8s.io/v1", "InferencePool"),    # https://llm-d.ai/docs/api-reference/inferencepool
    ("llm-d.ai/v1", "InferenceObjective"),                  # https://llm-d.ai/docs/api-reference/inferenceobjective
    ("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet"),     # .../model-server-orchestration/leaderworkerset
    ("disaggregatedset.x-k8s.io/v1", "DisaggregatedSet"),   # .../model-server-orchestration/disaggregatedset
    ("apps/v1", "Deployment"),
    ("v1", "Service"),
    ("v1", "ConfigMap"),
}
EPP_CONFIG = ("llm-d.ai/v1", "EndpointPickerConfig")        # https://llm-d.ai/docs/architecture/router/configuration
GATEWAY_CLASSES = {"gke-l7-regional-external-managed", "gke-l7-rilb"}   # https://llm-d.ai/docs/infrastructure/gateway/gke

ACCEL_KEY = "cloud.google.com/gke-tpu-accelerator"
TOPO_KEY = "cloud.google.com/gke-tpu-topology"
TPU_RESOURCE = "google.com/tpu"
# (accelerator, topology) -> (chips per pod, hosts, devices per chip); https://llm-d.ai/docs/infrastructure/providers/gke/tpu
TPU_SHAPES = {
    ("tpu-v6e-slice", "2x2"): (4, 1, 1),    # ct6e-standard-4t
    ("tpu-v6e-slice", "2x4"): (8, 1, 1),    # ct6e-standard-8t
    ("tpu7x", "2x2x1"): (4, 1, 2),          # tpu7x-standard-4t
    ("tpu7x", "2x2x2"): (4, 2, 2),          # tpu7x-standard-4t x 2, one pod per host
}
PARALLEL_FLAGS = ("--tensor-parallel-size", "--data-parallel-size", "--prefill-context-parallel-size")

ROLES = {"prefill", "decode", "prefill-decode"}            # https://llm-d.ai/docs/architecture/router/scheduling
SIDECAR_IMAGE = "ghcr.io/llm-d/llm-d-router-disagg-sidecar"   # https://llm-d.ai/docs/api-reference/artifacts

# Plugin types named in the router architecture pages and the well-lit paths.
PLUGIN_TYPES = {
    "filter": {"prefix-cache-affinity-filter", "slo-headroom-tier-filter", "label-selector-filter",
               "prefill-filter", "decode-filter", "encode-filter"},
    "scorer": {"kv-cache-utilization-scorer", "latency-scorer", "lora-affinity-scorer",
               "prefix-cache-scorer", "queue-scorer", "running-requests-size-scorer",
               "token-load-scorer", "session-affinity-scorer", "no-hit-lru-scorer",
               "active-request-scorer"},
    "picker": {"max-score-picker", "random-picker", "weighted-random-picker"},
    "handler": {"single-profile-handler", "disagg-profile-handler"},
    "decider": {"prefix-based-pd-decider", "always-disagg-pd-decider"},
    "producer": {"approx-prefix-cache-producer", "precise-prefix-cache-producer", "token-producer",
                 "inflight-load-producer", "predicted-latency-producer"},
    "other": {"endpoint-notification-source", "metrics-data-source", "core-metrics-extractor",
              "latency-slo-admitter", "utilization-detector"},
}
ALL_PLUGINS = set().union(*PLUGIN_TYPES.values())

# vLLM-TorchTPU KV connectors as the code defines them
# (https://github.com/vllm-project/vllm-torchtpu, src/vllm_torchtpu/...).
CONNECTORS = {
    "TPURaidenConnector": "vllm_torchtpu.distributed.kv_transfer.tpu_connector",
    "TPUMultiConnector": "vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector",
    "TPURaidenOffloadingConnector": "vllm_torchtpu.offload.raiden_connector",
}
MISSPELLED = {"TpuRaidenConnector": "TPURaidenConnector"}


# ----------------------------------------------------------------------------------------------- #
# Loading                                                                                          #
# ----------------------------------------------------------------------------------------------- #

def load_dir(path: Path) -> list[tuple[str, dict]]:
    """(file name, document) for every YAML document in ``path``, sorted by file name."""
    docs = []
    for f in sorted(Path(path).glob("*.yaml")):
        for doc in yaml.safe_load_all(f.read_text()):
            if doc is not None:
                docs.append((f.name, doc))
    return docs


def inventory(path: Path) -> list[tuple[str, str, str]]:
    return [(f, d.get("apiVersion", "?"), d.get("kind", "?")) for f, d in load_dir(path)]


def pod_templates(doc: dict) -> Iterator[tuple[str, dict]]:
    """(where, pod template) for every pod template inside a workload object."""
    kind, spec = doc.get("kind"), doc.get("spec", {})
    if kind == "Deployment":
        yield "template", spec["template"]
    elif kind == "LeaderWorkerSet":
        lwt = spec["leaderWorkerTemplate"]
        if "leaderTemplate" in lwt:
            yield "leaderTemplate", lwt["leaderTemplate"]
        yield "workerTemplate", lwt["workerTemplate"]
    elif kind == "DisaggregatedSet":
        for role in spec["roles"]:
            lwt = role["spec"]["leaderWorkerTemplate"]
            if "leaderTemplate" in lwt:
                yield f"roles[{role['name']}].leaderTemplate", lwt["leaderTemplate"]
            yield f"roles[{role['name']}].workerTemplate", lwt["workerTemplate"]


def lws_size(doc: dict) -> int:
    if doc.get("kind") == "LeaderWorkerSet":
        return int(doc["spec"]["leaderWorkerTemplate"].get("size", 1))
    return 1


def _role_sizes(doc: dict) -> dict[str, int]:
    return {r["name"]: int(r["spec"]["leaderWorkerTemplate"].get("size", 1)) for r in doc["spec"]["roles"]}


def arg_value(args: Sequence[str], flag: str) -> str | None:
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def epp_configs(docs) -> list[tuple[str, dict]]:
    out = []
    for f, d in docs:
        if d.get("kind") == "ConfigMap":
            for key, text in (d.get("data") or {}).items():
                if key.endswith(".yaml"):
                    out.append((f"{f}:{key}", yaml.safe_load(text)))
    return out


# ----------------------------------------------------------------------------------------------- #
# Checks                                                                                           #
# ----------------------------------------------------------------------------------------------- #

def check_tpu_template(where: str, tpl: dict, hosts_in_group: int) -> list[str]:
    errs: list[str] = []
    spec = tpl.get("spec", {})
    ns = spec.get("nodeSelector") or {}
    tpu_containers = [c for c in spec.get("containers", [])
                      if TPU_RESOURCE in (c.get("resources", {}).get("limits") or {})
                      or TPU_RESOURCE in (c.get("resources", {}).get("requests") or {})]
    if not tpu_containers:
        return errs
    if ACCEL_KEY not in ns or TOPO_KEY not in ns:
        return [f"{where}: requests {TPU_RESOURCE} but lacks the {ACCEL_KEY} and {TOPO_KEY} node selectors"]
    shape = (ns[ACCEL_KEY], str(ns[TOPO_KEY]))
    if shape not in TPU_SHAPES:
        return [f"{where}: unknown TPU shape {shape}; known: {sorted(TPU_SHAPES)}"]
    chips, hosts, dev_per_chip = TPU_SHAPES[shape]
    if hosts != hosts_in_group:
        errs.append(f"{where}: topology {shape[1]} spans {hosts} host(s) but the pod group has "
                    f"{hosts_in_group} pod(s); a multi-host slice needs one pod per host (LeaderWorkerSet size)")
    slice_devices = chips * hosts * dev_per_chip
    annotations = (tpl.get("metadata") or {}).get("annotations") or {}
    if annotations.get("cluster-autoscaler.kubernetes.io/safe-to-evict") != "false":
        errs.append(f"{where}: TPU pods need cluster-autoscaler.kubernetes.io/safe-to-evict: \"false\"")
    for c in tpu_containers:
        req = (c.get("resources", {}).get("requests") or {}).get(TPU_RESOURCE)
        lim = (c.get("resources", {}).get("limits") or {}).get(TPU_RESOURCE)
        if req != lim:
            errs.append(f"{where}/{c['name']}: {TPU_RESOURCE} requests {req!r} != limits {lim!r}")
        for name, val in (("requests", req), ("limits", lim)):
            if val is not None and (not str(val).isdigit() or int(val) != chips):
                errs.append(f"{where}/{c['name']}: {TPU_RESOURCE} {name} {val!r}, but a {shape[0]} "
                            f"{shape[1]} host has {chips} chips")
        args = [str(a) for a in c.get("args", [])]
        if "serve" in args:
            prod = 1
            for flag in PARALLEL_FLAGS:
                v = arg_value(args, flag)
                prod *= int(v) if v else 1
            if prod != slice_devices:
                errs.append(f"{where}/{c['name']}: TP x DP x PCP = {prod}, but the {shape[1]} {shape[0]} "
                            f"slice has {slice_devices} devices ({chips * hosts} chips x {dev_per_chip})")
    return errs


def check_connectors(where: str, tpl: dict, role: str | None) -> list[str]:
    errs: list[str] = []
    for c in tpl.get("spec", {}).get("containers", []):
        args = [str(a) for a in c.get("args", [])]
        raw = arg_value(args, "--kv-transfer-config")
        if raw is None:
            continue
        try:
            cfg = json.loads(raw)
        except json.JSONDecodeError as e:
            errs.append(f"{where}/{c['name']}: --kv-transfer-config is not valid JSON ({e})")
            continue
        env = {e["name"]: e.get("value") for e in c.get("env", [])}
        stack = [cfg]
        names = []
        while stack:
            k = stack.pop()
            name = k.get("kv_connector")
            names.append(name)
            if name in MISSPELLED:
                errs.append(f"{where}/{c['name']}: connector {name!r} does not exist in vllm-torchtpu; "
                            f"the class is {MISSPELLED[name]!r} in {CONNECTORS[MISSPELLED[name]]}")
            elif name not in CONNECTORS:
                errs.append(f"{where}/{c['name']}: unknown connector {name!r}")
            elif k.get("kv_connector_module_path") != CONNECTORS[name]:
                errs.append(f"{where}/{c['name']}: {name} lives in {CONNECTORS[name]}, "
                            f"not {k.get('kv_connector_module_path')!r}")
            if name == "TPUMultiConnector":
                kids = (k.get("kv_connector_extra_config") or {}).get("connectors")
                if not kids:
                    errs.append(f"{where}/{c['name']}: TPUMultiConnector synthesizes no defaults; list "
                                f"its children in kv_connector_extra_config.connectors")
                stack.extend(kids or [])
            if name == "TPURaidenConnector":
                want = {"prefill": "kv_producer", "decode": "kv_consumer"}.get(role or "")
                if want and k.get("kv_role") != want:
                    errs.append(f"{where}/{c['name']}: the {role} role's TPURaidenConnector needs "
                                f"kv_role {want}, got {k.get('kv_role')!r}")
        if "TPURaidenConnector" in names:
            for var, val in (("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1"), ("PYTHONHASHSEED", "0")):
                if env.get(var) != val:
                    errs.append(f"{where}/{c['name']}: TPURaidenConnector needs {var}={val}")
            if "TPU_RAIDEN_CONTROLLER_ADDRESS" not in env:
                errs.append(f"{where}/{c['name']}: TPURaidenConnector needs TPU_RAIDEN_CONTROLLER_ADDRESS")
    return errs


def check_epp_config(where: str, cfg: dict) -> tuple[list[str], dict]:
    errs: list[str] = []
    info = {"profiles": [], "handler": None}
    if (cfg.get("apiVersion"), cfg.get("kind")) != EPP_CONFIG:
        return [f"{where}: expected {EPP_CONFIG}, got {(cfg.get('apiVersion'), cfg.get('kind'))}"], info
    declared: dict[str, str] = {}
    for p in cfg.get("plugins", []):
        t = p.get("type")
        if t not in ALL_PLUGINS:
            errs.append(f"{where}: unknown plugin type {t!r}")
        name = p.get("name") or t
        if name in declared:
            errs.append(f"{where}: plugin name {name!r} declared twice")
        declared[name] = t
    handlers = [n for n, t in declared.items() if t in PLUGIN_TYPES["handler"]]
    profiles = cfg.get("schedulingProfiles", [])
    names = [p.get("name") for p in profiles]
    if len(names) != len(set(names)) or not all(names):
        errs.append(f"{where}: scheduling profile names must be unique and non-empty: {names}")
    for prof in profiles:
        pickers = 0
        for ref in prof.get("plugins", []):
            r = ref.get("pluginRef")
            if r not in declared:
                errs.append(f"{where}: profile {prof.get('name')!r} references undeclared plugin {r!r}")
                continue
            if declared[r] in PLUGIN_TYPES["picker"]:
                pickers += 1
            w = ref.get("weight", 1.0)
            if not isinstance(w, (int, float)) or w <= 0:
                errs.append(f"{where}: weight of {r!r} must be a positive number, got {w!r}")
        if pickers > 1:
            errs.append(f"{where}: profile {prof.get('name')!r} references {pickers} pickers; at most one")
    if len(profiles) > 1:
        if len(handlers) != 1:
            errs.append(f"{where}: {len(profiles)} profiles need exactly one profile handler, found {handlers}")
        elif declared[handlers[0]] == "disagg-profile-handler":
            if not {"prefill", "decode"} <= set(names):
                errs.append(f"{where}: disagg-profile-handler selects profiles named prefill and decode; "
                            f"found {names}")
            h = next(p for p in cfg["plugins"] if (p.get("name") or p.get("type")) == handlers[0])
            for phase, dec in ((h.get("parameters") or {}).get("deciders") or {}).items():
                if declared.get(dec) not in PLUGIN_TYPES["decider"]:
                    errs.append(f"{where}: deciders.{phase} names {dec!r}, which is not a declared decider")
    info = {"profiles": names, "handler": declared[handlers[0]] if handlers else None,
            "types": set(declared.values())}
    return errs, info


def check_serving_lifecycle(where: str, tpl: dict) -> list[str]:
    """Probe and drain rules for every container that serves HTTP (not ``--headless``).

    Readiness and startup must use ``/v1/models``: ``/health`` returns OK before the model is loaded
    (readiness probe guide), so the router would send traffic to a pod that cannot serve. Drain needs
    a ``preStop`` sleep, ``--shutdown-timeout`` and a grace period longer than both (graceful-shutdown guide).
    """
    errs: list[str] = []
    spec = tpl.get("spec", {})
    for c in spec.get("containers", []):
        res = c.get("resources", {})
        if TPU_RESOURCE not in (res.get("limits") or {}) and TPU_RESOURCE not in (res.get("requests") or {}):
            continue
        args = [str(a) for a in c.get("args", [])]
        if "--headless" in args:
            continue
        w = f"{where}/{c['name']}"
        for key in ("startupProbe", "readinessProbe"):
            probe = c.get(key)
            if not probe:
                errs.append(f"{w}: no {key}; use /v1/models, which answers only after the model is loaded")
                continue
            path = (probe.get("httpGet") or {}).get("path")
            if path != "/v1/models":
                errs.append(f"{w}: {key} probes {path!r}; /health returns OK before the model is loaded, "
                            f"so use /v1/models")
        pre = ((c.get("lifecycle") or {}).get("preStop") or {})
        sleep = (pre.get("sleep") or {}).get("seconds")
        if sleep is None:
            cmd = (pre.get("exec") or {}).get("command") or []
            if len(cmd) == 2 and cmd[0].endswith("sleep") and str(cmd[1]).isdigit():
                sleep = int(cmd[1])
        shutdown = next((int(a.split("=", 1)[1]) for a in args
                         if a.startswith("--shutdown-timeout=") and a.split("=", 1)[1].isdigit()), None)
        grace = spec.get("terminationGracePeriodSeconds")
        if sleep is None:
            errs.append(f"{w}: no preStop sleep; routed requests can still arrive after the pod leaves the pool")
        if shutdown is None:
            errs.append(f"{w}: no --shutdown-timeout; vLLM aborts in-flight requests on SIGTERM")
        if grace is None:
            errs.append(f"{w}: no terminationGracePeriodSeconds; the default 30 s cuts the drain")
        elif sleep is not None and shutdown is not None and grace <= sleep + shutdown:
            errs.append(f"{w}: terminationGracePeriodSeconds {grace} must exceed preStop {sleep} + "
                        f"--shutdown-timeout {shutdown}")
    return errs


def _matches(selector: dict, labels: dict) -> bool:
    return all(labels.get(k) == v for k, v in selector.items())


def validate_dir(path: Path) -> list[str]:
    """All problems found in one manifests directory (one namespace)."""
    path = Path(path)
    errs: list[str] = []
    docs = load_dir(path)
    if not docs:
        return [f"{path}: no YAML documents"]
    namespaces = {d.get("metadata", {}).get("namespace") for _, d in docs}
    if len(namespaces) != 1 or None in namespaces:
        errs.append(f"{path.name}: every object needs the same explicit namespace, found {namespaces}")
    by_kind: dict[str, list[dict]] = {}
    for f, d in docs:
        key = (d.get("apiVersion"), d.get("kind"))
        if key not in KINDS:
            errs.append(f"{path.name}/{f}: unexpected apiVersion/kind {key}")
        by_kind.setdefault(d.get("kind"), []).append(d)

    gateways = {g["metadata"]["name"] for g in by_kind.get("Gateway", [])}
    for g in by_kind.get("Gateway", []):
        if g["spec"].get("gatewayClassName") not in GATEWAY_CLASSES:
            errs.append(f"{path.name}: Gateway class {g['spec'].get('gatewayClassName')!r} is not a GKE "
                        f"class from the sources {sorted(GATEWAY_CLASSES)}")
    pools = {p["metadata"]["name"]: p for p in by_kind.get("InferencePool", [])}
    for r in by_kind.get("HTTPRoute", []):
        for pr in r["spec"].get("parentRefs", []):
            if pr.get("kind", "Gateway") == "Gateway" and pr["name"] not in gateways:
                errs.append(f"{path.name}: HTTPRoute {r['metadata']['name']} has parent Gateway "
                            f"{pr['name']!r}, which is not defined here")
        for rule in r["spec"].get("rules", []):
            for b in rule.get("backendRefs", []):
                if b.get("kind") == "InferencePool" and b["name"] not in pools:
                    errs.append(f"{path.name}: HTTPRoute backend InferencePool {b['name']!r} is not defined")
    for o in by_kind.get("InferenceObjective", []):
        sp = o.get("spec", {})
        if "poolRef" in sp:
            errs.append(f"{path.name}: InferenceObjective {o['metadata']['name']} uses poolRef, removed in "
                        f"llm-d.ai/v1; use poolRefs")
        for ref in sp.get("poolRefs", []):
            if ref["name"] not in pools:
                errs.append(f"{path.name}: InferenceObjective {o['metadata']['name']} targets unknown pool "
                            f"{ref['name']!r}")

    # Workloads: TPU shape, connectors, and the pod templates the pools can select.
    templates: list[tuple[str, dict, str | None]] = []
    for kind in ("Deployment", "LeaderWorkerSet", "DisaggregatedSet"):
        for d in by_kind.get(kind, []):
            name = d["metadata"]["name"]
            if kind == "Deployment" and d["spec"].get("strategy", {}).get("type") != "Recreate" and any(
                    TPU_RESOURCE in str(t) for _, t in pod_templates(d)):
                errs.append(f"{path.name}: TPU Deployment {name} should use strategy Recreate "
                            f"(fixed-size TPU node pools)")
            sizes = _role_sizes(d) if kind == "DisaggregatedSet" else None
            for where, tpl in pod_templates(d):
                role = where.split("[")[1].split("]")[0] if kind == "DisaggregatedSet" else None
                hosts = sizes[role] if sizes else lws_size(d)
                errs += check_tpu_template(f"{path.name}/{name}.{where}", tpl, hosts)
                errs += check_connectors(f"{path.name}/{name}.{where}", tpl, role)
                errs += check_serving_lifecycle(f"{path.name}/{name}.{where}", tpl)
                templates.append((f"{name}.{where}", tpl, role))

    cfgs = {}
    for where, cfg in epp_configs(docs):
        e, info = check_epp_config(f"{path.name}/{where}", cfg)
        errs += e
        cfgs[where] = info

    for pname, pool in pools.items():
        sp = pool["spec"]
        sel = (sp.get("selector") or {}).get("matchLabels") or {}
        ports = [p["number"] for p in sp.get("targetPorts", [])]
        if not sel:
            errs.append(f"{path.name}: InferencePool {pname} has an empty selector")
        if not 1 <= len(ports) <= 8 or len(set(ports)) != len(ports):
            errs.append(f"{path.name}: InferencePool {pname} needs 1 to 8 unique targetPorts, got {ports}")
        epr = sp.get("endpointPickerRef") or {}
        if not epr.get("name") or not (epr.get("port") or {}).get("number"):
            errs.append(f"{path.name}: InferencePool {pname} endpointPickerRef needs a name and a port")
        if epr.get("failureMode", "FailClose") not in ("FailOpen", "FailClose"):
            errs.append(f"{path.name}: InferencePool {pname} failureMode must be FailOpen or FailClose")
        selected = [(n, t, r) for n, t, r in templates
                    if _matches(sel, ((t.get("metadata") or {}).get("labels") or {}))]
        if not selected:
            errs.append(f"{path.name}: InferencePool {pname} selector {sel} matches no pod template here; "
                        f"the EPP would have no endpoints")
        roles_seen = set()
        for n, t, _ in selected:
            labels = (t.get("metadata") or {}).get("labels") or {}
            if "llm-d.ai/role" in labels:
                if labels["llm-d.ai/role"] not in ROLES:
                    errs.append(f"{path.name}: {n} has unknown llm-d.ai/role {labels['llm-d.ai/role']!r}")
                roles_seen.add(labels["llm-d.ai/role"])
            spec = t.get("spec", {})
            exposed = {p.get("containerPort") for c in spec.get("containers", []) + spec.get("initContainers", [])
                       for p in c.get("ports", [])}
            for port in ports:
                if port not in exposed:
                    errs.append(f"{path.name}: {n} is selected by {pname} but exposes no port {port}")
            for c in spec.get("containers", []):
                if "--headless" in [str(a) for a in c.get("args", [])]:
                    errs.append(f"{path.name}: {pname} selects {n}, a --headless worker that serves no HTTP")
        disagg = any(i.get("handler") == "disagg-profile-handler" for i in cfgs.values())
        if disagg:
            if not {"prefill", "decode"} <= roles_seen:
                errs.append(f"{path.name}: the EPP disaggregates but pool {pname} has roles {sorted(roles_seen)}; "
                            f"it needs pods labelled llm-d.ai/role prefill and decode")
            for n, t, _ in selected:
                if ((t.get("metadata") or {}).get("labels") or {}).get("llm-d.ai/role") == "decode":
                    side = [c for c in t["spec"].get("initContainers", [])
                            if str(c.get("image", "")).startswith(SIDECAR_IMAGE)]
                    if not side:
                        errs.append(f"{path.name}: decode template {n} has no routing sidecar ({SIDECAR_IMAGE})")
                    elif side[0].get("restartPolicy") != "Always":
                        errs.append(f"{path.name}: decode template {n}: run the routing sidecar as a native "
                                    f"sidecar (initContainer with restartPolicy: Always)")
    return errs


# ----------------------------------------------------------------------------------------------- #
# CLI                                                                                              #
# ----------------------------------------------------------------------------------------------- #

def _mutate(path: Path, file: str, fn) -> list[str]:
    """Validate a copy of ``path`` in memory with one document changed by ``fn``."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / path.name
        dst.mkdir()
        for f in path.glob("*.yaml"):
            docs = [d for d in yaml.safe_load_all(f.read_text()) if d is not None]
            if f.name == file:
                docs = [fn(copy.deepcopy(d)) for d in docs]
            (dst / f.name).write_text(yaml.safe_dump_all(docs, sort_keys=False))
        return validate_dir(dst)


def cpu_smoke() -> bool:
    ok = True
    dirs = sorted(p for p in MANIFESTS.iterdir() if p.is_dir())
    print(f"{'directory':<17} {'file':<26} {'apiVersion':<31} kind")
    for d in dirs:
        for f, api, kind in inventory(d):
            print(f"{d.name:<17} {f:<26} {api:<31} {kind}")
    for d in dirs:
        problems = validate_dir(d)
        print(f"{d.name}: {'OK' if not problems else 'FAILED'}")
        for p in problems:
            print("  " + p)
        ok &= not problems

    pd = MANIFESTS / "pd-tpu7x"
    base = MANIFESTS / "baseline-v6e"

    def doc_spelling(d):
        if d["kind"] == "DisaggregatedSet":
            c = d["spec"]["roles"][1]["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]
            c["args"] = [a.replace("TPURaidenConnector", "TpuRaidenConnector") for a in c["args"]]
        return d

    def eight_chips(d):
        if d["kind"] == "DisaggregatedSet":
            c = d["spec"]["roles"][0]["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]
            c["resources"] = {"requests": {TPU_RESOURCE: "8"}, "limits": {TPU_RESOURCE: "8"}}
        return d

    def wrong_label(d):
        d["spec"]["selector"]["matchLabels"]["llm-d.ai/model"] = "Qwen/Qwen3-32B"
        return d

    def no_roles(d):
        for t in (d["spec"]["roles"][0], d["spec"]["roles"][1]):
            t["spec"]["leaderWorkerTemplate"]["workerTemplate"]["metadata"]["labels"].pop("llm-d.ai/role")
        return d

    print("\nfour broken variants, each must be rejected:")
    for label, path, file, fn in (
            ("connector spelled as the user guide spells it", pd, "disaggregatedset.yaml", doc_spelling),
            ("8 chips requested on a 4-chip tpu7x host", pd, "disaggregatedset.yaml", eight_chips),
            ("InferencePool selector with the HF model id", base, "inferencepool.yaml", wrong_label),
            ("disaggregating EPP, pods without role labels", pd, "disaggregatedset.yaml", no_roles)):
        problems = _mutate(path, file, fn)
        print(f"  {label}: {'rejected' if problems else 'NOT REJECTED'}")
        for p in problems[:2]:
            print("    " + p)
        ok &= bool(problems)
    print("cpu-smoke: OK" if ok else "cpu-smoke: FAILED")
    return bool(ok)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("dirs", nargs="*", help="manifest directories (default: all under manifests/)")
    ap.add_argument("--cpu-smoke", action="store_true", help="validate all directories and broken variants")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return 0 if cpu_smoke() else 1
    dirs = [Path(d) for d in args.dirs] or sorted(p for p in MANIFESTS.iterdir() if p.is_dir())
    bad = 0
    for d in dirs:
        problems = validate_dir(d)
        print(f"{d}: {'OK' if not problems else f'{len(problems)} problem(s)'}")
        for p in problems:
            print("  " + p)
        bad += len(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

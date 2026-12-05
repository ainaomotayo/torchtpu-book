"""Tests for code/ch20_llm_d/manifests/ and validate_manifests.py.

Hand checks against the sources:
* llm-d "Google Cloud TPU" (https://llm-d.ai/docs/infrastructure/providers/gke/tpu):
  ct6e-standard-8t is tpu-v6e-slice / 2x4 with google.com/tpu: 8 and 8 devices; tpu7x-standard-4t
  is tpu7x / 2x2x1 with google.com/tpu: 4 and 8 devices; two of them form 2x2x2, 16 devices, one
  pod per host under a LeaderWorkerSet.
* llm-d InferencePool API reference (https://llm-d.ai/docs/api-reference/inferencepool):
  inference.networking.k8s.io/v1, selector.matchLabels, 1 to 8 unique targetPorts,
  endpointPickerRef with name and port, failureMode FailOpen or FailClose.
* llm-d InferenceObjective API reference (https://llm-d.ai/docs/api-reference/inferenceobjective):
  llm-d.ai/v1 with spec.poolRefs (poolRef removed).
* vLLM-TorchTPU's src/vllm_torchtpu/distributed/kv_transfer/tpu_connector.py
  (https://github.com/vllm-project/vllm-torchtpu) defines TPURaidenConnector; no class
  TpuRaidenConnector exists.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "ch20_llm_d"
MANIFESTS = CODE / "manifests"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


vm = _load("ch20_validate_manifests_t", CODE / "validate_manifests.py")

SOURCE_KINDS = {
    ("gateway.networking.k8s.io/v1", "Gateway"),
    ("gateway.networking.k8s.io/v1", "HTTPRoute"),
    ("inference.networking.k8s.io/v1", "InferencePool"),
    ("llm-d.ai/v1", "InferenceObjective"),
    ("leaderworkerset.x-k8s.io/v1", "LeaderWorkerSet"),
    ("disaggregatedset.x-k8s.io/v1", "DisaggregatedSet"),
    ("apps/v1", "Deployment"),
    ("v1", "Service"),
    ("v1", "ConfigMap"),
}
YAML_FILES = sorted(MANIFESTS.rglob("*.yaml"))
DIRS = sorted(p for p in MANIFESTS.iterdir() if p.is_dir())


def _docs():
    for f in YAML_FILES:
        for d in yaml.safe_load_all(f.read_text()):
            if d is not None:
                yield f, d


def test_there_are_three_deployment_shapes():
    assert [d.name for d in DIRS] == ["baseline-v6e", "multihost-tpu7x", "pd-tpu7x"]
    assert len(YAML_FILES) == 17


@pytest.mark.parametrize("path", YAML_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_yaml_loads_with_a_source_kind(path):
    docs = [d for d in yaml.safe_load_all(path.read_text()) if d is not None]
    assert docs
    for d in docs:
        assert (d["apiVersion"], d["kind"]) in SOURCE_KINDS, (d["apiVersion"], d["kind"])
        assert d["metadata"]["name"] and d["metadata"]["namespace"]


def test_validator_kinds_match_the_test_set():
    assert vm.KINDS == SOURCE_KINDS


def test_each_kind_appears():
    seen = {(d["apiVersion"], d["kind"]) for _, d in _docs()}
    assert seen == SOURCE_KINDS


def test_epp_configs_are_endpoint_picker_configs():
    found = 0
    for f, d in _docs():
        if d["kind"] == "ConfigMap":
            cfg = yaml.safe_load(d["data"]["epp-config.yaml"])
            assert (cfg["apiVersion"], cfg["kind"]) == ("llm-d.ai/v1", "EndpointPickerConfig")
            found += 1
    assert found == 3


# ---- TPU resources and node selectors ------------------------------------------------------- #

SHAPES = {  # (accelerator, topology) -> (chips per pod, devices in the slice)
    ("tpu-v6e-slice", "2x4"): (8, 8),
    ("tpu7x", "2x2x1"): (4, 8),
    ("tpu7x", "2x2x2"): (4, 16),
}


def _tpu_templates():
    for f, d in _docs():
        for where, tpl in vm.pod_templates(d):
            spec = tpl["spec"]
            for c in spec["containers"]:
                if "google.com/tpu" in (c.get("resources", {}).get("limits") or {}):
                    yield f"{f.parent.name}/{d['metadata']['name']}.{where}", tpl, c


def test_tpu_requests_and_node_selectors_are_well_formed():
    rows = list(_tpu_templates())
    assert len(rows) == 5          # baseline, prefill, decode, multihost leader and worker
    for where, tpl, c in rows:
        ns = tpl["spec"]["nodeSelector"]
        shape = (ns["cloud.google.com/gke-tpu-accelerator"], ns["cloud.google.com/gke-tpu-topology"])
        assert shape in SHAPES, (where, shape)
        chips, devices = SHAPES[shape]
        res = c["resources"]
        assert res["requests"]["google.com/tpu"] == res["limits"]["google.com/tpu"] == str(chips), where
        args = [str(a) for a in c["args"]]
        prod = 1
        for flag in vm.PARALLEL_FLAGS:
            v = vm.arg_value(args, flag)
            prod *= int(v) if v else 1
        assert prod == devices, (where, prod, devices)
        assert tpl["metadata"]["annotations"]["cluster-autoscaler.kubernetes.io/safe-to-evict"] == "false"


def test_multihost_lws_has_one_pod_per_host_and_headless_worker():
    d = next(d for _, d in _docs() if d["kind"] == "LeaderWorkerSet")
    lwt = d["spec"]["leaderWorkerTemplate"]
    assert lwt["size"] == 2
    leader = lwt["leaderTemplate"]["spec"]["containers"][0]["args"]
    worker = lwt["workerTemplate"]["spec"]["containers"][0]["args"]
    assert "--headless" in worker and "--headless" not in leader
    assert "--node-rank=0" in leader and "--node-rank=$(LWS_WORKER_INDEX)" in worker
    assert "llm-d.ai/inferenceServing" not in lwt["workerTemplate"]["metadata"]["labels"]


# ---- KV connectors -------------------------------------------------------------------------- #

def test_kv_transfer_configs_parse_and_use_the_code_spelling():
    roles = {}
    for f, d in _docs():
        if d["kind"] != "DisaggregatedSet":
            continue
        for role in d["spec"]["roles"]:
            c = role["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]
            cfg = json.loads(vm.arg_value([str(a) for a in c["args"]], "--kv-transfer-config"))
            roles[role["name"]] = cfg
    assert roles["decode"]["kv_connector"] == "TPURaidenConnector"
    assert roles["decode"]["kv_role"] == "kv_consumer"
    pre = roles["prefill"]
    assert pre["kv_connector"] == "TPUMultiConnector"
    kids = pre["kv_connector_extra_config"]["connectors"]
    assert [k["kv_connector"] for k in kids] == ["TPURaidenOffloadingConnector", "TPURaidenConnector"]
    assert kids[0]["kv_connector_extra_config"]["cpu_bytes_to_use"] == 64 * 2**30
    assert kids[1]["kv_role"] == "kv_producer"
    text = "".join(p.read_text() for p in YAML_FILES)
    assert "TpuRaidenConnector" not in text.replace("spelling TpuRaidenConnector", "")


def test_connector_classes_exist_in_vllm_torchtpu_source():
    if not os.environ.get("VLLM_TORCHTPU_SRC"):
        pytest.skip("set VLLM_TORCHTPU_SRC to the src/ directory of a vllm-torchtpu checkout")
    src = Path(os.environ["VLLM_TORCHTPU_SRC"])
    for cls, module in vm.CONNECTORS.items():
        f = src / (module.replace(".", "/") + ".py")
        assert f"class {cls}(" in f.read_text(), (cls, f)
    assert "class TpuRaidenConnector" not in (src / "vllm_torchtpu/distributed/kv_transfer/tpu_connector.py").read_text()


# ---- the validator --------------------------------------------------------------------------- #

@pytest.mark.parametrize("d", DIRS, ids=lambda p: p.name)
def test_shipped_manifests_validate(d):
    assert vm.validate_dir(d) == []


def _variant(d: Path, file: str, fn):
    return vm._mutate(d, file, fn)


def test_validator_rejects_misconfigured_pool():
    def bad(doc):
        doc["spec"]["selector"]["matchLabels"]["llm-d.ai/model"] = "qwen3"
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "inferencepool.yaml", bad)
    assert any("matches no pod template" in e for e in errs)


def test_validator_rejects_wrong_target_port():
    def bad(doc):
        doc["spec"]["targetPorts"] = [{"number": 8200}]
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "inferencepool.yaml", bad)
    assert any("exposes no port 8200" in e for e in errs)


def test_validator_rejects_missing_node_selector_and_wrong_parallelism():
    def bad(doc):
        spec = doc["spec"]["template"]["spec"]
        spec["nodeSelector"].pop("cloud.google.com/gke-tpu-topology")
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "modelserver.yaml", bad)
    assert any("node selectors" in e for e in errs)

    def tp4(doc):
        c = doc["spec"]["template"]["spec"]["containers"][0]
        c["args"] = [a.replace("--tensor-parallel-size=8", "--tensor-parallel-size=4") for a in c["args"]]
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "modelserver.yaml", tp4)
    assert any("TP x DP x PCP = 4" in e for e in errs)


def test_validator_rejects_pool_selecting_headless_workers():
    def bad(doc):
        tpl = doc["spec"]["leaderWorkerTemplate"]["workerTemplate"]
        tpl["metadata"]["labels"]["llm-d.ai/inferenceServing"] = "true"
        tpl["spec"]["containers"][0]["ports"] = [{"containerPort": 8000}]
        return doc
    errs = _variant(MANIFESTS / "multihost-tpu7x", "leaderworkerset.yaml", bad)
    assert any("--headless worker" in e for e in errs)


def test_validator_rejects_bad_epp_config():
    def bad(doc):
        cfg = yaml.safe_load(doc["data"]["epp-config.yaml"])
        cfg["schedulingProfiles"][0]["plugins"].append({"pluginRef": "no-such-scorer"})
        doc["data"]["epp-config.yaml"] = yaml.safe_dump(cfg)
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "epp-config.yaml", bad)
    assert any("undeclared plugin 'no-such-scorer'" in e for e in errs)

    def no_handler(doc):
        cfg = yaml.safe_load(doc["data"]["epp-config.yaml"])
        cfg["plugins"] = [p for p in cfg["plugins"] if p["type"] != "disagg-profile-handler"]
        doc["data"]["epp-config.yaml"] = yaml.safe_dump(cfg)
        return doc
    errs = _variant(MANIFESTS / "pd-tpu7x", "epp-config.yaml", no_handler)
    assert any("profile handler" in e for e in errs)


def test_validator_rejects_poolref_and_missing_sidecar():
    def old(doc):
        doc["spec"]["poolRef"] = doc["spec"].pop("poolRefs")[0]
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "inferenceobjectives.yaml", old)
    assert any("poolRef, removed" in e for e in errs)

    def nosidecar(doc):
        if doc["kind"] == "DisaggregatedSet":
            doc["spec"]["roles"][1]["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"].pop("initContainers")
        return doc
    errs = _variant(MANIFESTS / "pd-tpu7x", "disaggregatedset.yaml", nosidecar)
    assert any("no routing sidecar" in e for e in errs)


def test_cpu_smoke_runs():
    out = subprocess.run([sys.executable, str(CODE / "validate_manifests.py"), "--cpu-smoke"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.strip().endswith("cpu-smoke: OK")
    assert out.stdout.count(": rejected") == 4 and "NOT REJECTED" not in out.stdout


def _baseline_container(doc):
    return doc["spec"]["template"]["spec"]["containers"][0]


def test_validator_rejects_readiness_probe_on_health():
    """Regression: /health returns OK before the model is loaded (readiness probe guide)."""
    def bad(doc):
        if doc["kind"] == "Deployment":
            _baseline_container(doc)["readinessProbe"]["httpGet"]["path"] = "/health"
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "modelserver.yaml", bad)
    assert any("readinessProbe probes '/health'" in e for e in errs)


def test_validator_rejects_missing_startup_probe_on_multihost_and_pd():
    def no_startup_lws(doc):
        doc["spec"]["leaderWorkerTemplate"]["leaderTemplate"]["spec"]["containers"][0].pop("startupProbe")
        return doc
    errs = _variant(MANIFESTS / "multihost-tpu7x", "leaderworkerset.yaml", no_startup_lws)
    assert any("no startupProbe" in e for e in errs)

    def health_pd(doc):
        c = doc["spec"]["roles"][1]["spec"]["leaderWorkerTemplate"]["workerTemplate"]["spec"]["containers"][0]
        c["readinessProbe"]["httpGet"]["path"] = "/health"
        return doc
    errs = _variant(MANIFESTS / "pd-tpu7x", "disaggregatedset.yaml", health_pd)
    assert any("readinessProbe probes '/health'" in e for e in errs)


def test_shipped_serving_pods_probe_models_and_drain():
    for f, d in _docs():
        for where, tpl in vm.pod_templates(d) if d["kind"] in ("Deployment", "LeaderWorkerSet", "DisaggregatedSet") else []:
            assert vm.check_serving_lifecycle(f"{f.name}.{where}", tpl) == []


def test_validator_rejects_missing_drain_settings():
    def no_drain(doc):
        c = _baseline_container(doc)
        c.pop("lifecycle")
        c["args"] = [a for a in c["args"] if not a.startswith("--shutdown-timeout")]
        doc["spec"]["template"]["spec"].pop("terminationGracePeriodSeconds")
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "modelserver.yaml",
                    lambda d: no_drain(d) if d["kind"] == "Deployment" else d)
    joined = "\n".join(errs)
    assert "no preStop sleep" in joined and "no --shutdown-timeout" in joined
    assert "no terminationGracePeriodSeconds" in joined


def test_validator_rejects_grace_period_not_above_drain():
    def short(doc):
        doc["spec"]["template"]["spec"]["terminationGracePeriodSeconds"] = 60
        return doc
    errs = _variant(MANIFESTS / "baseline-v6e", "modelserver.yaml",
                    lambda d: short(d) if d["kind"] == "Deployment" else d)
    assert any("must exceed preStop 15 + --shutdown-timeout 45" in e for e in errs)


def test_baseline_and_multihost_use_the_graceful_shutdown_guide_values():
    base = next(d for f, d in _docs() if d["kind"] == "Deployment" and "baseline" in str(f))
    spec = base["spec"]["template"]["spec"]
    assert spec["terminationGracePeriodSeconds"] == 75
    assert "--shutdown-timeout=45" in spec["containers"][0]["args"]
    assert spec["containers"][0]["lifecycle"]["preStop"]["sleep"]["seconds"] == 15

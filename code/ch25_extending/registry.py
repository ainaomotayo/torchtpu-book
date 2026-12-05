#!/usr/bin/env python3
"""A CPU-only model of vLLM-TorchTPU's staged patch registry (chapter 25).

vLLM-TorchTPU is a vLLM platform plugin, not a fork. Every change it makes to upstream vLLM
code at run time is one entry in an ordered `PATCHES` tuple in
`src/vllm_torchtpu/patch_registry.py`, and the plugin's lifecycle entry points call
`apply(stage, model_config=...)` to install them. This module reproduces that contract in
plain Python so you can read it, run it and test it on a laptop, with no vLLM, torch or TPU.

What it mirrors, and where each rule comes from:

  * Five stages: import, platform_activation, engine_core, worker_init, model_load; the
    `_ACTIVE` (platform_activation, worker_init) and `_ENGINE` (_ACTIVE + engine_core)
    shorthands. Sources: src/vllm_torchtpu/patch_registry.py in
    https://github.com/vllm-project/vllm-torchtpu and the TPU patch mechanism guide,
    https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/tpu_patch_mechanism/
  * A target is "module:callable" (the module is imported lazily and the callable invoked) or a
    bare module path (imported for its side effects). The exact target string is the completion
    key.
  * Tuple order is application order within a stage. A completed target never runs again in the
    process; later eligible stages call its `refresh` target instead, if it has one.
  * With `model_config=True` the callback receives `model_config=` as a keyword argument
    (possibly None). Only a literal `False` return leaves the entry eligible for a later attempt;
    None and every other value mark it complete.
  * An exception propagates, stops that stage's pass, keeps earlier completions, and leaves the
    failing entry eligible. Nothing is rolled back.
  * Re-entry into a stage that is already being applied returns at once; a target that is
    executing is skipped by nested application. One RLock serializes everything.
  * Newly completed targets are logged as "Completed TPU patch callbacks at <stage>: ...".

What it adds, for demos and testing only:

  * `register(patch)` appends an entry. In vLLM-TorchTPU you edit the `PATCHES` tuple instead.
  * `swap("module:Qual.name", new)` replaces an attribute and records the original, and
    `unpatch()` restores every recorded original in reverse order and clears completion.
    vLLM-TorchTPU has no unpatch: its registry "does not roll back partial mutations", and its
    tests reload the registry module per test. An unpatch makes the demo and tests here
    self-cleaning; it is not part of the documented contract.
  * `events`, a list of what happened, in order; the chapter's patch registry animation follows it.

Usage:
  python code/ch25_extending/registry.py --cpu-smoke     # runs the demo, ends "cpu-smoke: OK"

There is no TPU path: the registry is pure Python on every host.
"""
from __future__ import annotations

import argparse
import importlib
import logging
import sys
import types
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable, Literal

Stage = Literal["import", "platform_activation", "engine_core", "worker_init", "model_load"]
STAGES: tuple[Stage, ...] = ("import", "platform_activation", "engine_core", "worker_init", "model_load")

# Spawned workers do not inherit the parent's patches, so shared patches name both the
# parent's activation stage and the worker's init stage.
ACTIVE: tuple[Stage, ...] = ("platform_activation", "worker_init")
# Patches read by the scheduler process too.
ENGINE: tuple[Stage, ...] = (*ACTIVE, "engine_core")

logger = logging.getLogger("ch25.patch_registry")


@dataclass(frozen=True)
class Patch:
    """One registry entry: what to run, at which stages, and how to refresh late bindings."""

    target: str
    stages: tuple[Stage, ...]
    model_config: bool = False
    refresh: str | None = None


def _resolve(dotted: str) -> tuple[Any, str]:
    """'pkg.mod:Class.attr' -> (owner object, 'attr')."""
    module_name, _, qual = dotted.partition(":")
    if not qual:
        raise ValueError(f"expected 'module:attribute', got {dotted!r}")
    owner: Any = importlib.import_module(module_name)
    *path, name = qual.split(".")
    for part in path:
        owner = getattr(owner, part)
    return owner, name


class PatchRegistry:
    """Ordered, process-local, staged patches with retry-on-False and refresh."""

    def __init__(self, patches: tuple[Patch, ...] = ()) -> None:
        self.patches: tuple[Patch, ...] = tuple(patches)
        self._applied: set[str] = set()
        self._applying: set[str] = set()
        self._active_stages: set[str] = set()
        self._lock = RLock()
        self._originals: list[tuple[Any, str, Any]] = []
        self.events: list[dict[str, Any]] = []
        # Optional: called after every event; its return value is stored with the event.
        self.observer: Callable[[], Any] | None = None

    def _event(self, **event: Any) -> None:
        if self.observer is not None:
            event["snapshot"] = self.observer()
        self.events.append(event)

    # -- registration --------------------------------------------------------------------------
    def register(self, patch: Patch) -> Patch:
        if any(p.target == patch.target for p in self.patches):
            raise ValueError(f"duplicate patch target: {patch.target}")
        for stage in patch.stages:
            if stage not in STAGES:
                raise ValueError(f"Unknown TPU patch stage: {stage}")
        self.patches += (patch,)
        return patch

    @property
    def applied(self) -> frozenset[str]:
        return frozenset(self._applied)

    # -- the contract ----------------------------------------------------------------------------
    def _invoke(self, target: str, **kwargs: Any) -> Any:
        module_name, _, name = target.partition(":")
        module = importlib.import_module(module_name)
        if name:
            return getattr(module, name)(**kwargs)
        return None

    def apply(self, stage: str, *, model_config: Any = None) -> list[str]:
        """Apply every eligible entry for `stage` once; return the targets completed now."""
        if stage not in STAGES:
            raise ValueError(f"Unknown TPU patch stage: {stage}")
        with self._lock:
            if stage in self._active_stages:
                self._event(stage=stage, kind="reentry")
                return []
            self._active_stages.add(stage)
            completed: list[str] = []
            try:
                for patch in self.patches:
                    if stage not in patch.stages:
                        self._event(stage=stage, kind="not_in_stage", target=patch.target)
                        continue
                    if patch.target in self._applying:
                        continue
                    if patch.target in self._applied:
                        if patch.refresh is not None:
                            self._invoke(patch.refresh)
                            self._event(stage=stage, kind="refresh", target=patch.target)
                        else:
                            self._event(stage=stage, kind="skip_done", target=patch.target)
                        continue
                    self._applying.add(patch.target)
                    try:
                        kwargs = {"model_config": model_config} if patch.model_config else {}
                        result = self._invoke(patch.target, **kwargs)
                    except Exception as exc:
                        self._event(stage=stage, kind="error", target=patch.target,
                                    error=f"{type(exc).__name__}: {exc}")
                        raise
                    finally:
                        self._applying.discard(patch.target)
                    if result is False:
                        self._event(stage=stage, kind="deferred", target=patch.target)
                        continue
                    self._applied.add(patch.target)
                    completed.append(patch.target)
                    self._event(stage=stage, kind="applied", target=patch.target)
            finally:
                self._active_stages.discard(stage)
                if completed:
                    logger.info("Completed TPU patch callbacks at %s: %s", stage, ", ".join(completed))
            return completed

    # -- additions for demos and tests -------------------------------------------------------------
    def swap(self, dotted: str, new: Any) -> Any:
        """Replace an attribute, remember the original for unpatch(), return the original."""
        owner, name = _resolve(dotted)
        original = getattr(owner, name)
        self._originals.append((owner, name, original))
        setattr(owner, name, new)
        return original

    def unpatch(self) -> int:
        """Restore every swapped attribute in reverse order. Not part of vLLM-TorchTPU."""
        restored = 0
        while self._originals:
            owner, name, original = self._originals.pop()
            setattr(owner, name, original)
            restored += 1
        self._applied.clear()
        self._event(stage=None, kind="unpatch", restored=restored)
        return restored


# ---------------------------------------------------------------------------------------------
# The demo: a fake upstream engine, consumers that hold late bindings, and three patches shaped
# like real registry entries: a shared method swap (_ACTIVE), a function swap with a refresh
# target (_ENGINE), and a model-gated patch (platform_activation + model_load, model_config=True).
# ---------------------------------------------------------------------------------------------

UPSTREAM = "ch25_fake_vllm.layers.layernorm"
LLAMA = "ch25_fake_vllm.models.llama"
QWEN = "ch25_fake_vllm.models.qwen"
PATCHES_MOD = "ch25_fake_tpu_patches"
CONSUMERS = (LLAMA, QWEN)


def _install_fake_modules() -> None:
    """Create the fake upstream package, one consumer module, and nothing TPU-specific."""
    for name in ("ch25_fake_vllm", "ch25_fake_vllm.layers", "ch25_fake_vllm.models"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules.pop(QWEN, None)

    up = types.ModuleType(UPSTREAM)

    class RMSNorm:
        def forward_oot(self, x: float) -> str:
            return "upstream"

    def rms_norm(x: float) -> str:
        return "upstream"

    up.RMSNorm = RMSNorm
    up.rms_norm = rms_norm
    sys.modules[UPSTREAM] = up

    llama = types.ModuleType(LLAMA)

    class LlamaAttention:
        def forward(self, x: float) -> str:
            return "upstream"

    llama.LlamaAttention = LlamaAttention
    llama.rms_norm = up.rms_norm          # `from ...layernorm import rms_norm`: its own binding
    sys.modules[LLAMA] = llama


def build_demo_registry() -> PatchRegistry:
    _install_fake_modules()
    reg = PatchRegistry()
    mod = types.ModuleType(PATCHES_MOD)
    sys.modules[PATCHES_MOD] = mod

    def tpu_forward_oot(self: Any, x: float) -> str:
        return "TPU"

    def tpu_rms_norm(x: float) -> str:
        return "TPU"

    def tpu_attention_forward(self: Any, x: float) -> str:
        return "TPU"

    def patch_rmsnorm_forward() -> None:
        reg.swap(f"{UPSTREAM}:RMSNorm.forward_oot", tpu_forward_oot)

    def patch_rms_norm_function() -> None:
        reg.swap(f"{UPSTREAM}:rms_norm", tpu_rms_norm)
        refresh_rms_norm_bindings()

    def refresh_rms_norm_bindings() -> None:
        # Rebind every consumer that holds a stale `from ... import rms_norm`; safe to repeat.
        for name in CONSUMERS:
            consumer = sys.modules.get(name)
            if consumer is not None and consumer.rms_norm is not tpu_rms_norm:
                reg.swap(f"{name}:rms_norm", tpu_rms_norm)

    def maybe_patch_llama(model_config: Any = None) -> bool | None:
        if model_config is None or "LlamaForCausalLM" not in (model_config.architectures or []):
            return False                       # not this model, or no config yet: retry later
        reg.swap(f"{LLAMA}:LlamaAttention.forward", tpu_attention_forward)
        return None                            # done

    mod.patch_rmsnorm_forward = patch_rmsnorm_forward
    mod.patch_rms_norm_function = patch_rms_norm_function
    mod.refresh_rms_norm_bindings = refresh_rms_norm_bindings
    mod.maybe_patch_llama = maybe_patch_llama
    mod.original_rms_norm = sys.modules[UPSTREAM].rms_norm

    reg.register(Patch(f"{PATCHES_MOD}:patch_rmsnorm_forward", ACTIVE))
    reg.register(Patch(f"{PATCHES_MOD}:patch_rms_norm_function", ENGINE,
                       refresh=f"{PATCHES_MOD}:refresh_rms_norm_bindings"))
    reg.register(Patch(f"{PATCHES_MOD}:maybe_patch_llama", ("platform_activation", "model_load"),
                       model_config=True))
    return reg


def current_behaviour() -> dict[str, str]:
    up = sys.modules[UPSTREAM]
    out = {
        "RMSNorm.forward_oot": up.RMSNorm().forward_oot(1.0),
        "llama.rms_norm": sys.modules[LLAMA].rms_norm(1.0),
        "LlamaAttention.forward": sys.modules[LLAMA].LlamaAttention().forward(1.0),
    }
    if QWEN in sys.modules:
        out["qwen.rms_norm"] = sys.modules[QWEN].rms_norm(1.0)
    return out


def _load_late_consumer() -> None:
    """A module first imported after the patch, through a path that kept the original."""
    qwen = types.ModuleType(QWEN)
    qwen.rms_norm = sys.modules[PATCHES_MOD].original_rms_norm
    sys.modules[QWEN] = qwen


def run_demo() -> dict[str, Any]:
    """Walk the lifecycle a vLLM-TorchTPU server goes through and record every step."""
    reg = build_demo_registry()
    reg.observer = current_behaviour
    llama = types.SimpleNamespace(architectures=["LlamaForCausalLM"])
    steps: list[dict[str, Any]] = [{"call": "start", "completed": [], "applied": [],
                                    "behaviour": current_behaviour()}]

    def step(call: str, stage: str, **kw: Any) -> None:
        n = len(reg.events)
        done = reg.apply(stage, **kw)
        steps.append({"call": call, "stage": stage, "completed": done, "events": reg.events[n:],
                      "behaviour": current_behaviour(), "applied": sorted(reg.applied)})

    step("apply('platform_activation')", "platform_activation", model_config=None)
    _load_late_consumer()
    steps.append({"call": "late import of models.qwen", "completed": [], "applied": sorted(reg.applied),
                  "behaviour": current_behaviour()})
    step("apply('engine_core')", "engine_core")
    step("apply('worker_init')", "worker_init")
    step("apply('model_load', model_config=llama)", "model_load", model_config=llama)
    step("apply('model_load', model_config=llama)", "model_load", model_config=llama)
    restored = reg.unpatch()
    steps.append({"call": "unpatch()", "completed": [], "applied": sorted(reg.applied),
                  "behaviour": current_behaviour(), "restored": restored})
    return {"registry": reg, "steps": steps, "events": list(reg.events)}


def _short(target: str) -> str:
    return target.split(":", 1)[1]


def cpu_smoke() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    res = run_demo()
    for s in res["steps"]:
        done = ", ".join(_short(t) for t in s["completed"]) or "-"
        beh = "  ".join(f"{k}={v}" for k, v in s["behaviour"].items())
        print(f"{s['call']:<42} completed: {done}")
        print(f"{'':<4}{beh}")
    st = res["steps"]
    kinds = [(e["stage"], e["kind"], _short(e.get("target", ":-"))) for e in res["events"]]
    assert set(st[0]["behaviour"].values()) == {"upstream"}
    # platform_activation: both shared patches complete; the model patch defers (returns False).
    assert [_short(t) for t in st[1]["completed"]] == ["patch_rmsnorm_forward", "patch_rms_norm_function"]
    assert ("platform_activation", "deferred", "maybe_patch_llama") in kinds
    assert st[1]["behaviour"]["llama.rms_norm"] == "TPU"
    assert st[1]["behaviour"]["LlamaAttention.forward"] == "upstream"
    # A late consumer holds the original binding until the next eligible stage refreshes it.
    assert st[2]["behaviour"]["qwen.rms_norm"] == "upstream"
    assert st[3]["completed"] == [] and st[3]["behaviour"]["qwen.rms_norm"] == "TPU"
    assert ("engine_core", "refresh", "patch_rms_norm_function") in kinds
    # worker_init in this process: everything shared is already done.
    assert st[4]["completed"] == []
    # model_load with a matching config completes the model patch, exactly once.
    assert [_short(t) for t in st[5]["completed"]] == ["maybe_patch_llama"]
    assert st[5]["behaviour"]["LlamaAttention.forward"] == "TPU"
    assert st[6]["completed"] == []
    # unpatch (an addition for demos and tests) restores upstream behaviour everywhere.
    assert set(st[-1]["behaviour"].values()) == {"upstream"}, st[-1]["behaviour"]
    print("cpu-smoke: OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cpu-smoke", action="store_true", help="run the demo and its checks")
    args = ap.parse_args(argv)
    if args.cpu_smoke:
        return cpu_smoke()
    ap.print_help()
    print("\nThe registry is pure Python and has no TPU path; run with --cpu-smoke.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

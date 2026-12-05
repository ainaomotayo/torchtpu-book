#!/usr/bin/env python3
"""A tiny GRPO loop with a rollout worker, a trainer and weight sync, with or without Ray (chapter 15).

The task: a prompt is two digits ``(a, b)``; the policy answers with one of 19 tokens, ``0 .. 18``;
the reward is 1 if the answer is ``a + b`` and 0 otherwise. A random policy scores about 1/19.

One iteration is the GRPO loop of the chapter:

1. **rollout**: the rollout worker samples a group of ``group_size`` answers per prompt from its copy
   of the policy, and records the log-probabilities it sampled them with and its policy version;
2. **reward**: the driver scores each answer;
3. **advantage**: the driver turns each group's rewards into group-relative advantages
   (``advantages.grpo_advantages``);
4. **update**: the trainer takes ``inner_steps`` AdamW steps on the clipped surrogate loss, which
   bumps its policy version;
5. **weight sync**: every ``sync_every`` iterations the trainer's weights go to the rollout worker,
   and both sides report a SHA-256 fingerprint of the weights so the driver can check that the
   rollout worker holds exactly the version it says it holds.

The driver also times rollout, update and sync separately, so you can see where an iteration goes.

CPU (laptop, no TPU; Ray optional):

    python code/ch15_rl/grpo_loop.py --cpu-smoke

runs the worked advantage examples, then 40 iterations in one process (no Ray) and checks that the
mean reward rises, that every rollout used the policy version the driver expected and that the
weight fingerprints matched after every sync, and prints the time split. It repeats a short run
with ``sync_every=4`` to show bounded staleness. If Ray is installed (``pip install ray``) it then
runs the same loop with the rollout worker and the trainer as Ray actors on a local Ray instance
(``num_cpus=1`` each), the weights passing through Ray's object store; if Ray is not installed it
prints a skip line. It ends with "cpu-smoke: OK" and exits 0, or names the failed check and exits 1.

Ray, explicitly (CPU actors, or TPU actors when TorchTPU and a TPU are present):

    python code/ch15_rl/grpo_loop.py --ray [--iterations 40]

TPU (a TPU VM with TorchTPU and Ray installed):

    python code/ch15_rl/grpo_loop.py --tpu

starts the two actors with ``resources={"TPU": 1}`` each, so Ray gives each its own TPU device
(isolated through ``TPU_VISIBLE_CHIPS``, per Anyscale's Ray + TorchTPU announcement) and both run
the policy on ``torch.device("tpu")``. Each actor reports the ``TPU_VISIBLE_CHIPS`` it was given.
Without Ray or TorchTPU it exits 2.

Where the pieces come from:

* ``ToyPolicy``, ``RolloutWorker``, ``TrainerWorker``, ``grpo_policy_loss`` and the driver loop are
  based on ``ToyPolicy``, ``RolloutWorker``, ``TrainerWorker``, ``grpo_policy_loss`` and
  ``RayTpuGrpoPipeline`` in the author's sample code (Apache 2.0, see NOTICE),
  https://github.com/ainaomotayo/torchtpu-sprint-26h4/blob/main/code/sample_03_torchtitan_simple_fsdp_scan_and_ray_grpo.py.
  New here: the fingerprint and version checks and the time split.
* The non-colocated layout (rollout and trainer on separate devices), weights through Ray's object
  store, and the ``[ref]`` wrapper that stops Ray from resolving the ObjectRef on the way in:
  TorchTitan's experiments/tpu/rl_nc_ray (README.md and grpo.py, ``pull_model_state_dict``),
  https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/tpu/rl_nc_ray/.
* The loss: the per-token clipped surrogate of TorchTitan's experiments/rl/losses/dapo.py with one
  symmetric clip, which is what ``GRPOLoss`` in losses/grpo.py configures (``clip_eps = 0.2``),
  https://github.com/google-pytorch/torchtitan/blob/main/torchtitan/experiments/rl/.
  TorchTitan clamps the log-ratio to +-10 before ``exp``; this file does the same.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import statistics
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from advantages import EXAMPLES, grpo_advantages, groups_with_signal  # noqa: E402

N_ANSWERS = 19        # answers 0 .. 18 for a + b with a, b in 0 .. 9
MAX_LOG_RATIO = 10.0  # TorchTitan's experiments/rl/losses/dapo.py: _MAX_LOG_RATIO


def tpu_available() -> bool:
    """True when the TorchTPU backend is registered and a TPU is attached."""
    try:
        acc = torch.accelerator.current_accelerator()
    except Exception:
        return False
    return acc is not None and acc.type == "tpu"


def ray_available() -> bool:
    try:
        import ray  # noqa: F401
    except ImportError:
        return False
    return True


def weights_fingerprint(state: Mapping[str, torch.Tensor]) -> str:
    """SHA-256 over parameter names, shapes, dtypes and bytes, in sorted name order (16 hex chars)."""
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().to("cpu").contiguous()
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def grpo_policy_loss(logprobs: torch.Tensor, old_logprobs: torch.Tensor, advantages: torch.Tensor,
                     mask: torch.Tensor, clip_eps: float = 0.2) -> torch.Tensor:
    """Per-token clipped surrogate ``-min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A)``, mean over mask."""
    log_ratio = torch.clamp(logprobs - old_logprobs, -MAX_LOG_RATIO, MAX_LOG_RATIO)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    token_loss = -torch.min(ratio * advantages, clipped * advantages)
    return (token_loss * mask).sum() / mask.sum().clamp(min=1)


class ToyPolicy(nn.Module):
    """Maps a prompt ``(a, b)`` to logits over the answers ``0 .. 18``."""

    def __init__(self, hidden: int = 64, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(10, hidden)
        self.mlp = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, N_ANSWERS))

    def forward(self, prompts: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.emb(prompts).flatten(1))


class RolloutWorker:
    """The sampler. In production this is a vLLM-TorchTPU or SGLang-TorchTPU engine."""

    def __init__(self, device: str = "cpu", seed: int = 0):
        self.device = torch.device(device)
        self.policy = ToyPolicy(seed=seed).to(self.device).eval()
        self.gen = torch.Generator(device="cpu").manual_seed(seed + 1)
        self.policy_version = -1  # nothing loaded yet
        self.visible_chips = os.environ.get("TPU_VISIBLE_CHIPS")  # set by Ray for {"TPU": 1} actors

    def info(self) -> dict:
        return {"device": str(self.device), "TPU_VISIBLE_CHIPS": self.visible_chips, "pid": os.getpid()}

    def load_weights(self, version: int, payload: list) -> dict:
        """Load a state dict passed as ``[state]`` or ``[ObjectRef]`` and report what is now held."""
        state = payload[0]
        if not isinstance(state, Mapping):  # an ObjectRef that Ray did not resolve for us
            import ray
            state = ray.get(state)
        self.policy.load_state_dict({k: v.to(self.device) for k, v in state.items()})
        self.policy_version = version
        return {"version": self.policy_version, "fingerprint": weights_fingerprint(self.policy.state_dict())}

    @torch.no_grad()
    def generate(self, prompts: torch.Tensor, group_size: int) -> dict:
        t0 = time.perf_counter()
        logits = self.policy(prompts.to(self.device)).float().cpu()
        answers = torch.multinomial(torch.softmax(logits, -1), group_size, replacement=True,
                                    generator=self.gen)
        old_lp = torch.log_softmax(logits, -1).gather(-1, answers)
        return {"answers": answers, "old_logprobs": old_lp, "version": self.policy_version,
                "seconds": time.perf_counter() - t0}


class TrainerWorker:
    """The policy update. In production this is a TorchTitan trainer (chapter 14)."""

    def __init__(self, device: str = "cpu", lr: float = 3e-3, seed: int = 0, clip_eps: float = 0.2,
                 inner_steps: int = 2):
        self.device = torch.device(device)
        self.policy = ToyPolicy(seed=seed).to(self.device)
        self.opt = torch.optim.AdamW(self.policy.parameters(), lr=lr, weight_decay=0.0)
        self.clip_eps = clip_eps
        self.inner_steps = inner_steps
        self.policy_version = 0  # bumped once per train_step

    def info(self) -> dict:
        return {"device": str(self.device), "TPU_VISIBLE_CHIPS": os.environ.get("TPU_VISIBLE_CHIPS"),
                "pid": os.getpid()}

    def export_weights(self) -> dict:
        state = {k: v.detach().to("cpu").clone() for k, v in self.policy.state_dict().items()}
        return {"version": self.policy_version, "state": state, "fingerprint": weights_fingerprint(state)}

    def train_step(self, prompts, answers, old_logprobs, advantages) -> dict:
        t0 = time.perf_counter()
        prompts, answers = prompts.to(self.device), answers.to(self.device)
        old_logprobs, advantages = old_logprobs.to(self.device), advantages.to(self.device)
        mask = torch.ones_like(old_logprobs)
        for _ in range(self.inner_steps):
            lp = torch.log_softmax(self.policy(prompts).float(), -1).gather(-1, answers)
            loss = grpo_policy_loss(lp, old_logprobs, advantages, mask, self.clip_eps)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        self.policy_version += 1
        return {"loss": float(loss.detach().cpu()), "version": self.policy_version,
                "seconds": time.perf_counter() - t0}


@dataclasses.dataclass
class GrpoConfig:
    iterations: int = 40
    prompts_per_iter: int = 16
    group_size: int = 8
    lr: float = 3e-3
    clip_eps: float = 0.2
    inner_steps: int = 2
    std_normalize: bool = True
    sync_every: int = 1
    seed: int = 0


class GrpoLoop:
    """The driver: rollout, reward, advantage, update, weight sync, with checks and timings."""

    def __init__(self, cfg: GrpoConfig | None = None, *, use_ray: bool = False, on_tpu: bool = False):
        self.cfg = cfg or GrpoConfig()
        self._ray = None
        device = "tpu" if on_tpu else "cpu"
        r_args = (device, self.cfg.seed)
        t_args = (device, self.cfg.lr, self.cfg.seed, self.cfg.clip_eps, self.cfg.inner_steps)
        if use_ray:
            import ray
            if not ray.is_initialized():
                # Actor processes import this file's classes by module name when it is imported (as
                # in the tests), so put its directory on their PYTHONPATH, the way rl_nc_ray's
                # e2e_recipe_gke.sh passes PYTHONPATH in the job's runtime_env.
                here = str(Path(__file__).resolve().parent)
                pythonpath = os.pathsep.join(p for p in (here, os.environ.get("PYTHONPATH", "")) if p)
                ray.init(num_cpus=None if on_tpu else 2, include_dashboard=False, log_to_driver=False,
                         runtime_env={"env_vars": {"PYTHONPATH": pythonpath}})
            self._ray = ray
            res = {"resources": {"TPU": 1}} if on_tpu else {"num_cpus": 1}
            self.rollout = ray.remote(**res)(RolloutWorker).remote(*r_args)
            self.trainer = ray.remote(**res)(TrainerWorker).remote(*t_args)
        else:
            self.rollout = RolloutWorker(*r_args)
            self.trainer = TrainerWorker(*t_args)
        self.gen = torch.Generator().manual_seed(self.cfg.seed + 7)
        self.history: list[dict] = []
        self.syncs: list[dict] = []

    def _call(self, actor, method: str, *args):
        if self._ray is None:
            return getattr(actor, method)(*args)
        return self._ray.get(getattr(actor, method).remote(*args))

    def worker_info(self) -> dict:
        return {"rollout": self._call(self.rollout, "info"), "trainer": self._call(self.trainer, "info")}

    def sync_weights(self) -> dict:
        """Trainer -> rollout. Returns versions and fingerprints on both sides and the wall time."""
        t0 = time.perf_counter()
        exported = self._call(self.trainer, "export_weights")
        state = exported["state"]
        # Wrap the ObjectRef in a list so Ray hands the actor the ref itself instead of resolving it
        # on the way in (TorchTitan's experiments/tpu/rl_nc_ray/grpo.py, pull_model_state_dict).
        payload = [self._ray.put(state)] if self._ray is not None else [state]
        loaded = self._call(self.rollout, "load_weights", exported["version"], payload)
        rec = {"trainer_version": exported["version"], "rollout_version": loaded["version"],
               "trainer_fp": exported["fingerprint"], "rollout_fp": loaded["fingerprint"],
               "seconds": time.perf_counter() - t0}
        self.syncs.append(rec)
        return rec

    def sample_prompts(self) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = torch.randint(0, 10, (self.cfg.prompts_per_iter, 2), generator=self.gen)
        return prompts, prompts.sum(dim=-1)

    def run(self, iterations: int | None = None) -> list[dict]:
        sync = self.sync_weights()  # version 0 to the rollout worker before the first rollout
        for it in range(iterations or self.cfg.iterations):
            t_iter = time.perf_counter()
            prompts, expected = self.sample_prompts()
            t0 = time.perf_counter()
            roll = self._call(self.rollout, "generate", prompts, self.cfg.group_size)
            rollout_s = time.perf_counter() - t0
            rewards = (roll["answers"] == expected[:, None]).float().tolist()
            adv = torch.tensor(grpo_advantages(rewards, std_normalize=self.cfg.std_normalize))
            trainer_version_before = sync["trainer_version"] if not self.history else self.history[-1]["trainer_version"]
            t0 = time.perf_counter()
            metrics = self._call(self.trainer, "train_step", prompts, roll["answers"], roll["old_logprobs"], adv)
            train_s = time.perf_counter() - t0
            sync_s, synced = 0.0, None
            if (it + 1) % self.cfg.sync_every == 0:
                synced = self.sync_weights()
                sync_s = synced["seconds"]
            self.history.append({
                "iter": it,
                "mean_reward": statistics.fmean(r for g in rewards for r in g),
                "groups_with_signal": groups_with_signal(rewards),
                "loss": metrics["loss"],
                "rollout_version": roll["version"],
                "trainer_version": metrics["version"],
                # how many updates the trainer had made beyond the weights the rollout sampled with
                "staleness": trainer_version_before - roll["version"],
                "rollout_s": rollout_s, "train_s": train_s, "sync_s": sync_s,
                "iter_s": time.perf_counter() - t_iter,
                "sync_ok": None if synced is None else (
                    synced["trainer_version"] == synced["rollout_version"]
                    and synced["trainer_fp"] == synced["rollout_fp"]),
            })
        return self.history


# --------------------------------------------------------------------------------------------- #
# Checks used by --cpu-smoke and the tests                                                       #
# --------------------------------------------------------------------------------------------- #

def reward_gain(history: list[dict], window: int = 5) -> tuple[float, float]:
    first = statistics.fmean(h["mean_reward"] for h in history[:window])
    last = statistics.fmean(h["mean_reward"] for h in history[-window:])
    return first, last


def check_versions(history: list[dict], syncs: list[dict], sync_every: int) -> list[str]:
    """Return the list of problems (empty when the versions and fingerprints are consistent)."""
    problems = []
    for s in syncs:
        if s["trainer_version"] != s["rollout_version"]:
            problems.append(f"sync: trainer v{s['trainer_version']} but rollout reports v{s['rollout_version']}")
        if s["trainer_fp"] != s["rollout_fp"]:
            problems.append(f"sync v{s['trainer_version']}: fingerprint {s['trainer_fp']} != {s['rollout_fp']}")
    for h in history:
        expected = (h["iter"] // sync_every) * sync_every  # the last version synced before this rollout
        if h["rollout_version"] != expected:
            problems.append(f"iter {h['iter']}: rollout used v{h['rollout_version']}, expected v{expected}")
        if not 0 <= h["staleness"] < sync_every:
            problems.append(f"iter {h['iter']}: staleness {h['staleness']} outside [0, {sync_every})")
    return problems


def time_split(history: list[dict], skip: int = 1) -> dict[str, float]:
    """Fraction of the measured loop time in rollout, update and sync, after ``skip`` warm-up iterations."""
    rows = history[skip:] or history
    tot = {k: sum(h[k] for h in rows) for k in ("rollout_s", "train_s", "sync_s", "iter_s")}
    other = max(tot["iter_s"] - tot["rollout_s"] - tot["train_s"] - tot["sync_s"], 0.0)
    total = tot["iter_s"] or 1.0
    return {"rollout": tot["rollout_s"] / total, "update": tot["train_s"] / total,
            "sync": tot["sync_s"] / total, "driver": other / total,
            "ms_per_iter": 1e3 * tot["iter_s"] / len(rows)}


def _print_split(split: dict[str, float]) -> None:
    print(f"   time split: rollout {split['rollout']:.0%}  update {split['update']:.0%}  "
          f"sync {split['sync']:.0%}  driver {split['driver']:.0%}  ({split['ms_per_iter']:.1f} ms/iter)")


def _report(loop: GrpoLoop, label: str, min_gain: float) -> list[str]:
    hist, cfg = loop.history, loop.cfg
    first, last = reward_gain(hist)
    print(f"   mean reward, first 5 iterations {first:.3f}, last 5 {last:.3f}")
    sig = statistics.fmean(h["groups_with_signal"] for h in hist)
    print(f"   groups with signal (mean over iterations) {sig:.2f}")
    _print_split(time_split(hist))
    problems = check_versions(hist, loop.syncs, cfg.sync_every)
    max_stale = max(h["staleness"] for h in hist)
    if problems:
        for p in problems[:5]:
            print(f"   FAIL: {p}")
    else:
        print(f"   ok: {len(loop.syncs)} syncs, versions and weight fingerprints matched every time "
              f"(last v{loop.syncs[-1]['trainer_version']} {loop.syncs[-1]['rollout_fp']})")
        print(f"   ok: every rollout used the expected policy version; max staleness {max_stale} "
              f"(sync_every={cfg.sync_every})")
    if min_gain is not None:
        if last - first >= min_gain:
            print(f"   ok: {label} reward rose by {last - first:.3f} (needed {min_gain})")
        else:
            problems.append(f"{label}: reward rose by only {last - first:.3f} (< {min_gain})")
            print(f"   FAIL: {problems[-1]}")
    return problems


def cpu_smoke(iterations: int = 40) -> int:
    problems: list[str] = []
    print("== 1. group-relative advantages (advantages.grpo_advantages)")
    for g in EXAMPLES:
        print(f"   rewards {g}  ->  {[round(a, 3) for a in grpo_advantages([g])[0]]}")

    print(f"== 2. GRPO loop in one process (no Ray), {iterations} iterations, sync every step")
    loop = GrpoLoop(GrpoConfig(iterations=iterations))
    loop.run()
    problems += _report(loop, "in-process", min_gain=0.1)

    print("== 3. the same loop, sync every 4 updates (rollouts up to 3 versions stale)")
    loop4 = GrpoLoop(GrpoConfig(iterations=12, sync_every=4))
    loop4.run()
    problems += _report(loop4, "sync_every=4", min_gain=None)
    if max(h["staleness"] for h in loop4.history) != 3:
        problems.append("sync_every=4 should reach staleness 3")

    print("== 4. the same loop with Ray actors (local Ray instance, CPU actors)")
    if not ray_available():
        print("   skip: Ray is not installed (pip install ray to run this step)")
    else:
        import ray
        try:
            rloop = GrpoLoop(GrpoConfig(iterations=10), use_ray=True)
            info = rloop.worker_info()
            print(f"   rollout actor pid {info['rollout']['pid']}, trainer actor pid {info['trainer']['pid']}, "
                  f"driver pid {os.getpid()}")
            rloop.run()
            problems += _report(rloop, "ray", min_gain=None)
            ray_fp, local_fp = rloop.syncs[-1]["trainer_fp"], loop.syncs[10]["trainer_fp"]
            if ray_fp == local_fp:
                print(f"   ok: v10 weights through Ray match the in-process run bit for bit ({ray_fp})")
            else:  # not a failure: a different thread count in the actor can reorder float sums
                print(f"   note: v10 weights differ from the in-process run ({ray_fp} vs {local_fp})")
        finally:
            ray.shutdown()

    if problems:
        print(f"cpu-smoke: FAILED ({len(problems)} problems)")
        return 1
    print("cpu-smoke: OK")
    return 0


def run_ray(iterations: int, on_tpu: bool) -> int:
    import ray
    try:
        loop = GrpoLoop(GrpoConfig(iterations=iterations), use_ray=True, on_tpu=on_tpu)
        info = loop.worker_info()
        print(f"rollout actor: {info['rollout']}")
        print(f"trainer actor: {info['trainer']}")
        loop.run()
        problems = _report(loop, "ray", min_gain=None)
    finally:
        ray.shutdown()
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cpu-smoke", action="store_true", help="in-process loop, then Ray if installed")
    mode.add_argument("--ray", action="store_true", help="Ray actors (TPU actors if a TPU is present)")
    mode.add_argument("--tpu", action="store_true", help="Ray actors with resources={'TPU': 1}")
    ap.add_argument("--iterations", type=int, default=40)
    args = ap.parse_args(argv)
    if args.ray or args.tpu:
        if not ray_available():
            print("Ray is not installed: pip install ray, or run with --cpu-smoke.")
            return 2
        if args.tpu and not tpu_available():
            print("TorchTPU or a TPU is not available: run with --cpu-smoke or --ray.")
            return 2
        return run_ray(args.iterations, on_tpu=args.tpu or tpu_available())
    return cpu_smoke(args.iterations)


if __name__ == "__main__":
    raise SystemExit(main())

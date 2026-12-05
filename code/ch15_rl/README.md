# Chapter 15 companion code: reinforcement learning with Ray

Code for [chapter 15](../../docs/book/part4/ch15-rl-with-ray.md): GRPO's group-relative advantages,
and a GRPO loop with a rollout worker, a trainer and weight sync, run in one process or as Ray
actors, with the three checks the chapter asks for: a rising reward on a toy task, a measured
rollout and update time split, and a weights version check after every sync.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `advantages.py` | `grpo_advantages(rewards: list[list[float]], *, std_normalize=True, eps=1e-6) -> list[list[float]]`, `group_advantages` for one group, `groups_with_signal` | `python advantages.py` prints GRPO and Dr.GRPO advantages for four example groups | Pure Python: the driver calls it on whatever the reward function returns |
| `grpo_loop.py` | `ToyPolicy`, `RolloutWorker`, `TrainerWorker`, `grpo_policy_loss`, the `GrpoLoop` driver, `weights_fingerprint`, `check_versions`, `time_split` | `--cpu-smoke`: the advantage examples; 40 iterations in one process (mean reward 0.069 to 0.264), with every sync's version and SHA-256 weight fingerprint checked and the time split printed; 12 iterations with `sync_every=4` (staleness 0 to 3); then, only if Ray is installed, 10 iterations with the two workers as Ray actors on a local Ray instance, whose weights match the in-process run bit for bit. Ends `cpu-smoke: OK`. `--ray` runs the Ray version alone. | `--tpu` on a TPU VM with TorchTPU and Ray: both actors request `resources={"TPU": 1}`, run on `torch.device("tpu")` and report the `TPU_VISIBLE_CHIPS` Ray gave them. Exits 2 without Ray or a TPU. |

```bash
python code/ch15_rl/grpo_loop.py --cpu-smoke
python code/ch15_rl/advantages.py
pytest tests/ch15 -q

# With Ray installed (pip install ray): the same loop as Ray actors on a local Ray instance
python code/ch15_rl/grpo_loop.py --ray

# On a TPU VM with TorchTPU and Ray installed: one TPU device per actor
python code/ch15_rl/grpo_loop.py --tpu
```

Notes:

- **Epsilon.** `grpo_advantages` divides each group's centered rewards by its population standard
  deviation plus `eps` (default `1e-6`), outside the square root, as TorchTitan's
  `AdvantageEstimator` does. A group whose rewards are all equal returns exact zeros, whatever
  `eps` is (including 0): the function checks for that before computing the mean, so there is no
  `0 / 0` and no rounding residue (`[0.1, 0.1, 0.1]` has a floating-point mean of
  0.10000000000000002). A group whose rewards differ only by float noise gets advantages near zero
  instead of noise scaled up to unit size. `eps` must be finite and non-negative; an empty group or
  a non-finite reward raises `ValueError`; a group of one returns `[0.0]`. With
  `std_normalize=False` (Dr.GRPO, TorchTitan's default) `eps` is ignored.
- **Version check.** The trainer's version counts its updates. After every sync the driver compares
  the version the rollout worker reports with the trainer's, and the SHA-256 fingerprint of the
  weights each side holds; `check_versions` also checks that every rollout used the version the
  sync schedule implies, and that staleness (trainer updates the rollout's weights are behind) stays
  in `[0, sync_every)`. The tests corrupt one fingerprint and skip one sync to show both are caught.
- **Time split.** On a laptop the toy update dominates the in-process loop; with Ray actors the
  object-store round trip of the weights takes the largest share, because the model is tiny. That
  is the point of measuring it: the split depends on the model, the engine and the sync path, so
  measure it on your own job rather than assume it.
- **What is not here.** The rollout worker samples one token per prompt, so every rollout has the
  same length and nothing recompiles. A real engine (vLLM-TorchTPU, SGLang-TorchTPU) generates
  variable-length responses, and a trainer that compiles must pad them to fixed shapes; chapter 7's
  `code/ch07_dynamic_shapes/bucketing.py` has the padding helpers.
- **Ray on CPU.** When the file is imported (as in the tests) Ray's worker processes import its
  classes by module name, so `GrpoLoop` passes this directory on `PYTHONPATH` through Ray's
  `runtime_env`, the same mechanism TorchTitan's `rl_nc_ray/scripts/e2e_recipe_gke.sh` uses.
  Tested with Ray 2.60.1 on macOS; the pytest Ray test is skipped when Ray is not installed.
- **License.** Parts of this code derive from the sample code in [`code/samples`](../samples)
  (Apache 2.0; see `NOTICE`).

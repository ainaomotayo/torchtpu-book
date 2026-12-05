# Chapter 25 companion code: extending the stack

Code for [chapter 25](../../docs/book/part7/ch25-extending-the-stack.md): a model of
vLLM-TorchTPU's staged patch registry you can run and test on a laptop, a checker that finds the
ATen ops a model needs and torch_tpu does not register, and the source reader that produced the
list it checks against.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `registry.py` | `Patch(target, stages, model_config=False, refresh=None)`, `PatchRegistry.apply(stage, model_config=...)` with the documented contract (tuple order, completion keyed by target, only `False` defers, exceptions keep earlier completions, refresh on later eligible stages, re-entry returns at once, one `RLock`), the `ACTIVE` and `ENGINE` stage shorthands, and two additions for demos and tests: `swap()` records originals and `unpatch()` restores them. `run_demo()` walks a fake upstream engine through the five stages. | `--cpu-smoke`: a method swap and a function swap complete at `platform_activation`, a model-gated patch defers until `model_load` with a Llama config, a module imported later keeps the original binding until `engine_core` refreshes it, and `unpatch()` restores every original. Ends with `cpu-smoke: OK`. | None: the registry is pure Python on every host. |
| `missing_op_check.py` | `trace_aten_ops(model, inputs, backward=True)` traces to ATen ops with `make_fx`; `classify(op, supported)` returns `registered`, `via_out` (built from a registered out= overload), `composite` (decomposes on the backend) or `missing`; `DemoBlock` uses `torch.logaddexp` and `torch.linalg.matrix_exp`. Exits 1 when an op is missing. | `--cpu-smoke`: `DemoBlock` forward and backward against the shipped list shows exactly two missing ops, `aten::logaddexp` (needs `aten::logaddexp.out`) and `aten::linalg_matrix_exp`; a Linear, GELU, LayerNorm model shows none. | `--dump-registrations FILE` writes `torch._C._dispatch_get_registrations_for_dispatch_key("PrivateUse1")` from a process where torch_tpu is loaded: the authoritative list. Exits 2 on a host without torch_tpu. |
| `registrations_from_source.py` | Reads `csrc/eager/tpu_aten_kernels.cc` (the `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` block) and `csrc/ops/op_names.h` from a torch_tpu checkout and prints one `aten::` name per line. | `--torch-tpu PATH --out FILE` | Not needed. |
| `data/torch_tpu_privateuse1_aten_ops.txt` | 685 ops, generated from torch_tpu commit `f2aa01706` (2026-11-04). | | |

```bash
python code/ch25_extending/registry.py --cpu-smoke
python code/ch25_extending/missing_op_check.py --cpu-smoke
python code/solutions/ch25/logaddexp_reference.py --cpu-smoke
pytest tests/ch25 -q

# Check your own model on a laptop:
python - <<'EOF'
import sys; sys.path.insert(0, "code/ch25_extending")
import torch, missing_op_check as m
model, inputs = torch.nn.TransformerEncoderLayer(64, 4, batch_first=True), (torch.randn(2, 16, 64),)
rows = m.check(m.trace_aten_ops(model, inputs, backward=True), m.load_supported(m.DEFAULT_SUPPORTED))
print(m.report(rows))
EOF

# On a TPU VM with torch_tpu installed, replace the source-derived list with the real one:
python code/ch25_extending/missing_op_check.py --dump-registrations tpu_ops.txt
python code/ch25_extending/missing_op_check.py --demo-model --backward --supported tpu_ops.txt
python code/solutions/ch25/logaddexp_reference.py --tpu
```

Notes:

- **The registry is a model, not a copy.** It reproduces the contract in
  [TPU patch mechanism](https://docs.vllm.ai/projects/vllm-torchtpu/en/latest/developers_guide/tpu_patch_mechanism/) and
  [`src/vllm_torchtpu/patch_registry.py`](https://github.com/vllm-project/vllm-torchtpu/blob/main/src/vllm_torchtpu/patch_registry.py) so you can test patch designs without vLLM. Two things are
  not in vLLM-TorchTPU: `register()` (there you add an entry to the `PATCHES` tuple) and
  `swap()`/`unpatch()` (the real registry never rolls back; its tests load a fresh copy of the
  module per test).
- **`via_out` and `composite` are not proof.** `via_out` means PyTorch builds the op from a
  registered out= overload through its `CompositeExplicitAutogradNonFunctional` kernel, which is
  why most torch_tpu registrations are out= variants. `composite` ops decompose into other ops on
  the backend, which this trace does not follow. A run on the TPU with CPU fallback off (the
  default) is the final check: it raises on the first op that has no kernel.
- **The source-derived list can drift.** It is read from one commit, sees only the dense
  `PrivateUse1` block, and does not see Python registrations made by engines at run time (for
  example SGLang-TorchTPU's `torch.library.register_kernel(..., "PrivateUse1")` stopgaps). Use
  `--dump-registrations` from the environment you will run in.
- **Private APIs.** `torch._C._dispatch_get_registrations_for_dispatch_key` (also used by torch_tpu's
  `tests/native_functions_test.py`), `torch._C._dispatch_has_kernel_for_dispatch_key` and
  `torch._C._jit_get_schemas_for_operator` are private PyTorch APIs, checked here with torch 2.15.0.

# TorchTPU Book

A book for PyTorch engineers who want to move real models to Cloud TPU with
TorchTPU, and to know how to trust the results. It is built with MkDocs
Material.

## Build

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/mkdocs serve          # live preview
.venv/bin/mkdocs build --strict # must pass with no warnings
```

`requirements.txt` installs torch from the CPU wheel index, so everything runs
on a laptop without a TPU.

`requirements-optional.txt` adds `jax[cpu]`, which chapter 12 uses to run its
Pallas kernels in the interpreter on a CPU. Without it those tests are skipped:

```bash
uv pip install --python .venv/bin/python -r requirements-optional.txt
```

## Test

```bash
.venv/bin/pytest -q
```

## Layout

- `docs/` book pages (chapter front matter drives the opener block)
- `tools/` the MkDocs hook that adds each chapter's opener
- `tests/` pytest suites

## Licenses

Code: Apache 2.0 (`LICENSE`). Prose and images: CC BY 4.0 (`LICENSE-CONTENT`).
See `NOTICE` for copied third-party code.

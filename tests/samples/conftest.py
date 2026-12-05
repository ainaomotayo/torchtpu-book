# Copyright 2026 the TorchTPU Book contributors
# SPDX-License-Identifier: Apache-2.0
"""Make the sample code in code/samples/ importable from tests/samples/.

These tests load each sample by file path from code/samples/; this conftest
also puts code/samples/ on sys.path so that `import sample_01_...` and the
agent_suite modules resolve the same way they do in
https://github.com/ainaomotayo/torchtpu-sprint-26h4.
"""

import pathlib
import sys

SAMPLES_CODE = pathlib.Path(__file__).resolve().parents[2] / "code" / "samples"
if str(SAMPLES_CODE) not in sys.path:
  sys.path.insert(0, str(SAMPLES_CODE))

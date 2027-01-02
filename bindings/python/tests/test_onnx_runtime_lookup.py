"""ONNX Runtime is found beside the library that contains xybrid.

Every plugin relies on this lookup, and this is the suite that loads xybrid
into a host executable installed elsewhere.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "xybrid"
MODEL = Path(__file__).resolve().parents[3] / "integration-tests/fixtures/tts/fake/with_duration"

RUN_A_MODEL = """
import sys, xybrid
model = xybrid.XybridModel.from_directory(sys.argv[1])
model.run(xybrid.XybridEnvelope.text("Hello"))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="macOS links ONNX Runtime in")
def test_the_library_beside_the_plugin_is_used(tmp_path: Path) -> None:
    if not (PACKAGE / "_bolt" / "libxybrid_bolt.so").is_file():
        pytest.skip("build the packaged Python native interface first")
    shutil.copytree(PACKAGE, tmp_path / "xybrid")
    # A file that cannot load shows which copy was chosen.
    library = tmp_path / "xybrid" / "_bolt" / "libonnxruntime.so"
    library.write_bytes(b"not a library")

    # An empty variable counts as unset, and importing xybrid leaves it alone.
    environment = {**os.environ, "ORT_DYLIB_PATH": "", "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", RUN_A_MODEL, str(MODEL)],
        capture_output=True, text=True, env=environment, cwd=tmp_path, timeout=120,
    )
    assert result.returncode == 1, result.stderr
    assert "ONNX Runtime could not be loaded" in result.stderr
    assert str(library) in result.stderr

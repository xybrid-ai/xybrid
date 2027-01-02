#!/usr/bin/env python3
"""Run an ONNX model with a release CLI and the ONNX Runtime shipped with it.

Installs both files into an empty folder, as install.sh and install.ps1 do,
and synthesizes speech with a tiny committed model. Then it replaces the
library with a broken file. The CLI must name that file in an error, which
also shows that it prefers its own copy to one installed on the system.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "integration-tests/fixtures/tts/fake/with_duration"
WINDOWS = os.name == "nt"


def check(cli: Path, library: Path) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        root = Path(directory).resolve()
        installed, work = root / "bin", root / "work"
        installed.mkdir()
        work.mkdir()
        xybrid = installed / ("xybrid.exe" if WINDOWS else "xybrid")
        runtime = installed / ("onnxruntime.dll" if WINDOWS else "libonnxruntime.so")
        shutil.copyfile(cli, xybrid)
        xybrid.chmod(0o755)
        shutil.copyfile(library, runtime)

        env = {**os.environ, "HOME": str(work), "XYBRID_CI": "1", "XYBRID_TELEMETRY_OPTOUT": "1"}
        env.pop("ORT_DYLIB_PATH", None)

        def run() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [str(xybrid), "run", "--directory", str(MODEL), "--input-text", "hello world",
                 "--output", "speech.wav"],
                cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=120,
            )

        result = run()
        if result.returncode != 0:
            raise SystemExit(f"the CLI could not run an ONNX model (exit {result.returncode}):\n{result.stderr}")
        with wave.open(str(work / "speech.wav"), "rb") as speech:
            frames = speech.getnframes()
        if not frames:
            raise SystemExit("the ONNX model wrote no audio")

        runtime.write_bytes(b"not a library")
        result = run()
        if result.returncode != 1 or str(runtime) not in result.stderr or "panicked" in result.stderr:
            raise SystemExit(f"expected an error that names {runtime}, got exit {result.returncode}:\n{result.stderr}")
        print(f"ONNX Runtime OK: {frames} frames, and a broken library is reported:\n{result.stderr}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cli", type=Path)
    parser.add_argument("library", type=Path, help="libonnxruntime.so or onnxruntime.dll")
    args = parser.parse_args()
    check(args.cli, args.library)

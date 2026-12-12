"""Exercise the Godot staging script without compiling a native library."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "build-godot.sh"


class GodotBuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "tools/scripts/build-godot.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copy(SCRIPT, self.script)
        notice = self.root / "crates/llama-cpp-sys/NOTICE"
        notice.parent.mkdir(parents=True)
        notice.write_text("notice")
        self.stub("uname", "echo Linux")
        self.stub("cargo", r"""
case "$1" in
  metadata) printf '%s\n' "$METADATA" ;;
  build) touch built ;;
  *) exit 1 ;;
esac
""")

    def stub(self, name, body):
        path = self.script.parent / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def build(self, metadata):
        env = dict(os.environ, METADATA=metadata)
        env.pop("CARGO_TARGET_DIR", None)
        env["PATH"] = f"{self.script.parent}{os.pathsep}{env['PATH']}"
        return subprocess.run(
            ["bash", str(self.script), "debug"], env=env, capture_output=True, text=True
        )

    def test_stages_from_cargos_decoded_target_directory(self):
        target = self.root / 'quoted "target" with \\ and 空格'
        library = "libxybrid_godot.so"
        (target / "debug").mkdir(parents=True)
        (target / "debug" / library).write_bytes(b"fixture")
        result = self.build(json.dumps({"target_directory": str(target)}, separators=(",", ":")))
        self.assertEqual(result.returncode, 0, result.stderr)
        staged = self.root / "bindings/godot/addons/xybrid/bin/linux/debug" / library
        self.assertEqual(staged.read_bytes(), b"fixture")

    def test_converts_windows_path_after_decoding(self):
        self.stub("uname", "echo MINGW64_NT")
        self.stub("cygpath", r"""
[ "$1" = -u ] && [ "$2" = 'C:\work tree\target' ] || exit 1
echo converted
""")
        library = "xybrid_godot.dll"
        (self.root / "converted/debug").mkdir(parents=True)
        (self.root / "converted/debug" / library).write_bytes(b"fixture")
        result = self.build(json.dumps({"target_directory": r"C:\work tree\target"}))
        self.assertEqual(result.returncode, 0, result.stderr)
        staged = self.root / "bindings/godot/addons/xybrid/bin/windows/debug" / library
        self.assertEqual(staged.read_bytes(), b"fixture")

    def test_missing_target_directory_stops_before_build(self):
        result = self.build("{}")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("target_directory", result.stderr)
        self.assertFalse((self.root / "built").exists())

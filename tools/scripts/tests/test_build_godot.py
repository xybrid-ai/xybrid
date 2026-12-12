"""Exercise the Godot staging script without compiling a native library."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "build-godot.sh"
LINUX_LIB = "libxybrid_godot.so"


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
case "$*" in
  build*"--message-format=json-render-diagnostics"*) ;;
  *) exit 2 ;;
esac
echo '{"reason":"build-script-executed"}'
printf '%s\n' "$ARTIFACT"
exit "$BUILD_STATUS"
""")

    def stub(self, name, body):
        path = self.script.parent / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def build(self, *filenames, status=0, **variables):
        artifact = {
            "reason": "compiler-artifact",
            "target": {"name": "xybrid_godot"},
            "filenames": [str(path) for path in filenames],
        }
        env = dict(os.environ, ARTIFACT=json.dumps(artifact), BUILD_STATUS=str(status), **variables)
        env.pop("CARGO_TARGET_DIR", None)
        env["PATH"] = f"{self.script.parent}{os.pathsep}{env['PATH']}"
        return subprocess.run(
            ["bash", str(self.script), "debug"], env=env, capture_output=True, text=True
        )

    def test_stages_from_cargos_decoded_filename(self):
        target = self.root / 'quoted "target" with \\ and 空格' / "debug"
        target.mkdir(parents=True)
        (target / LINUX_LIB).write_bytes(b"fixture")
        result = self.build(target / "libxybrid_godot.rlib", target / LINUX_LIB)
        self.assertEqual(result.returncode, 0, result.stderr)
        staged = self.root / "bindings/godot/addons/xybrid/bin/linux/debug" / LINUX_LIB
        self.assertEqual(staged.read_bytes(), b"fixture")

    def test_targeted_build_ignores_a_stale_untargeted_library(self):
        triple = "x86_64-unknown-linux-gnu"
        stale = self.root / "target/debug" / LINUX_LIB
        fresh = self.root / "target" / triple / "debug" / LINUX_LIB
        for path, data in [(stale, b"old"), (fresh, b"new")]:
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
        result = self.build(fresh, CARGO_BUILD_TARGET=triple)
        self.assertEqual(result.returncode, 0, result.stderr)
        staged = self.root / "bindings/godot/addons/xybrid/bin/linux/debug" / LINUX_LIB
        self.assertEqual(staged.read_bytes(), b"new")

    def test_converts_windows_path_after_decoding(self):
        self.stub("uname", "echo MINGW64_NT")
        self.stub("cygpath", r"""
[ "$1" = -u ] && [ "$2" = 'C:\work tree\target\debug\xybrid_godot.dll' ] || exit 1
echo converted/debug/xybrid_godot.dll
""")
        library = "xybrid_godot.dll"
        (self.root / "converted/debug").mkdir(parents=True)
        (self.root / "converted/debug" / library).write_bytes(b"fixture")
        result = self.build(r"C:\work tree\target\debug\xybrid_godot.dll")
        self.assertEqual(result.returncode, 0, result.stderr)
        staged = self.root / "bindings/godot/addons/xybrid/bin/windows/debug" / library
        self.assertEqual(staged.read_bytes(), b"fixture")

    def test_requires_one_matching_library(self):
        for paths in [["libxybrid_godot.rlib"], ["a/" + LINUX_LIB, "b/" + LINUX_LIB]]:
            with self.subTest(paths=paths):
                result = self.build(*paths)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(LINUX_LIB, result.stderr)
                self.assertFalse((self.root / "bindings").exists())

    def test_failed_build_cannot_stage_a_reported_library(self):
        library = self.root / LINUX_LIB
        library.write_bytes(b"fixture")
        result = self.build(library, status=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "bindings").exists())

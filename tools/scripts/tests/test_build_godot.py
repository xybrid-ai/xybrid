"""Exercise the Godot staging script without compiling a native library."""

import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import tomllib
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "build-godot.sh"
ADDON = Path("bindings/godot/addons/xybrid")
MPL_NOTICE = Path("bindings/godot/MPL-2.0-NOTICE.txt")
LINUX_LIB = "libxybrid_godot.so"


class GodotBuildTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "tools/scripts/build-godot.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copy(SCRIPT, self.script)
        # Exercise the real stager with a tiny local NuGet package. Only the
        # download location and its trusted digest differ from production.
        self.package = self.root / "ort.nupkg"
        with zipfile.ZipFile(self.package, "w") as package:
            package.writestr("runtimes/linux-x64/native/libonnxruntime.so", b"linux")
            package.writestr("runtimes/win-x64/native/onnxruntime.dll", b"windows")
            package.writestr("LICENSE", b"license")
            package.writestr("ThirdPartyNotices.txt", b"third-party")
        digest = hashlib.sha256(self.package.read_bytes()).hexdigest()
        self.script.with_name("stage_unity_desktop_ort.py").write_text(f"""
from dataclasses import replace
import sys
sys.path.insert(0, {str(SCRIPT.parent)!r})
import stage_unity_desktop_ort as stager
for key, spec in stager.RUNTIMES.items():
    stager.RUNTIMES[key] = replace(spec, url={self.package.as_uri()!r}, sha256={digest!r})
raise SystemExit(stager.main())
""")
        notice = self.root / "crates/llama-cpp-sys/NOTICE"
        notice.parent.mkdir(parents=True)
        notice.write_text("notice")
        (self.root / "NOTICE").write_text("project notice\n")
        (self.root / "LICENSE").write_text("project license\n")
        (self.root / MPL_NOTICE).parent.mkdir(parents=True)
        shutil.copy(SCRIPT.parents[2] / MPL_NOTICE, self.root / MPL_NOTICE)
        self.stub("uname", "echo Linux")
        self.stub("cargo", r"""
case "$*" in
  "build --locked "*"--message-format=json-render-diagnostics"*) ;;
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

    def build(self, *filenames, status=0, profile="debug", **variables):
        artifact = {
            "reason": "compiler-artifact",
            "target": {"name": "xybrid_godot"},
            "filenames": [str(path) for path in filenames],
        }
        env = dict(os.environ, ARTIFACT=json.dumps(artifact), BUILD_STATUS=str(status), **variables)
        env.pop("CARGO_TARGET_DIR", None)
        env["PATH"] = f"{self.script.parent}{os.pathsep}{env['PATH']}"
        return subprocess.run(
            ["bash", str(self.script), profile], env=env, capture_output=True, text=True
        )

    def test_mpl_sources_match_locked_crates(self):
        lock = tomllib.loads((SCRIPT.parents[2] / "Cargo.lock").read_text())
        expected = set()
        for package in lock["package"]:
            name = package["name"]
            if name in {"godot", "gdextension-api", "option-ext"} or name.startswith("godot-"):
                self.assertEqual(
                    package["source"], "registry+https://github.com/rust-lang/crates.io-index"
                )
                expected.add(f"https://static.crates.io/crates/{name}/{name}-{package['version']}.crate")
        notice = (self.root / MPL_NOTICE).read_text()
        self.assertIn("Mozilla Public License Version 2.0", notice)
        self.assertEqual({line for line in notice.splitlines() if line.startswith("https://")}, expected)

    def assert_notices(self, directory):
        self.assertEqual((directory / "NOTICE").read_text(), "notice")
        self.assertEqual(
            (directory / "xybrid-NOTICE.txt").read_text(), "project notice\nproject license\n"
        )
        self.assertEqual(
            (directory / MPL_NOTICE.name).read_bytes(), (self.root / MPL_NOTICE).read_bytes()
        )

    def test_macos_exports_the_framework_once_with_its_own_metadata(self):
        self.stub("uname", "echo Darwin")
        self.stub("install_name_tool", "exit 0")
        library = self.root / "libxybrid_godot.dylib"
        library.write_bytes(b"fixture")
        result = self.build(
            library,
            XYBRID_GODOT_MACOS_TARGETS="aarch64-apple-darwin",
            XYBRID_GODOT_SKIP_CODESIGN="1",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        framework = "bin/macos/debug/Xybrid Godot.framework"
        resources = self.root / ADDON / framework / "Resources"
        plist = plistlib.loads((resources / "Info.plist").read_bytes())
        self.assertEqual(plist["CFBundleSupportedPlatforms"], ["MacOSX"])
        self.assert_notices(resources)
        self.assert_notices(self.root / ADDON / "bin")
        descriptor = (SCRIPT.parents[2] / ADDON / "xybrid.gdextension").read_text()
        # Listing the same framework as a dependency duplicates its symlinks.
        self.assertIn(f'macos.debug = "{framework}"', descriptor)
        self.assertNotIn("Xybrid Godot.framework", descriptor.split("[dependencies]")[1])

    def test_desktop_runtime_is_beside_extension_and_exported_for_each_profile(self):
        descriptor = (SCRIPT.parents[2] / ADDON / "xybrid.gdextension").read_text()
        dependencies = descriptor.split("[dependencies]")[1]
        for platform, host, library, runtime in [
            ("linux", "Linux", LINUX_LIB, "libonnxruntime.so"),
            ("windows", "MINGW64_NT", "xybrid_godot.dll", "onnxruntime.dll"),
        ]:
            self.stub("uname", f"echo {host}")
            for profile in ("debug", "release"):
                with self.subTest(platform=platform, profile=profile):
                    source = self.root / "target" / profile / library
                    source.parent.mkdir(parents=True, exist_ok=True)
                    source.write_bytes(b"fixture")
                    result = self.build(source, profile=profile)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    folder = Path("bin") / platform / profile
                    staged = self.root / ADDON / folder
                    self.assertEqual((staged / runtime).read_bytes(), platform.encode())
                    self.assertFalse((staged / f"{runtime}.meta").exists())
                    self.assertEqual(
                        (staged / "onnxruntime-NOTICE.txt").read_bytes(), b"license\n\nthird-party"
                    )
                    key = f"{platform}.{profile}.x86_64"
                    self.assertIn(f'{key} = "{folder}/{library}"', descriptor)
                    block = dependencies.split(f"{key} = ", 1)[1].split("}", 1)[0]
                    exports = json.loads(block + "}")
                    self.assertEqual(exports[f"{folder}/{runtime}"], "")
                    self.assertEqual(exports[f"{folder}/onnxruntime-NOTICE.txt"], "licenses/xybrid")
                    for name in ("NOTICE", "xybrid-NOTICE.txt", MPL_NOTICE.name):
                        self.assertEqual(exports[f"bin/{name}"], "licenses/xybrid")
                    self.assert_notices(self.root / ADDON / "bin")
                    for path in exports:
                        self.assertTrue((self.root / ADDON / path).is_file(), path)
                    # A second profile must work offline using the same package.
                    self.package.unlink(missing_ok=True)

    def test_vulkan_build_appends_the_shaderc_licenses_to_the_exported_notice(self):
        shaderc = self.root / "vendor/llama-cpp/licenses/LICENSE-shaderc"
        shaderc.parent.mkdir(parents=True)
        shaderc.write_text("shaderc licenses\n")
        source = self.root / "target/debug" / LINUX_LIB
        source.parent.mkdir(parents=True)
        source.write_bytes(b"fixture")
        result = self.build(source, XYBRID_LLAMA_CPP_VULKAN="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        notice = (self.root / ADDON / "bin/NOTICE").read_text()
        self.assertTrue(notice.startswith("notice\n"), notice)
        self.assertIn("Shaderc, glslang, SPIRV-Tools and SPIRV-Headers", notice)
        self.assertTrue(notice.endswith("\n\nshaderc licenses\n"), notice)
        # Without Vulkan the staged NOTICE is the llama.cpp one, byte for byte.
        result = self.build(source, XYBRID_LLAMA_CPP_VULKAN="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_notices(self.root / ADDON / "bin")

    def test_rejects_corrupt_cached_runtime_before_staging_new_profile(self):
        source = self.root / "target/debug" / LINUX_LIB
        source.parent.mkdir(parents=True)
        source.write_bytes(b"fixture")
        result = self.build(source)
        self.assertEqual(result.returncode, 0, result.stderr)
        cached, = (self.root / "target/xybrid-godot").glob("*.nupkg")
        cached.write_bytes(b"corrupt")
        result = self.build(source, profile="release")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertFalse((self.root / ADDON / "bin/linux/release").exists())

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
                self.assertFalse((self.root / ADDON).exists())

    def test_failed_build_cannot_stage_a_reported_library(self):
        library = self.root / LINUX_LIB
        library.write_bytes(b"fixture")
        result = self.build(library, status=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / ADDON).exists())

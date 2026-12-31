"""Offline tests for SDK release packaging. No private archives or model files."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_speech_wheel as wheels
import check_speech as speech
import zzz_release as release


class SpeechBuildTests(unittest.TestCase):
    def test_cleanup_removes_local_cache_and_staging_even_if_bazel_fails(self):
        script = release.ROOT / "bazel/zzz/clean_engine_inputs.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bazel = root / "bazelisk"
            # Expunge can block behind an active build. Check staging at
            # entry and leave a late file for the EXIT trap to remove.
            bazel.write_text(
                '#!/bin/sh\n'
                'echo "$*" > called\n'
                'for path in "$RUNNER_TEMP"/zzz-*; do [ ! -e "$path" ] || exit 2; done\n'
                'touch "$RUNNER_TEMP/zzz-late" || exit 3\n'
                'exit "$RESULT"\n'
            )
            bazel.chmod(0o755)
            env = dict(os.environ, RUNNER_TEMP=tmp, PATH=tmp + os.pathsep + os.environ["PATH"])
            kept = [root / "sdks-windows", root / "sdks-apple", root / ".context/local.bazelrc"]
            for path in kept:
                path.parent.mkdir(exist_ok=True)
                path.touch()
            # A master job without engine credentials never starts Bazel.
            subprocess.run(["bash", script], cwd=root, env=env, check=True)
            self.assertFalse((root / "called").exists())
            for code in (0, 1):
                with self.subTest(bazel_status=code):
                    for name in ("zzz-inputs", "zzz-staging", "zzz-cache", ".context/bazel-disk-cache"):
                        (root / name).mkdir()
                        (root / name / "archive").touch()
                    result = subprocess.run(["bash", script], cwd=root, env=dict(env, RESULT=str(code)))
                    self.assertEqual(code, result.returncode)
                    self.assertEqual("clean --expunge", (root / "called").read_text().strip())
                    self.assertEqual([], list(root.glob("zzz-*")))
                    self.assertFalse((root / ".context/bazel-disk-cache").exists())
                    self.assertTrue(all(path.exists() for path in kept))

    def test_maven_preview_cleans_the_engine_before_repackaging(self):
        preview = (release.ROOT / ".github/workflows/release-maven-preview.yml").read_text()
        delete = preview.index("if: always()\n        run: bash bazel/zzz/clean_engine_inputs.sh")
        self.assertLess(preview.index("bazelisk build"), delete)
        self.assertLess(delete, preview.index("verify_zzz_android.py stage-gradle"))

    def test_master_rehearses_release_build_and_runs_only_after_cleanup(self):
        workflows = release.ROOT / ".github/workflows"
        prep = (workflows / "release-prep.yml").read_text()
        for lane, group in (("android", "elf"), ("apple", "apple")):
            with self.subTest(lane=lane):
                proof = (workflows / f"test-zzz-{lane}.yml").read_text()
                out = f"$RUNNER_TEMP/sdks-{group}"
                commands = [f'python3 tools/scripts/zzz_release.py {op} {group} "{out}"'
                            for op in ("build", "verify")]
                for command in commands:
                    self.assertIn(command, prep)
                order = [proof.index(step) for step in (
                    *commands, 'bash bazel/zzz/clean_engine_inputs.sh', f'BIN="{out}/cli/xybrid"',
                    'chmod +x "$BIN"', 'strip "$BIN"', 'zzz_release.py check-binary "$BIN"',
                    'check_speech.py --cli "$BIN"', "actions/upload-artifact@")]
                self.assertEqual(sorted(order), order)
                self.assertNotIn(f"sdks-{group}", proof[order[-1]:])
                self.assertNotIn("ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS", proof)

    def test_targets_are_pinned_and_never_overwrite_one_another(self):
        manifest = json.loads((release.ROOT / "crates/zzz-sys/natives-manifest.json").read_bytes())
        pins = {archive["target"] for archive in manifest["archives"]}
        for group, builds in release.BUILDS.items():
            outputs = [release.destination(triple, target)
                       for triple, _, targets in builds for target in targets]
            self.assertEqual(len(set(outputs)), len(outputs))
            self.assertEqual(outputs.count(Path("cli/xybrid")), 0 if group == "windows" else 1)
            for triple, config, targets in builds:
                self.assertIn(triple, pins)
                self.assertEqual("--config=remote" in config, group == "elf")
                if any(target.startswith(release.FLUTTER) for target in targets):
                    self.assertIn("--config=flutter-precompile", config)
                if triple.endswith("android"):
                    self.assertIn("--config=android-arm64", config)

    def test_release_uses_the_same_staged_inputs_for_build_and_cquery(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, RUNNER_TEMP=tmp):
            output = Path(tmp) / "sdk"
            fake = Path(tmp) / "fake"
            fake.write_bytes(b"linked")
            with (contextlib.redirect_stdout(io.StringIO()),
                  patch.object(release.subprocess, "run") as build,
                  patch.object(release.subprocess, "check_output", return_value=str(fake)) as query):
                release.build("elf", output)
            self.assertEqual(len(build.call_args_list), 4)
            self.assertEqual(len(query.call_args_list), 5)
            for call in build.call_args_list + query.call_args_list:
                args = call.args[0]
                self.assertIn("--//:tts_zzz=true", args)
                self.assertIn(f"--repo_env=XYBRID_ZZZ_PREBUILT_DIR={tmp}/zzz-inputs", args)
            self.assertEqual((output / "cli/xybrid").read_bytes(), b"linked")
            self.assertTrue((output / "bolt/aarch64-linux-android/libxybrid_bolt.so").is_file())
            self.assertTrue((output / "flutter/x86_64-unknown-linux-gnu/libxybrid_flutter_ffi.so").is_file())

    def test_windows_stages_only_the_msvc_dll(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, RUNNER_TEMP=tmp):
            out = Path(tmp) / "sdks-windows"
            dll = Path(tmp) / "xybrid_bolt.dll"
            dll.write_bytes(release.android.MARKER)
            with (contextlib.redirect_stdout(io.StringIO()),
                  patch.object(release.subprocess, "run") as build,
                  patch.object(release.windows, "check_bolt_crt") as check_crt,
                  patch.object(release.subprocess, "check_output", return_value=str(dll)) as query):
                release.build("windows", out)
                release.verify("windows", out)
            flags = build.call_args.args[0][2:-1]
            self.assertIn("--config=windows-msvc", flags)
            self.assertIn("--//:tts_zzz=true", flags)
            self.assertEqual(query.call_args.args[0], [
                "tools/scripts/bazel-output.sh", "--ext", "dll", release.BOLT + "cdylib", *flags])
            staged = out / "bolt/x86_64-pc-windows-msvc/xybrid_bolt.dll"
            check_crt.assert_called_once_with(staged)
            with patch.object(release.windows, "read_pe", return_value=({}, [])):
                with self.assertRaisesRegex(ValueError, "missing Windows CRT imports: .*memcpy"):
                    release.check_binary(staged, True)
            staged.write_bytes(b"no speech")
            release.check_binary(staged, False)
            staged.with_suffix(".dll.lib").touch()
            with self.assertRaisesRegex(ValueError, "unexpected file set"):
                release.verify("windows", out)

    def test_only_checked_final_files_can_leave_the_build_job(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(release, "check_binary") as check,
              contextlib.redirect_stdout(io.StringIO())):
            root = Path(tmp)
            for triple, _, targets in release.BUILDS["apple"]:
                for target in targets:
                    path = root / release.destination(triple, target)
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(b"library")
            release.verify("apple", root)
            self.assertEqual(6, check.call_count)
            extra = root / "flutter" / "receipt.json"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "unexpected file set"):
                release.verify("apple", root)
            extra.unlink()
            cli = root / "cli/xybrid"
            cli.unlink()
            with self.assertRaisesRegex(ValueError, "unexpected file set"):
                release.verify("apple", root)
            cli.symlink_to(path)
            with self.assertRaisesRegex(ValueError, "unexpected file set"):
                release.verify("apple", root)

    def test_wrong_runtime_and_exported_api_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "libxybrid_bolt.so"
            path.write_bytes(b"speech free")
            with self.assertRaisesRegex(ValueError, "incorrect"):
                release.check_binary(path, True)
            path.write_bytes(release.android.MARKER)
            with self.assertRaisesRegex(ValueError, "incorrect"):
                release.check_binary(path, False)
            with patch.object(release.android.Readelf, "__call__", return_value="zzz_embed_open"):
                with self.assertRaisesRegex(ValueError, "engine API"):
                    release.check_binary(path, True)
            with patch.object(release.android.Readelf, "__call__", return_value=""):
                with self.assertRaisesRegex(ValueError, "TLS"):
                    release.check_binary(path, True, android_arm64=True)

    def test_macos_symbol_check_withholds_private_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "libxybrid_bolt.dylib"
            path.write_bytes(release.android.MARKER)
            for status, symbol, message in ((1, b"private", "nm failed"), (0, b"_zzz_embed_open", "escapes")):
                result = subprocess.CompletedProcess(["nm"], status, symbol, b"private")
                with patch.object(release.subprocess, "run", return_value=result) as nm:
                    with self.assertRaisesRegex(ValueError, message) as error:
                        release.check_binary(path, True)
                    self.assertEqual(nm.call_args.kwargs["stderr"], subprocess.DEVNULL)
                    self.assertNotIn("private", str(error.exception))

    def test_android_speech_check_requires_an_arm64_shared_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "libxybrid_bolt.so"
            path.write_bytes(release.android.MARKER)
            with self.assertRaisesRegex(ValueError, "shared library"):
                release.check_binary(path.with_suffix(".a"), True, android_arm64=True)
            with (patch.object(release.android.Readelf, "__call__") as readelf,
                  patch.object(release.android, "missing_canary", return_value=[]),
                  patch.object(sys, "argv", ["zzz_release.py", "check-binary", "--android-arm64", str(path)])):
                readelf.return_value = "Machine: X86-64\n  TLS 0x100\n"
                with self.assertRaisesRegex(ValueError, "expected Android arm64"):
                    release.main()
                readelf.return_value = "Machine: AArch64\n  TLS 0x100\n"
                release.main()


class LicenseTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = {"TERMS.md": b"runtime terms", "LICENSES/Test.txt": b"license"}
        ort = release.ROOT / "bindings/kotlin/src/main/assets/xybrid/onnxruntime"
        self.ort = (ort / "LICENSE").read_bytes() + b"\n\n" + (ort / "ThirdPartyNotices.txt").read_bytes()
        pins = {name: hashlib.sha256(value).hexdigest() for name, value in self.data.items()}
        self.enterContext(patch.object(release, "NOTICES", pins))

    def archive(self, entries):
        path = self.root / "android.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in entries.items():
                archive.writestr(release.android.NOTICE_ROOT + name, data)
            archive.writestr("arm64-v8a/libxybrid_bolt.so", b"never copied")
        return path

    def test_notices_keep_every_byte_and_original_licenses(self):
        archive = self.archive(self.data)
        dest = self.root / "engine-notices"
        release.stage_notices(archive, dest)
        self.assertEqual({str(f.relative_to(dest)): f.read_bytes()
                          for f in dest.rglob("*") if f.is_file()}, self.data)
        for flutter, original in ((True, "bindings/flutter/NOTICE"), (False, "crates/llama-cpp-sys/NOTICE")):
            sidecar = self.root / "NOTICES"
            release.combined_notices(archive, sidecar, flutter=flutter)
            content = sidecar.read_bytes()
            self.assertIn((release.ROOT / original).read_bytes(), content)
            for name, value in self.data.items():
                self.assertIn(b"zzz/" + name.encode() + b" -----\n\n" + value, content)
            self.assertNotIn(b"never copied", content)
            self.assertEqual(content.count(self.ort), 1 if flutter else 0)

    def test_macos_cli_appends_ort_to_release_and_rehearsal_notices(self):
        sidecar = self.root / "xybrid.NOTICE"
        release.combined_notices(self.archive(self.data), sidecar, flutter=False)
        for original in (sidecar.read_bytes(), b"llama only"):
            sidecar.write_bytes(original)
            with patch.object(sys, "argv", ["zzz_release.py", "append-ort-notice", str(sidecar)]):
                release.main()
            self.assertEqual(sidecar.read_bytes(), original + b"\n\n----- ONNX Runtime -----\n\n" + self.ort)

    def test_missing_extra_wrong_digest_and_unpinned_paths_cannot_be_packaged(self):
        for entries in ({"TERMS.md": b"runtime terms"}, {**self.data, "receipt.json": b"extra"},
                        {**self.data, "TERMS.md": b"tampered"},
                        {"TERMS.md": b"runtime terms", "../other": b"license"}):
            with self.assertRaises(ValueError):
                release.stage_notices(self.archive(entries), self.root / "out")
            self.assertFalse((self.root / "out").exists())

    def test_linux_wheel_requires_both_runtimes_the_bridge_and_notices(self):
        tag = "cp312-cp312-manylinux_2_28_x86_64"
        wheel = self.root / f"xybrid-1.0-{tag}.whl"
        binaries = ("libxybrid_bolt.so", "_native.so")
        bolt = self.root / "_bolt"
        bolt.mkdir()
        (self.root / "notices").mkdir()
        files = {f"_bolt/{name}": name.encode() for name in (*binaries, "libonnxruntime.so")}
        files["notices/onnxruntime-NOTICE.txt"] = b"license\n\nthird-party"
        for name, data in files.items():
            (self.root / name).write_bytes(data)

        def pack(contents, root="xybrid/"):
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("xybrid-1.0.dist-info/WHEEL", f"Root-Is-Purelib: false\nTag: {tag}\n")
                archive.writestr(root + "__init__.py", b"")
                for name, data in contents.items():
                    archive.writestr(root + name, data)
                for name, data in self.data.items():
                    archive.writestr(root + "notices/zzz/" + name, data)

        with patch.object(wheels, "check_linux_library") as check:
            pack(files)
            wheels.verify_wheel(wheel, bolt, binaries)
            self.assertEqual([call.args[0].name for call in check.call_args_list],
                             [*binaries, "libonnxruntime.so"])
            for name in files:
                for replacement in ({}, {name: b"other build"}):
                    pack({k: v for k, v in files.items() if k != name} | replacement)
                    with self.assertRaisesRegex(ValueError, Path(name).name):
                        wheels.verify_wheel(wheel, bolt, binaries)
            pack(files, "xybrid-1.0.data/purelib/xybrid/")
            with self.assertRaisesRegex(ValueError, "platlib"):
                wheels.verify_wheel(wheel, bolt, binaries)
            with self.assertRaisesRegex(ValueError, "manylinux_2_28"):
                wheels.verify_wheel(self.root / "xybrid-1.0-cp312-cp312-linux_x86_64.whl", bolt, binaries)

    def test_linux_wheel_rejects_newer_glibc_and_wrong_architecture(self):
        header = "Class: ELF64\nMachine: Advanced Micro Devices X86-64\n"
        versions = "Name: GLIBC_2.9  Flags: none\nName: GLIBC_2.28  Flags: none\n"
        path = self.root / "_native.so"
        with patch.object(wheels.subprocess, "check_output", return_value=header + versions) as readelf:
            wheels.check_linux_library(path)
            for output in (header, header.replace("X86-64", "AArch64") + versions,
                           header + versions + "Name: GLIBC_2.34  Flags: none\n"):
                readelf.return_value = output
                with self.assertRaisesRegex(ValueError, "_native.so"):
                    wheels.check_linux_library(path)

    def test_apple_wheel_matches_both_macos_arm64_binaries(self):
        native = self.root / "_bolt"
        native.mkdir()
        bolt = native / "libxybrid_bolt.dylib"
        bridge = native / "_native.cpython-312-darwin.so"
        (self.root / "notices").mkdir()
        (self.root / "notices" / wheels.ORT_NOTICE).write_bytes(self.ort)
        binaries = (bolt.name, bridge.name)
        wheel = self.root / "xybrid-1.0-cp312-cp312-macosx_14_0_arm64.whl"

        def macho(arch=0x100000C, platform=1, minimum=14):
            # A thin 64-bit header and one LC_BUILD_VERSION load command.
            return (struct.pack("<8I", 0xFEEDFACF, arch, 0, 6, 1, 24, 0, 0)
                    + struct.pack("<6I", 0x32, 24, platform, minimum << 16, 0, 0))

        bolt.write_bytes(macho())
        bridge.write_bytes(macho())
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("xybrid-1.0.dist-info/WHEEL",
                             "Root-Is-Purelib: false\nTag: cp312-cp312-macosx_14_0_arm64\n")
            archive.writestr("xybrid/__init__.py", b"")
            for name in binaries:
                archive.writestr("xybrid/_bolt/" + name, macho())
            for name, data in self.data.items():
                archive.writestr("xybrid/notices/zzz/" + name, data)
        with self.assertRaisesRegex(ValueError, wheels.ORT_NOTICE):
            wheels.verify_wheel(wheel, native, binaries)
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr("xybrid/notices/onnxruntime-NOTICE.txt", self.ort)
        wheels.verify_wheel(wheel, native, binaries)
        with self.assertRaisesRegex(ValueError, "arm64"):
            wheels.verify_wheel(wheel.with_name(wheel.name.replace("arm64", "universal2")), native, binaries)
        for library in (bolt, bridge):
            for invalid in (macho(arch=0x1000007), macho(platform=2), macho(minimum=15)):
                library.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, library.name):
                    wheels.verify_wheel(wheel, native, binaries)
                library.write_bytes(macho())

    def test_universal_python_builds_an_arm64_only_wheel(self):
        # A universal2 CPython can keep its original platform even when
        # ARCHFLAGS selects arm64. Exercise the environment passed to pip.
        library = self.root / "libxybrid_bolt.dylib"
        library.write_bytes(b"bolt")

        def build(command, *, env, **kwargs):
            if "wheel" not in command:
                self.assertIn("-arch", command)
                self.assertIn("arm64", command)
                return
            self.assertEqual("macosx-14.0-arm64", env["_PYTHON_HOST_PLATFORM"])
            self.assertEqual("14.0", env["MACOSX_DEPLOYMENT_TARGET"])
            notice = kwargs["cwd"] / "xybrid/notices/onnxruntime-NOTICE.txt"
            self.assertEqual(notice.read_bytes(), self.ort)
            dist = Path(command[command.index("--wheel-dir") + 1])
            dist.mkdir()
            (dist / "xybrid-1.0-cp311-cp311-macosx_14_0_arm64.whl").touch()

        with (patch.object(wheels.sys, "platform", "darwin"),
              patch.dict(os.environ, _PYTHON_HOST_PLATFORM="macosx-10.9-universal2"),
              patch.object(wheels, "check_binary"), patch.object(wheels, "verify_wheel"),
              patch.object(wheels.subprocess, "check_output", return_value="include\n.cpython-311-darwin.so\n"),
              patch.object(wheels.subprocess, "run", side_effect=build)):
            wheels.package(library, self.archive(self.data), self.root / "dist", "python3.11")


class AudioTests(unittest.TestCase):
    def test_requires_complete_audible_pcm(self):
        for pcm in (b"", b"\xff" * 4798, b"\xff" * 4801, bytes(4800), b"\x01\x00" * 2400):
            with self.assertRaises(ValueError):
                speech.check_pcm(pcm)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "speech.wav"
            for rate in (16000, 24000):
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, rate, 0, "NONE", ""))
                    out.writeframes(struct.pack("<h", -32768) * 2400)
                if rate == 24000:
                    speech.check_wav(path)
                else:
                    with self.assertRaisesRegex(ValueError, "24 kHz"):
                        speech.check_wav(path)
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "truncated"):
                speech.check_wav(path)


if __name__ == "__main__":
    unittest.main()

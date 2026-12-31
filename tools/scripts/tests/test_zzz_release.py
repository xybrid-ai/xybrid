"""Offline tests for SDK release packaging. No private archives or model files."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import zzz_release as release


class SpeechBuildTests(unittest.TestCase):
    def test_targets_are_pinned_and_never_overwrite_one_another(self):
        manifest = json.loads((release.ROOT / "crates/zzz-sys/natives-manifest.json").read_bytes())
        pins = {archive["target"] for archive in manifest["archives"]}
        for group, builds in release.BUILDS.items():
            outputs = [release.destination(triple, target)
                       for triple, _, targets in builds for target in targets]
            self.assertEqual(len(set(outputs)), len(outputs))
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
            with (patch.object(release.subprocess, "run") as build,
                  patch.object(release.subprocess, "check_output", return_value=str(fake)) as query):
                release.build("elf", output)
            self.assertEqual(len(build.call_args_list), 4)
            self.assertEqual(len(query.call_args_list), 4)
            for call in build.call_args_list + query.call_args_list:
                args = call.args[0]
                self.assertIn("--//:tts_zzz=true", args)
                self.assertIn(f"--repo_env=XYBRID_ZZZ_PREBUILT_DIR={tmp}/zzz-inputs", args)
            self.assertTrue((output / "bolt/aarch64-linux-android/libxybrid_bolt.so").is_file())
            self.assertTrue((output / "flutter/x86_64-unknown-linux-gnu/libxybrid_flutter_ffi.so").is_file())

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
            self.assertEqual(5, check.call_count)
            extra = root / "flutter" / "receipt.json"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "unexpected file set"):
                release.verify("apple", root)
            extra.unlink()
            library = root / "bolt/aarch64-apple-darwin/libxybrid_bolt.dylib"
            library.unlink()
            with self.assertRaisesRegex(ValueError, "unexpected file set"):
                release.verify("apple", root)
            library.symlink_to(path)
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
        dest = self.root / "notices"
        release.stage_notices(archive, dest)
        self.assertEqual({str(f.relative_to(dest)): f.read_bytes()
                          for f in dest.rglob("*") if f.is_file()}, self.data)
        sidecar = self.root / "NOTICES"
        release.combined_notices(archive, sidecar)
        content = sidecar.read_bytes()
        self.assertIn((release.ROOT / "bindings/flutter/NOTICE").read_bytes(), content)
        for name, value in self.data.items():
            self.assertIn(b"zzz/" + name.encode() + b" -----\n\n" + value, content)
        self.assertNotIn(b"never copied", content)

    def test_missing_extra_wrong_digest_and_unpinned_paths_cannot_be_packaged(self):
        for entries in ({"TERMS.md": b"runtime terms"}, {**self.data, "receipt.json": b"extra"},
                        {**self.data, "TERMS.md": b"tampered"},
                        {"TERMS.md": b"runtime terms", "../other": b"license"}):
            with self.assertRaises(ValueError):
                release.stage_notices(self.archive(entries), self.root / "out")
            self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()

"""Exercise the public Apple notice assembly without native compilation."""

import importlib.util
from pathlib import Path
import stat
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[3]
ORT = ROOT / "bindings/kotlin/src/main/assets/xybrid/onnxruntime"
ORT_FILES = [ORT / "LICENSE", ORT / "ThirdPartyNotices.txt"]
LLAMA = ROOT / "crates/llama-cpp-sys/NOTICE"
SPEC = importlib.util.spec_from_file_location(
    "native_apple_notices", ROOT / "bindings/apple/pack_native_notices.py"
)
PACK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACK)


class NativeAppleNoticeTests(unittest.TestCase):
    def test_archive_preserves_native_bytes_and_contains_complete_notices(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.zip"
            output = Path(directory) / "output.zip"
            entries = {
                "XybridFFI.xcframework/Info.plist": b"fixture plist",
                "XybridFFI.xcframework/ios-arm64/XybridFFI.framework/XybridFFI": b"fixture native",
            }
            with zipfile.ZipFile(source, "w") as archive:
                for name, data in entries.items():
                    info = zipfile.ZipInfo(name)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    archive.writestr(info, data)
            original = source.read_bytes()
            PACK.package(source, LLAMA, ORT_FILES, output)
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(
                    entries | {"XybridFFI.xcframework/Notices/llama/NOTICE": LLAMA.read_bytes()} |
                    {f"XybridFFI.xcframework/Notices/onnxruntime/{p.name}": p.read_bytes() for p in ORT_FILES},
                    {name: archive.read(name) for name in archive.namelist()},
                )
            self.assertEqual(original, source.read_bytes())

    def test_missing_or_duplicate_ort_text_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.zip"
            output = Path(directory) / "output.zip"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("XybridFFI.xcframework/Info.plist", b"fixture plist")
                archive.writestr("XybridFFI.xcframework/Notices/onnxruntime/LICENSE", b"stale")
            with self.assertRaisesRegex(ValueError, "expected the ONNX Runtime"):
                PACK.package(source, LLAMA, ORT_FILES[:1], output)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                PACK.package(source, LLAMA, ORT_FILES, output)
            self.assertFalse(output.exists())

    def test_gradle_and_bazel_android_asset_matches_the_canonical_notice(self):
        self.assertEqual(
            (ROOT / "crates/llama-cpp-sys/NOTICE").read_bytes(),
            (ROOT / "bindings/kotlin/src/main/assets/xybrid/llama/NOTICE").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()

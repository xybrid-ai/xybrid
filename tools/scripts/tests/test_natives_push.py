"""Check that incomplete native slices never reach the write-once publisher."""

import os
import subprocess
import tempfile
import tarfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "natives-push.sh"


# One whole member, which is what `native_build.py check-slice` requires.
ARCHIVE = (b"!<arch>\n" + b"member.o/".ljust(16) + b"0".ljust(12) + b"0".ljust(6) + b"0".ljust(6)
           + b"644".ljust(8) + b"4".ljust(10) + b"`\n" + bytes(4))


class NativesPushTests(unittest.TestCase):
    def publish(self, target, features, include_hash):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binaries = root / "bin"
            binaries.mkdir()
            push_log = root / "push.log"
            stubs = {
                "oras": (
                    '#!/bin/sh\n'
                    'case "$1" in\n'
                    '  manifest) exit 1 ;;\n'
                    '  push) printf "%s\\n" "$@" > "$XYBRID_TEST_ORAS_LOG" ;;\n'
                    '  *) exit 2 ;;\n'
                    'esac\n'
                ),
                "cmake": "#!/bin/sh\necho 'cmake version 3.31.0'\n",
                "cc": "#!/bin/sh\necho 'test cc 1.0'\n",
            }
            for name, source in stubs.items():
                binary = binaries / name
                binary.write_text(source)
                binary.chmod(0o755)

            export = root / "export"
            slice_dir = export / target
            (slice_dir / "include").mkdir(parents=True)
            libraries = slice_dir / "lib"
            libraries.mkdir()
            names = ["llama", "ggml", "ggml-base", "ggml-cpu"]
            if features in ("vision", "vision-vulkan"):
                names.append("mtmd")
                if include_hash:
                    names += ["vendor-hash", "vendor-wuffs"]
            if features in ("vulkan", "vision-vulkan"):
                names += ["ggml-vulkan", "ggml-vulkan-shaderc-combined"]
            prefix, suffix = ("", ".lib") if "windows-msvc" in target else ("lib", ".a")
            for name in names:
                (libraries / f"{prefix}{name}{suffix}").write_bytes(ARCHIVE)

            result = subprocess.run(
                ["bash", str(SCRIPT), target, features, str(export)],
                env=dict(
                    os.environ,
                    PATH=f"{binaries}{os.pathsep}{os.environ['PATH']}",
                    CC="cc",
                    XYBRID_TEST_ORAS_LOG=str(push_log),
                    XYBRID_NATIVES_PKG="ghcr.io/xybrid-ai/test-natives",
                ),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if (slice_dir / "native.tar.gz").exists():
                with tarfile.open(slice_dir / "native.tar.gz") as archive:
                    self.assertEqual(
                        (SCRIPT.parents[2] / "crates/llama-cpp-sys/NOTICE").read_bytes(),
                        archive.extractfile("NOTICE").read(),
                    )
            return (
                result,
                push_log.read_text() if push_log.exists() else None,
                (slice_dir / "native.tar.gz").exists(),
            )

    # The feature sets each target supports (native-build.json): Vulkan is
    # Linux only.
    VISION_SLICES = (
        ("x86_64-unknown-linux-gnu", "vision"),
        ("x86_64-unknown-linux-gnu", "vision-vulkan"),
        ("x86_64-pc-windows-msvc", "vision"),
    )

    def test_vision_without_hash_is_rejected_before_publication(self):
        for target, features in self.VISION_SLICES:
            with self.subTest(target=target, features=features):
                result, push, packed = self.publish(target, features, include_hash=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("vendor-hash", result.stderr)
                self.assertIn("refusing to publish incomplete slice", result.stderr)
                self.assertIsNone(push)
                self.assertFalse(packed)

    def test_complete_vision_slice_is_published(self):
        for target, features in self.VISION_SLICES:
            with self.subTest(target=target, features=features):
                result, push, packed = self.publish(target, features, include_hash=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIsNotNone(push)
                self.assertEqual(push.splitlines()[0], "push")
                self.assertIn(f"dev.xybrid.features={features}", push)
                self.assertTrue(packed)

    def test_a_feature_set_the_target_cannot_build_is_refused(self):
        result, push, packed = self.publish("x86_64-pc-windows-msvc", "vision-vulkan", include_hash=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not supported on windows", result.stderr)
        self.assertIsNone(push)
        self.assertFalse(packed)

    def test_base_slice_does_not_require_vision_archives(self):
        result, push, packed = self.publish("x86_64-unknown-linux-gnu", "base", include_hash=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(push)
        self.assertTrue(packed)


if __name__ == "__main__":
    unittest.main()

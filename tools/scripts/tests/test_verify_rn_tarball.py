"""The tested React Native archive must contain exactly what the tag packs."""

import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_rn_tarball import compare  # noqa: E402


FILES = [
    ("package.json", b'{"version":"1.0.0","xybrid":{"iosXcframeworkSha256":"same"}}'),
    ("android/build.gradle", b"same Kotlin pin"),
    ("src/index.ts", b"new API"),
    ("ios/XybridModule.mm", b"new iOS shim"),
    ("android/src/main/java/ai/xybrid/reactnative/XybridModule.kt", b"new Android shim"),
]


def pack(path, files, *, mtime=1, mode=0o644):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files:
            item = tarfile.TarInfo("package/" + name)
            item.mtime = mtime
            item.mode = mode
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))


class ReactNativeTarballTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tag = Path(temp.name) / "tag.tgz"
        self.candidate = Path(temp.name) / "tested.tgz"
        pack(self.tag, FILES)

    def test_order_and_timestamps_do_not_change_a_package(self):
        pack(self.candidate, reversed(FILES), mtime=2)
        self.assertEqual(compare(self.candidate, self.tag), len(FILES))

    def test_rejects_stale_sources_even_when_native_pins_match(self):
        for path, _ in FILES[2:]:
            with self.subTest(path=path):
                pack(self.candidate, [(name, b"old" if name == path else data) for name, data in FILES])
                with self.assertRaisesRegex(ValueError, path):
                    compare(self.candidate, self.tag)

    def test_file_list_and_permissions_must_match(self):
        for files, mode in [
            (FILES[:-1], 0o644),
            (FILES + [("extra", b"")], 0o644),
            (FILES + FILES[:1], 0o644),
            (FILES, 0o755),
        ]:
            with self.subTest(files=files, mode=mode):
                pack(self.candidate, files, mode=mode)
                with self.assertRaises(ValueError):
                    compare(self.candidate, self.tag)

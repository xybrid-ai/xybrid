"""The Run Script bindings/apple/README.md gives Swift package apps for the notices.

Swift Package Manager copies nothing but the slices from the XCFramework, so
the README tells app developers to copy its Notices/ folder with a Run Script
build phase. No CI job builds a Swift package consumer app, so this runs the
README's script itself against fake derived-data trees laid out the way Xcode
lays them out for a build and for an archive. The temporary folder has a Build/
component above the derived data, as a project folder called Build would, so
the script must strip only the last one.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
README = ROOT / "bindings/apple/README.md"
MARKER = "<!-- spm-notices-script: tools/scripts/tests/test_spm_notices_script.py runs this block -->"
NOTICES = {
    "llama/NOTICE": b"llama.cpp\n",
    "onnxruntime/LICENSE": b"MIT\n",
    "onnxruntime/ThirdPartyNotices.txt": b"ONNX Runtime dependencies\n",
    "zzz/RUNTIME_TERMS.md": b"terms\n",
    "zzz/LICENSES/Zig-MIT.txt": b"zig\n",
}


def readme_script():
    text = README.read_text(encoding="utf-8")
    match = re.search(re.escape(MARKER) + r"\n```bash\n(.*?)```\n", text, re.S)
    if not match:
        raise AssertionError("the README's notices script block is missing")
    return match.group(1)


def tree(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@unittest.skipUnless(shutil.which("bash") and shutil.which("find"), "needs bash and find")
class SwiftPackageNoticesScriptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "Build"
        self.derived = self.root / "DerivedData" / "Example-abc"
        self.script = Path(temporary.name) / "notices.sh"
        self.script.write_text(readme_script(), encoding="utf-8")

    def stage(self, *parts, packages=None, notices=NOTICES):
        packages = packages or self.derived / "SourcePackages"
        framework = packages.joinpath("artifacts", "xybrid", *parts, "XybridFFI.xcframework")
        for name, data in notices.items():
            path = framework / "Notices" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (framework / "ios-arm64").mkdir(parents=True)
        return framework

    def run_script(self, build_dir, target_build_dir, **settings):
        env = {key: value for key, value in os.environ.items() if key != "XYBRID_SOURCE_PACKAGES"}
        env.update(BUILD_DIR=str(build_dir), TARGET_BUILD_DIR=str(target_build_dir),
                   UNLOCALIZED_RESOURCES_FOLDER_PATH="Example.app")
        for key, value in settings.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = str(value)
        return subprocess.run(["bash", str(self.script)], env=env, capture_output=True, text=True)

    def test_a_build_copies_the_notices_tree_into_the_app(self):
        self.stage("XybridFFI")
        products = self.derived / "Build/Products/Debug-iphonesimulator"
        result = self.run_script(products, products)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(NOTICES, tree(products / "Example.app/XybridNotices"))

    def test_an_archive_finds_the_same_artifacts(self):
        self.stage("XybridFFI")
        archive = self.derived / "Build/Intermediates.noindex/ArchiveIntermediates/Example"
        result = self.run_script(archive / "BuildProductsPath",
                                 archive / "InstallationBuildProductsLocation/Applications")
        self.assertEqual(0, result.returncode, result.stderr)
        app = archive / "InstallationBuildProductsLocation/Applications/Example.app"
        self.assertEqual(NOTICES, tree(app / "XybridNotices"))

    def test_the_layout_without_a_target_folder_works_too(self):
        # Older Xcode releases put the framework straight under the package.
        self.stage()
        products = self.derived / "Build/Products/Release-iphoneos"
        self.assertEqual(0, self.run_script(products, products).returncode)
        self.assertEqual(NOTICES, tree(products / "Example.app/XybridNotices"))

    def test_a_leftover_layout_beside_the_current_one_still_copies_one_tree(self):
        # Derived data kept across an Xcode update can hold both layouts.
        self.stage()
        self.stage("XybridFFI")
        products = self.derived / "Build/Products/Debug-iphoneos"
        result = self.run_script(products, products)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(NOTICES, tree(products / "Example.app/XybridNotices"))

    def test_xybrid_source_packages_names_packages_outside_derived_data(self):
        # xcodebuild -clonedSourcePackagesDirPath, a SYMROOT override or a
        # custom build location.
        packages = self.root / "PackageCache"
        self.stage("XybridFFI", packages=packages)
        products = self.root / "Example/build/Release-iphoneos"
        result = self.run_script(products, products, XYBRID_SOURCE_PACKAGES=packages)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(NOTICES, tree(products / "Example.app/XybridNotices"))

    def test_a_rebuild_drops_notices_the_framework_no_longer_has(self):
        self.stage("XybridFFI")
        products = self.derived / "Build/Products/Debug-iphoneos"
        stale = products / "Example.app/XybridNotices/zzz/OLD.md"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old\n")
        self.assertEqual(0, self.run_script(products, products).returncode)
        self.assertEqual(NOTICES, tree(products / "Example.app/XybridNotices"))

    def test_the_build_fails_without_the_notices(self):
        products = self.derived / "Build/Products/Debug-iphoneos"
        result = self.run_script(products, products)
        self.assertEqual(1, result.returncode)
        self.assertIn("error: Xybrid's notices were not found under", result.stderr)
        self.assertIn(str(self.derived / "SourcePackages/artifacts/xybrid"), result.stderr)
        self.assertFalse((products / "Example.app/XybridNotices").exists())

    def test_a_framework_without_the_llama_notice_fails_the_build(self):
        # A release before 0.18.0 carries no Notices/ folder at all.
        self.stage("XybridFFI", notices={})
        products = self.derived / "Build/Products/Debug-iphoneos"
        result = self.run_script(products, products)
        self.assertEqual(1, result.returncode)
        self.assertIn("error: Xybrid's notices were not found under", result.stderr)
        self.assertFalse((products / "Example.app/XybridNotices").exists())

    def test_an_unset_build_setting_stops_the_script_before_it_deletes(self):
        self.stage("XybridFFI")
        products = self.derived / "Build/Products/Debug-iphoneos"
        kept = products / "XybridNotices/kept"
        kept.parent.mkdir(parents=True)
        kept.write_bytes(b"kept\n")
        result = self.run_script(products, products, UNLOCALIZED_RESOURCES_FOLDER_PATH=None)
        self.assertNotEqual(0, result.returncode)
        self.assertEqual({"kept": b"kept\n"}, tree(products / "XybridNotices"))

    def test_the_docs_point_swift_users_at_the_script(self):
        for page in ("docs/content/docs/(integration)/sdks/ios.mdx",
                     "docs/content/docs/(integration)/sdks/ios.zh.mdx"):
            with self.subTest(page=page):
                text = (ROOT / page).read_text(encoding="utf-8")
                self.assertIn("bindings/apple/README.md#third-party-notices", text)
        self.assertIn("### Third-party notices\n", README.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

"""React Native ships the XCFramework's license notices inside the app.

The XCFramework carries its notices at XybridFFI.xcframework/Notices/, beside
the slices, where no build phase copies them into an app. The pod's
XybridNotices resource bundle does, and build-react-native.yml's iOS job checks
the built example app for them. These checks keep the podspec, the staging
script and that job pointing at the same folder.
"""

from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/scripts"))

from ci_gate import LANE_PATHS, path_selected  # noqa: E402

PODSPEC = ROOT / "bindings/react-native/react-native-xybrid.podspec"
NATIVES = ROOT / "bindings/react-native/ios/xybrid_natives.rb"
WORKFLOW = ROOT / ".github/workflows/build-react-native.yml"
LLAMA_NOTICE = "crates/llama-cpp-sys/NOTICE"
NOTICES = "ios/Frameworks/XybridFFI.xcframework/Notices"


def job(text, name):
    """Return one job's block: from `  name:` to the next top-level job."""
    match = re.search(rf"^  {name}:\n(.*?)(?=^  [a-z][a-z0-9_-]*:\n|\Z)", text, re.M | re.S)
    if not match:
        raise AssertionError(f"no {name} job")
    return match.group(1)


def steps(block):
    """Split a job's steps into (name, body) pairs, in order."""
    parts = re.split(r"^      - (?=name:|uses:)", block, flags=re.M)[1:]
    named = []
    for part in parts:
        title = re.match(r"name: (.*)", part)
        named.append((title.group(1).strip() if title else "", part))
    return named


class ReactNativeNoticesTests(unittest.TestCase):
    def setUp(self):
        self.podspec = PODSPEC.read_text(encoding="utf-8")
        self.ios = job(WORKFLOW.read_text(encoding="utf-8"), "ios")
        self.steps = steps(self.ios)
        self.names = [name for name, _ in self.steps]

    def step(self, name):
        return dict(self.steps)[name]

    def test_the_pod_bundles_the_staged_frameworks_notices_folder(self):
        bundles = re.findall(r"^\s*s\.resource_bundles\s*=\s*(.+)$", self.podspec, re.M)
        self.assertEqual(bundles, ['{ "XybridNotices" => ["%s"] }' % NOTICES])
        # Naming the folder (no glob) adds one reference to the directory,
        # so the bundle keeps Notices/llama/NOTICE instead of flattening the
        # tree.
        self.assertNotIn("*", bundles[0])
        # The folder sits inside the framework prepare! stages and vendors.
        natives = NATIVES.read_text(encoding="utf-8")
        self.assertIn("FRAMEWORK = 'XybridFFI.xcframework'.freeze", natives)
        self.assertIn('"ios/Frameworks/#{FRAMEWORK}"', natives)
        self.assertIn("s.vendored_frameworks = XybridNatives.prepare!(__dir__)", self.podspec)

    def test_the_ios_job_builds_into_a_known_derived_data_path(self):
        build = self.step("Build the example (iOS Simulator)")
        self.assertIn("-derivedDataPath build/DerivedData", build)
        self.assertIn("-scheme example", build)
        self.assertIn("-configuration Debug", build)
        self.assertIn("-sdk iphonesimulator", build)

    def test_the_ios_job_fails_unless_the_app_carries_the_notices(self):
        name = "The example app carries the XCFramework's notices"
        self.assertEqual(self.names[-1], name)
        self.assertEqual(self.names.index(name), self.names.index("Build the example (iOS Simulator)") + 1)
        check = self.step(name)
        self.assertIn("working-directory: bindings/react-native/example/ios", check)
        self.assertIn("set -euo pipefail", check)
        self.assertIn("app=build/DerivedData/Build/Products/Debug-iphonesimulator/example.app", check)
        self.assertIn(f'notices="$GITHUB_WORKSPACE/bindings/react-native/{NOTICES}"', check)
        # Exactly one bundle, the whole tree byte for byte, and llama.cpp's
        # NOTICE equal to its source.
        self.assertIn("-name XybridNotices.bundle", check)
        self.assertIn('[ "$count" = 1 ]', check)
        self.assertIn('diff -r "$notices" "$bundle/Notices"', check)
        self.assertIn(f'cmp "$GITHUB_WORKSPACE/{LLAMA_NOTICE}" "$bundle/Notices/llama/NOTICE"', check)
        self.assertNotIn("continue-on-error", check)
        self.assertNotIn("|| true", check)

    def test_the_pod_install_stages_the_framework_the_check_reads(self):
        install = self.step("pod install")
        self.assertIn("working-directory: bindings/react-native", install)
        self.assertIn("XYBRID_XCFRAMEWORK_PATH:", install)

    def test_the_react_native_lane_runs_on_every_input_of_the_check(self):
        for path in (
            "bindings/react-native/react-native-xybrid.podspec",
            "bindings/react-native/ios/xybrid_natives.rb",
            "bindings/apple/pack_native_notices.py",
            "bindings/apple/BUILD.bazel",
            LLAMA_NOTICE,
            ".github/workflows/build-react-native.yml",
        ):
            with self.subTest(path=path):
                self.assertTrue(path_selected(LANE_PATHS["react_native"], path))

    def test_the_framework_packs_the_notice_the_check_compares(self):
        # The iOS job's cmp is the only check that the built framework's
        # llama/NOTICE is crates/llama-cpp-sys/NOTICE. Pin the Bazel wiring
        # here instead of running that macOS lane on every edit of
        # crates/llama-cpp-sys/BUILD.bazel.
        apple = (ROOT / "bindings/apple/BUILD.bazel").read_text(encoding="utf-8")
        framework = re.search(r'native_notices_xcframework\(\s*name = "XybridFFI",(.*?)\n\)', apple, re.S)
        self.assertIsNotNone(framework)
        self.assertIn('notice = "//crates/llama-cpp-sys:decision_notices",', framework.group(1))
        llama = (ROOT / "crates/llama-cpp-sys/BUILD.bazel").read_text(encoding="utf-8")
        group = re.search(r'filegroup\(\s*name = "decision_notices",(.*?)\n\)', llama, re.S)
        self.assertIsNotNone(group)
        self.assertIn('srcs = ["NOTICE"],', group.group(1))


if __name__ == "__main__":
    unittest.main()

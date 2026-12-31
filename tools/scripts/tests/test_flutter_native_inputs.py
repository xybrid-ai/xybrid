"""Tests for the release's Flutter native inputs digest."""

from __future__ import annotations
import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "flutter_native_inputs.py"
SPEC = importlib.util.spec_from_file_location("flutter_native_inputs", SCRIPT)
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)

CARGO_TOML = "bindings/flutter/rust/Cargo.toml"
FLUTTER_SRC = "bindings/flutter/rust/src/lib.rs"
CORE_SRC = "crates/xybrid-core/src/lib.rs"
LLAMA = "vendor/llama-cpp"


def cargo_toml(version: str) -> str:
    return f'[package]\nname = "xybrid_flutter"\nversion = "{version}"\n'


class PathRulesTests(unittest.TestCase):
    def test_native_inputs_are_tracked(self):
        for path in (CORE_SRC, "crates/llama-cpp-sys/build.rs", "crates/zzz-sys/natives-manifest.json",
                     "macros/src/lib.rs", LLAMA, "vendor/ort-android/arm64-v8a/libonnxruntime.so",
                     ".gitmodules", "Cargo.toml", "Cargo.lock", "MODULE.bazel", "MODULE.bazel.lock",
                     "BUILD.bazel", ".bazelrc", ".bazelversion", "rules_rs.patch", "bazel/ggml/android.bzl",
                     ".cargo/config.toml", "bindings/flutter/rust/BUILD.bazel", FLUTTER_SRC,
                     "tools/scripts/zzz_release.py",
                     "bindings/flutter/cargokit/build_tool/lib/src/android_environment.dart"):
            with self.subTest(path=path):
                self.assertTrue(guard.feeds_libraries(path))

    def test_every_workspace_manifest_is_tracked(self):
        # Bazel resolves third-party crates once for the whole workspace, with
        # every member's features merged into what the library links.
        for path in ("integration-tests/Cargo.toml", "xtask/Cargo.toml", "bindings/web/runtime/Cargo.toml",
                     "crates/xybrid-core/Cargo.toml", "macros/Cargo.toml"):
            with self.subTest(path=path):
                self.assertTrue(guard.feeds_libraries(path))

    def test_files_no_build_reads_are_ignored(self):
        for path in ("README.md", "crates/xybrid-sdk/README.md", "docs/content/docs/quickstart.mdx",
                     ".github/workflows/release-prep.yml", ".github/llamacpp-version.json",
                     guard.NATIVES_MANIFEST, "crates/xybrid-core/tests/system_validation.rs",
                     "crates/xybrid-core/benches/pipeline.rs", "crates/xybrid-sdk/examples/run.rs",
                     "macros/tests/expand.rs", "Package.swift", "bindings/flutter/lib/xybrid.dart",
                     "bindings/flutter/cargokit/build_pod.sh", "bindings/kotlin/BUILD.bazel",
                     "integration-tests/BUILD.bazel", "integration-tests/src/lib.rs", "xtask/src/main.rs",
                     "tools/scripts/BUILD.bazel"):
            with self.subTest(path=path):
                self.assertFalse(guard.feeds_libraries(path))


class GitFixture(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.root = Path(directory.name).resolve()
        # Real Git calls, including the script's, use a controlled environment
        # rather than host config, hooks or credentials.
        environment = {"PATH": os.defpath, "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1",
                       "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
                       "GIT_CONFIG_COUNT": "2",
                       "GIT_CONFIG_KEY_0": "maintenance.auto", "GIT_CONFIG_VALUE_0": "false",
                       "GIT_CONFIG_KEY_1": "gc.auto", "GIT_CONFIG_VALUE_1": "0"}
        environment_patch = patch.dict(os.environ, environment, clear=True)
        environment_patch.start()
        self.addCleanup(environment_patch.stop)
        self.addCleanup(directory.cleanup)
        self.git("init", "--quiet", "--initial-branch=master")
        self.git("config", "core.hooksPath", os.devnull)
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Test")
        (self.root / LLAMA).mkdir(parents=True)
        self.commit("initial", {
            CARGO_TOML: cargo_toml("0.1.0"),
            FLUTTER_SRC: "pub fn api() {}\n",
            "bindings/flutter/rust/BUILD.bazel": "rust_shared_library()\n",
            CORE_SRC: "pub fn run() {}\n",
            "crates/xybrid-core/tests/smoke.rs": "#[test]\nfn smoke() {}\n",
            "integration-tests/Cargo.toml": '[dependencies]\ntokio = { version = "1", features = ["rt"] }\n',
            guard.NATIVES_MANIFEST: "version 1\n",
            "README.md": "# xybrid\n",
            ".github/workflows/release-prep.yml": "name: Release\n",
        }, gitlink="a" * 40)

    def git(self, *args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=self.root, text=True,
                                       stderr=subprocess.DEVNULL).strip()

    def commit(self, message: str, files: dict[str, str | bytes] | None = None,
               gitlink: str | None = None) -> str:
        for name, content in (files or {}).items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content)
            self.git("add", "--", name)
        if gitlink:
            self.git("update-index", "--add", "--cacheinfo", f"160000,{gitlink},{LLAMA}")
        self.git("commit", "--quiet", "-m", message)
        return self.git("rev-parse", "HEAD")


    def test_native_changes_and_gitlinks_affect_digest_and_diff(self):
        before = self.git("rev-parse", "HEAD")
        after = self.commit("native changes", {
            CORE_SRC: "pub fn run() { fixed() }\n",
            CARGO_TOML: cargo_toml("0.2.0"),
        }, gitlink="b" * 40)
        self.assertNotEqual(guard.digest(before, self.root), guard.digest(after, self.root))
        self.assertEqual(guard.changed_inputs(before, after, self.root),
                         [CARGO_TOML, CORE_SRC, LLAMA])

    def test_digest_ignores_docs_checksums_and_uncommitted_files(self):
        before = guard.digest("HEAD", self.root)
        self.commit("update docs and release checksum", {
            "README.md": "# New docs\n",
            "Package.swift": "let xybridFFIChecksum = \"new checksum\"\n",
            "crates/xybrid-core/tests/smoke.rs": "#[test]\nfn more() {}\n",
        })
        (self.root / CORE_SRC).write_text("dirty worktree")
        self.assertEqual(before, guard.digest("HEAD", self.root))
        self.assertEqual([], guard.changed_inputs("HEAD^", "HEAD", self.root))

    def test_digest_works_on_shallow_checkout_without_gitlinks_materialized(self):
        self.commit("native changes", {CORE_SRC: "new code"}, gitlink="b" * 40)
        with tempfile.TemporaryDirectory() as directory:
            clone = Path(directory) / "clone"
            self.git("clone", "--quiet", "--depth", "1", self.root.as_uri(), str(clone))
            self.assertEqual(guard.digest("HEAD", self.root), guard.digest("HEAD", clone))

    def test_mode_and_renames_change_the_digest(self):
        before = guard.digest("HEAD", self.root)
        self.git("update-index", "--chmod=+x", CORE_SRC)
        self.git("commit", "--quiet", "-m", "mode change")
        after = guard.digest("HEAD", self.root)
        self.assertNotEqual(before, after)
        moved = CORE_SRC.replace("lib.rs", "renamed.rs")
        self.git("mv", CORE_SRC, moved)
        self.git("commit", "--quiet", "-m", "rename")
        self.assertNotEqual(after, guard.digest("HEAD", self.root))
        self.assertEqual(guard.changed_inputs("HEAD^", "HEAD", self.root), [CORE_SRC, moved])


if __name__ == "__main__":
    unittest.main()

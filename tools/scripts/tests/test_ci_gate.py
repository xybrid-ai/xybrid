"""Regression tests for the CI path registry and the required CI Success gate."""

import contextlib
import io
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gen_workflow_index
import llamacpp_update
from ci_gate import (
    ADVISORY_JOBS,
    ALWAYS_JOBS,
    BAZEL_PATHS,
    LANE_PATHS,
    OPTIONAL_JOBS,
    OWN_NIGHTLY_LANES,
    PATH_FILTERS,
    PIPELINE_PATHS,
    SUB_LANES,
    any_selected,
    bazel,
    check_jobs,
    classify,
    dispatch,
    glob_regex,
    nightly,
    path_selected,
    queue_strategy,
    queued_pr,
    release_guard,
)

REPO = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO / ".github" / "workflows"


def pr_files(*paths: str) -> list:
    return [[{"filename": path} for path in paths]]


def push_paths(workflow: str) -> list:
    """The `paths:` list under a workflow's `on.push`, in order."""
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    block = re.search(r"^  push:\n((?:    .*\n|\s*#.*\n)*)", text, re.M)
    if block is None:
        raise AssertionError(f"{workflow} has no push trigger")
    listed = re.search(r"^    paths:\n((?:      .*\n)*)", block[1], re.M)
    if listed is None:
        raise AssertionError(f"{workflow}'s push trigger has no paths")
    return re.findall(r"""^      - ["']([^"']+)["']$""", listed[1], re.M)


def workflow_call_secrets(workflow: str) -> set:
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    block = re.search(r"^  workflow_call:\n((?:    .*\n|\s*#.*\n)*)", text, re.M)
    if block is None:
        return set()
    secrets = re.search(r"^    secrets:\n((?:      .*\n|\s*#.*\n)*)", block[1], re.M)
    return set(re.findall(r"^      ([A-Z][A-Z0-9_]*):", secrets[1], re.M)) if secrets else set()


def job_text(workflow: str, job: str) -> str:
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    match = re.search(rf"^  {re.escape(job)}:\n((?:    .*\n|\s*#.*\n|\n)*)", text, re.M)
    if match is None:
        raise AssertionError(f"{workflow} has no job {job}")
    return match[1]


def ci_jobs() -> dict:
    return gen_workflow_index.read_jobs(WORKFLOWS / "ci.yml")


def job_check_names(job) -> set:
    """The check runs a job reports; one calling a lane file reports
    `<caller> / <job>` for each job of the callee."""
    if job.uses and job.uses.startswith("./.github/workflows/"):
        callee = job.uses.rsplit("/", 1)[1]
        return {f"{job.check_name} / {name}" for name in check_names(callee)}
    return {job.check_name}


def check_names(workflow: str) -> set:
    names = set()
    for job in gen_workflow_index.read_jobs(WORKFLOWS / workflow).values():
        names |= job_check_names(job)
    return names


class GlobTests(unittest.TestCase):
    """GitHub's `paths:` filter semantics, which the lane rows are written in."""

    def test_star_stays_in_a_directory_and_double_star_crosses(self):
        cases = {
            ("*.rs", "lib.rs"): True,
            ("*.rs", "src/lib.rs"): False,
            ("crates/*/Cargo.toml", "crates/xybrid-core/Cargo.toml"): True,
            ("crates/*/Cargo.toml", "crates/a/b/Cargo.toml"): False,
            ("crates/**", "crates/xybrid-core/src/lib.rs"): True,
            ("**.md", "README.md"): True,
            ("**.md", "crates/llama-cpp-sys/README.md"): True,
            ("**/BUILD.bazel", "BUILD.bazel"): True,
            ("**/BUILD.bazel", "crates/xybrid-core/BUILD.bazel"): True,
            ("**/BUILD.bazel", "crates/xybrid-core/BUILD.bazel.bak"): False,
            (".cargo/**", ".cargo/config.toml"): True,
            ("Cargo.lock", "crates/x/Cargo.lock"): False,
        }
        for (pattern, path), expected in cases.items():
            with self.subTest(pattern=pattern, path=path):
                self.assertEqual(bool(glob_regex(pattern).fullmatch(path)), expected)

    def test_a_directory_glob_does_not_match_a_submodule_gitlink(self):
        # A submodule bump changes one path, the gitlink itself.
        self.assertFalse(path_selected(["vendor/llama-cpp/**"], "vendor/llama-cpp"))
        self.assertTrue(path_selected(["vendor/llama-cpp"], "vendor/llama-cpp"))
        self.assertFalse(path_selected(["vendor/llama-cpp"], "vendor/llama-cpp-extra"))

    def test_the_last_matching_pattern_decides(self):
        patterns = ["crates/**", "!**.md", "crates/keep/**"]
        self.assertTrue(path_selected(patterns, "crates/a/lib.rs"))
        self.assertFalse(path_selected(patterns, "crates/a/README.md"))
        self.assertTrue(path_selected(patterns, "crates/keep/README.md"))
        self.assertFalse(path_selected(patterns, "docs/a.rs"))
        self.assertFalse(path_selected(["!**.md"], "a.rs"))

    def test_glob_characters_with_easily_misread_meanings_are_refused(self):
        for pattern in ("a?.rs", "a+.rs", "[ab].rs"):
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                glob_regex(pattern)

    def test_every_registry_pattern_compiles(self):
        for lane, patterns in {**LANE_PATHS, "pipeline": PIPELINE_PATHS}.items():
            for pattern in patterns:
                with self.subTest(lane=lane, pattern=pattern):
                    glob_regex(pattern.removeprefix("!"))


class ChangeSelectionTests(unittest.TestCase):
    def test_docs_only_changes_skip_the_matrix(self):
        outputs = classify("pull_request", pr_files(
            "README.md", "docs/guide.json", "examples/hello.rs",
            ".github/ISSUE_TEMPLATE/bug.yml", "LICENSE", "tools/scripts/README.md",
        ))
        self.assertTrue(all(value == "false" for value in outputs.values()), outputs)

    def test_mixed_code_and_changelog_requires_full_ci(self):
        outputs = classify("pull_request", pr_files("CHANGELOG.md", "vendor/llama-cpp"))
        self.assertEqual(outputs["full_ci"], "true")

    def test_pagination_includes_later_code_changes(self):
        outputs = classify("pull_request", pr_files("README.md") + pr_files("Cargo.toml"))
        self.assertEqual(outputs["full_ci"], "true")

    def test_renaming_code_to_docs_requires_full_ci_and_its_lanes(self):
        outputs = classify("pull_request", [[{
            "filename": "docs/old-wrapper.md", "previous_filename": "crates/llama-cpp-sys/wrapper.cpp",
        }]])
        self.assertEqual(outputs["full_ci"], "true")
        self.assertEqual(outputs["llamacpp"], "true")

    def test_push_uses_the_same_docs_rule(self):
        self.assertEqual(classify("push", {"files": pr_files("README.md")[0]})["full_ci"], "false")
        self.assertEqual(classify("push", {"files": pr_files("Cargo.lock")[0]})["full_ci"], "true")

    def test_a_merge_group_is_read_like_a_push(self):
        # The group's diff against its parent (master, or the group queued
        # ahead), the comparison a push to master gets.
        for paths, full in ((("README.md",), "false"), (("README.md", "Cargo.lock"), "true")):
            with self.subTest(paths=paths):
                payload = {"files": pr_files(*paths)[0]}
                self.assertEqual(classify("merge_group", payload), classify("push", payload))
                self.assertEqual(classify("merge_group", payload)["full_ci"], full)
        capped = {"files": pr_files(*(["README.md"] * 300))[0]}
        self.assertTrue(all(value == "true" for value in classify("merge_group", capped).values()))
        with self.assertRaises(ValueError):
            classify("merge_group", pr_files("Cargo.lock"))

    def test_js_release_surfaces_run_full_ci(self):
        for path in (
            "bindings/web/scripts/check-pack.mjs", "bindings/web/package.json",
            "bindings/observability-js/src/version.ts",
        ):
            with self.subTest(path=path):
                self.assertEqual(classify("pull_request", pr_files(path))["full_ci"], "true")

    def test_the_web_job_runs_on_its_package_and_runtime_graph(self):
        for path in (
            "bindings/web/src/index.ts", "bindings/web/package.json",
            "bindings/web/runtime/bridge.cpp",
            # Packed next to it as @xybrid/observability.
            "bindings/observability-js/src/version.ts",
            # //bindings/web/runtime:runtime links xybrid-llama over the wrapper
            # and the pinned llama.cpp.
            "crates/xybrid-llama/src/lib.rs", "crates/llama-cpp-sys/wrapper.cpp",
            "crates/llama-cpp-sys/NOTICE", "vendor/llama-cpp",
            "tools/scripts/llama_browser_version.py", ".github/llamacpp-version.json",
            # Toolchains, patches and the crates Bazel resolves.
            "MODULE.bazel", "BUILD.bazel", ".bazelrc", ".bazelversion", "emsdk.patch",
            "rules_rust.patch", "bazel/cargo_version.bzl", "Cargo.toml", "Cargo.lock",
            "crates/xybrid-core/Cargo.toml", "NOTICE",
            # The root package globs these submodules, and the Kotlin package
            # holds a registered toolchain: Bazel loads both for any build.
            "vendor/whisper-cpp", "vendor/transcribe-cpp", "bindings/kotlin/BUILD.bazel",
            "bindings/kotlin/src/main/kotlin/BUILD.bazel",
            # test/metadata.test.ts reads it.
            "integration-tests/fixtures/models/mnist/model_metadata.json",
        ):
            with self.subTest(path=path):
                self.assertEqual(classify("pull_request", pr_files(path))["web"], "true")
        for path in (
            "crates/xybrid-core/src/lib.rs", "crates/xybrid-sdk/src/model.rs",
            "crates/xybrid-bolt/src/lib.rs", "crates/xybrid-cli/src/main.rs",
            "bindings/kotlin/build.gradle.kts", "bindings/flutter/lib/xybrid.dart",
            "bindings/react-native/src/index.ts", "integration-tests/tests/decision_conformance.rs",
            "tools/scripts/version-sync.sh", "vendor/ort-ios/README.txt",
            "integration-tests/fixtures/models/mnist/README.txt",
            ".github/workflows/build-apple.yml",
        ):
            with self.subTest(path=path):
                outputs = classify("pull_request", pr_files(path))
                self.assertEqual((outputs["full_ci"], outputs["web"]), ("true", "false"))
        # A docs-only change skips it whatever the path.
        self.assertEqual(classify("pull_request", pr_files("bindings/web/README.md", "README.md"))["web"], "false")

    def test_the_observability_job_runs_on_both_packages_and_the_sdk_it_compiles(self):
        for path in (
            "crates/xybrid-observability/src/exporter.rs",
            # The fixtures the Rust and JS suites both read.
            "crates/xybrid-observability/contract/catalog.json",
            "bindings/observability-js/src/version.ts", "bindings/observability-js/package.json",
            # The SDK lib test with `test-util`, over core and the macros.
            "crates/xybrid-sdk/src/observability.rs", "crates/xybrid-core/src/tracing.rs",
            "macros/src/lib.rs", "Cargo.toml", "Cargo.lock", "crates/xybrid-bolt/Cargo.toml",
            ".cargo/config.toml", "NOTICE",
        ):
            with self.subTest(path=path):
                self.assertEqual(classify("pull_request", pr_files(path))["observability"], "true")
        for path in (
            "crates/xybrid-bolt/src/lib.rs", "crates/xybrid-ffi-facade/src/lib.rs",
            "crates/xybrid-cli/src/main.rs", "crates/llama-cpp-sys/wrapper.cpp", "vendor/llama-cpp",
            "bindings/web/src/index.ts", "bindings/kotlin/build.gradle.kts",
            "integration-tests/tests/decision_conformance.rs",
            # The bindings' lanes run the shared scenario, not this job.
            "tools/scripts/observability_capture/check_capture.py",
            ".github/workflows/build-apple.yml",
        ):
            with self.subTest(path=path):
                outputs = classify("pull_request", pr_files(path))
                self.assertEqual((outputs["full_ci"], outputs["observability"]), ("true", "false"))
        # A docs-only change skips it whatever the path, the contract included.
        outputs = classify("pull_request", pr_files(
            "crates/xybrid-observability/README.md", "crates/xybrid-observability/CONTRACT.md",
            "bindings/observability-js/README.md",
        ))
        self.assertEqual((outputs["full_ci"], outputs["observability"]), ("false", "false"))

    CARGO_JOBS = {
        "fmt", "clippy", "check-platform-macos", "check-platform-desktop", "check-vision-platforms",
        "check-llamacpp-vulkan", "clippy-llm", "test-llm",
    }

    def test_the_cargo_jobs_run_on_the_cargo_workspace(self):
        for path in (
            "crates/xybrid-core/src/lib.rs", "crates/xybrid-bolt/src/lib.rs", "crates/zzz-sys/build.rs",
            "macros/src/lib.rs", "xtask/src/main.rs",
            "integration-tests/tests/decision_conformance.rs",
            # Fixtures the crates' own tests read.
            "integration-tests/fixtures/choice/specs/cua-s1-forms.json",
            "bindings/web/test/fixtures/rust-metadata-gguf.json",
            # The three members outside crates/.
            "bindings/flutter/rust/src/lib.rs", "bindings/godot/rust/src/lib.rs",
            "bindings/web/runtime/src/lib.rs", "bindings/godot/rust/Cargo.toml",
            # Sources the sys crates build.
            "vendor/llama-cpp", "vendor/whisper-cpp", "vendor/transcribe-cpp",
            "Cargo.toml", "Cargo.lock", ".cargo/config.toml",
            # rustfmt and clippy read the config nearest each member, so a
            # directory above one counts too.
            "rustfmt.toml", ".rustfmt.toml", "clippy.toml", ".clippy.toml", "bindings/rustfmt.toml",
            "bindings/flutter/.rustfmt.toml", "bindings/godot/rustfmt.toml", "bindings/web/clippy.toml",
        ):
            with self.subTest(path=path):
                outputs = classify("pull_request", pr_files(path))
                self.assertEqual((outputs["rust"], outputs["rust_tests"]), ("true", "true"))

    def test_the_vulkan_check_runs_on_the_sdk_installer_it_uses(self):
        action = (REPO / ".github/actions/setup-vulkan-sdk/action.yml").read_text(encoding="utf-8")
        self.assertIn("tools/scripts/install-vulkan-sdk-linux.sh", action)
        self.assertIn("./.github/actions/setup-vulkan-sdk", job_text("ci.yml", "check-llamacpp-vulkan"))
        self.assertEqual(OPTIONAL_JOBS["check-llamacpp-vulkan"], "rust")
        outputs = classify("pull_request", pr_files("tools/scripts/install-vulkan-sdk-linux.sh"))
        self.assertEqual((outputs["rust"], outputs["rust_tests"]), ("true", "false"))

    def test_the_bazel_llama_definition_runs_every_lane_that_builds_it(self):
        # //bazel:llama.bzl and @llama_native_build pick the AAR's llama.cpp
        # build and its single ggml; the zzz proof lanes link the engine beside it.
        for path in ("bazel/llama.bzl", "bazel/native_build.bzl"):
            with self.subTest(path=path):
                self.assertTrue(any_selected(LANE_PATHS["android"], [path]))
                self.assertTrue(any_selected(LANE_PATHS["apple"], [path]))
                for workflow in ("test-zzz-android.yml", "test-zzz-apple.yml"):
                    self.assertIn(path, push_paths(workflow))

    def test_the_native_dependency_check_runs_where_its_jobs_probe(self):
        for job in ("check-llamacpp-vulkan", "check-platform-macos"):
            # An active step, not a comment, a step name or an echo.
            self.assertRegex(job_text("ci.yml", job),
                             r"(?m)^[ \t]*run: python3 tools/scripts/native_build_drift\.py(?:[ \t].*)?$")
            self.assertEqual(OPTIONAL_JOBS[job], "rust")
        for path in ("tools/scripts/native_build.py", "tools/scripts/native_build_drift.py",
                     "crates/llama-cpp-sys/native-build.json", "vendor/llama-cpp"):
            with self.subTest(path=path):
                outputs = classify("pull_request", pr_files(path))
                self.assertEqual(outputs["rust"], "true")

    def test_changes_outside_the_workspace_skip_the_cargo_jobs(self):
        for path in (
            "bindings/flutter/lib/xybrid.dart", "bindings/flutter/pubspec.yaml",
            "bindings/kotlin/build.gradle.kts", "bindings/react-native/package.json",
            "bindings/web/package.json", "bindings/web/test/fixtures/hf-tree-smollm2-gguf.json",
            "tools/scripts/version-sync.sh", "tools/conformance/decision/oracle.py",
            ".github/workflows/build-apple.yml", "MODULE.bazel", "bazel/ggml/android.bzl",
            "Package.swift", "justfile", "bindings/kotlin/clippy.toml", "tools/rustfmt.toml",
            "bindings/godot/addons/xybrid/xybrid.gdextension", "tools/scripts/build-godot.sh",
        ):
            with self.subTest(path=path):
                outputs = classify("pull_request", pr_files(path))
                self.assertEqual(
                    (outputs["full_ci"], outputs["rust"], outputs["rust_tests"]), ("true", "false", "false")
                )

    def test_binding_sources_run_the_workspace_tests_alone(self):
        # xybrid-ffi-facade's every_name_a_binding_registers_is_accepted reads
        # every cs, java, kt, py, rs, swift and ts file under bindings/.
        facade = (REPO / "crates/xybrid-ffi-facade/src/lib.rs").read_text(encoding="utf-8")
        self.assertIn('const SOURCES: [&str; 7] = ["cs", "java", "kt", "py", "rs", "swift", "ts"];', facade)
        self.assertIn('repo.join("bindings")', facade)
        for path in (
            "bindings/unity/Runtime/Api/Xybrid.cs", "bindings/kotlin/src/main/java/ai/xybrid/Native.java",
            "bindings/kotlin/src/main/kotlin/ai/xybrid/Xybrid.kt", "bindings/python/xybrid/__init__.py",
            "bindings/apple/Sources/Xybrid/Xybrid.swift", "bindings/react-native/src/index.ts",
        ):
            with self.subTest(path=path):
                outputs = classify("pull_request", pr_files(path))
                self.assertEqual((outputs["rust"], outputs["rust_tests"]), ("false", "true"))

    def test_each_cargo_job_is_gated_on_its_flag(self):
        self.assertEqual({job for job, flag in OPTIONAL_JOBS.items() if flag == "rust"}, self.CARGO_JOBS)
        self.assertEqual({job for job, flag in OPTIONAL_JOBS.items() if flag == "rust_tests"}, {"test"})
        # Each of them runs cargo and nothing a path outside the workspace feeds.
        for job in self.CARGO_JOBS | {"test"}:
            with self.subTest(job=job):
                self.assertIn("cargo ", job_text("ci.yml", job))

    def test_only_the_staging_script_runs_the_onnx_runtime_legs(self):
        self.assertEqual(
            classify("pull_request", pr_files("tools/scripts/stage_unity_desktop_ort.py"))["ort_staging"], "true"
        )
        for path in ("tools/scripts/tests/test_stage_unity_desktop_ort.py", "tools/scripts/gen_python_bolt.py"):
            with self.subTest(path=path):
                self.assertEqual(classify("pull_request", pr_files(path))["ort_staging"], "false")

    def test_bolt_and_facade_sources_run_every_generated_binding_gate(self):
        # Each committed binding is generated from the bolt crate (exports and
        # doc comments) over facade types, so a source edit must run its drift
        # check, and the Unity Api layer must recompile on top of it.
        for path in (
            "crates/xybrid-bolt/src/lib.rs", "crates/xybrid-bolt/Cargo.toml",
            "crates/xybrid-ffi-facade/src/lib.rs",
            "crates/xybrid-ffi-facade/src/observability_operations.rs",
        ):
            outputs = classify("pull_request", pr_files(path))
            for flag in ("bindings_drift", "python_sdk"):
                with self.subTest(path=path, flag=flag):
                    self.assertEqual(outputs[flag], "true")
        for path in ("crates/xybrid-sdk/src/lib.rs", "bindings/unity/Tests/Editor/ObservationTests.cs"):
            with self.subTest(path=path):
                self.assertEqual(classify("pull_request", pr_files(path))["bindings_drift"], "false")

    def test_observability_scenario_inputs_run_the_python_suite(self):
        # The Python suite runs the shared scenario end to end over the
        # harness, the SDK and the observability crate.
        for path in (
            "tools/scripts/observability_capture/check_capture.py",
            "crates/xybrid-observability/src/exporter.rs",
            "crates/xybrid-sdk/src/observability.rs",
            "bindings/python/tests/observability_scenario.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(classify("pull_request", pr_files(path))["python_sdk"], "true")

    def test_each_generator_and_its_outputs_run_the_drift_job(self):
        for path in (
            "bindings/unity/Runtime/Bolt/XybridError.cs",
            "bindings/unity/Runtime/Api/Observation.cs",
            "tools/scripts/gen_unity_bolt_csharp.py",
            "tools/unity-bolt-compile-check/UnityBoltCompileCheck.csproj",
            "tools/scripts/gen_kotlin_bolt.py",
            "bindings/kotlin/bazel/jni/jni_glue.c",
            "bindings/apple/scripts/gen-bolt-bindings.sh",
            "bindings/apple/include/xybrid-bolt.h",
        ):
            with self.subTest(path=path):
                self.assertEqual(classify("pull_request", pr_files(path))["bindings_drift"], "true")

    def test_the_pipeline_and_its_registry_run_every_job_and_lane(self):
        for path in (
            ".github/workflows/ci.yml", "tools/scripts/ci_gate.py",
            ".github/actions/setup-rust/action.yml", ".github/actions/new-action/action.yml",
            # The checkout and toolchain config: where the submodules jobs
            # fetch come from, how each file is written, and which rustc
            # cargo runs.
            ".gitmodules", ".gitattributes", "integration-tests/fixtures/decision/.gitattributes",
            "rust-toolchain", "rust-toolchain.toml",
        ):
            with self.subTest(path=path):
                outputs = classify("pull_request", pr_files(path))
                self.assertTrue(all(value == "true" for value in outputs.values()), outputs)
        # A README beside an action is still documentation.
        self.assertTrue(all(
            value == "false" for value in classify("pull_request", pr_files(".github/actions/README.md")).values()
        ))

    def test_empty_or_capped_results_run_every_gate(self):
        for event, payload in (
            ("pull_request", []), ("push", {"files": []}),
            ("pull_request", pr_files(*(["README.md"] * 3000))),
            ("push", {"files": pr_files(*(["README.md"] * 300))[0]}),
        ):
            with self.subTest(event=event, count=len(str(payload))):
                self.assertTrue(all(value == "true" for value in classify(event, payload).values()))

    def test_invalid_api_response_fails(self):
        for payload in ([{}], [[{}]], [[{"filename": ""}]], {"message": "API failed"}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                classify("pull_request", payload)


class LaneTests(unittest.TestCase):
    """Each row reproduces the `paths:` filter of the workflow it replaced."""

    BACKEND = {"candle", "whispercpp", "transcribecpp", "policy_routing", "llamacpp"}
    SDK = {"android", "apple", "flutter", "react_native", "unity_editor"}
    CONFORMANCE = {"choice", "choice_gguf", "decision"}

    def lanes(self, *paths: str, among: set = BACKEND) -> set:
        outputs = classify("pull_request", pr_files(*paths))
        return {lane for lane in among if outputs[lane] == "true"}

    def test_every_lane_is_a_backend_sdk_or_conformance_lane(self):
        self.assertEqual(set(LANE_PATHS), self.BACKEND | self.SDK | self.CONFORMANCE)

    def test_the_choice_lane_and_its_gguf_job_run_on_their_inputs(self):
        cases = {
            "integration-tests/fixtures/choice/provenance.json": {"choice", "choice_gguf"},
            "integration-tests/fixtures/models/models.json": {"choice", "choice_gguf"},
            "tools/conformance/convert_gguf.sh": {"choice", "choice_gguf"},
            "tools/scripts/check_choice_provenance.py": {"choice", "choice_gguf"},
            "vendor/llama-cpp": {"choice", "choice_gguf"},
            ".github/workflows/test-choice-conformance.yml": {"choice", "choice_gguf"},
            # The GGUF job also scores labels: the natives, the readout and the
            # backend's scorer decide its numbers.
            "crates/llama-cpp-sys/wrapper.cpp": {"choice", "choice_gguf"},
            "crates/xybrid-llama/src/scoring.rs": {"choice", "choice_gguf"},
            "crates/xybrid-core/src/runtime_adapter/llm.rs": {"choice", "choice_gguf"},
            "crates/xybrid-core/src/runtime_adapter/llama_cpp/scoring.rs": {"choice", "choice_gguf"},
            "crates/xybrid-core/src/execution/choice/math.rs": {"choice", "choice_gguf"},
            # The decision tooling is no input of the GGUF job.
            "tools/conformance/decision/check.py": {"choice"},
            "crates/xybrid-core/src/lib.rs": {"choice"},
            "integration-tests/fixtures/models/cua-s1-forms/model_metadata.json": {"choice"},
            "integration-tests/fixtures/choice/README.md": set(),
            "crates/xybrid-bolt/src/lib.rs": set(),
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path, among=self.CONFORMANCE - {"decision"}), expected)

    def test_the_decision_lane_runs_on_what_its_suite_reads_and_compiles(self):
        selected = (
            "integration-tests/fixtures/decision/oracle.json",
            "integration-tests/fixtures/models/models.json",
            "integration-tests/fixtures/models/d1-2b-q4km/model_metadata.json",
            "integration-tests/download.sh",
            "integration-tests/build.rs",
            "integration-tests/src/fixtures.rs",
            "integration-tests/tests/decision_conformance.rs",
            "tools/conformance/decision/oracle.py",
            "vendor/llama-cpp",
            # Its checkout fetches every submodule: a gitlink it cannot fetch
            # fails the job.
            "vendor/whisper-cpp",
            "vendor/transcribe-cpp",
            # The generated manifest's merge is the commit a llama.cpp release
            # is cut from: its push must run the lane the release waits on.
            "crates/llama-cpp-sys/natives-manifest.txt",
            "crates/xybrid-llama/src/lib.rs",
            "crates/xybrid-core/src/execution/decision.rs",
            "crates/xybrid-sdk/src/model.rs",
            "crates/xybrid-cli/tests/decision_cli_test.rs",
            "crates/xybrid-observability/src/lib.rs",
            "macros/src/lib.rs",
            "Cargo.lock",
            # The suite builds with --locked, and the lockfile covers every
            # member: an edit to any manifest can leave it stale.
            "Cargo.toml",
            "integration-tests/Cargo.toml",
            "xtask/Cargo.toml",
            "crates/xybrid-bolt/Cargo.toml",
            "bindings/flutter/rust/Cargo.toml",
            ".github/workflows/test-decision-conformance.yml",
        )
        skipped = (
            # Bindings, other backends' suites and the choice tooling build
            # nothing the suite links.
            "bindings/flutter/lib/xybrid.dart",
            "bindings/kotlin/build.gradle.kts",
            "crates/xybrid-bolt/src/lib.rs",
            "crates/xybrid-ffi-facade/src/lib.rs",
            "crates/whisper-cpp-sys/build.rs",
            "integration-tests/tests/transcribecpp_batch.rs",
            "integration-tests/fixtures/choice/provenance.json",
            "tools/conformance/convert_gguf.sh",
            "tools/scripts/version-sync.sh",
            ".github/workflows/build-apple.yml",
            "tools/conformance/decision/README.md",
        )
        for path in selected:
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path, among={"decision"}), {"decision"})
        for path in skipped:
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path, among={"decision"}), set())

    def test_the_gguf_row_only_narrows_the_choice_lane(self):
        for pattern in LANE_PATHS["choice_gguf"]:
            if pattern.startswith("!"):
                continue
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, LANE_PATHS["choice"])
        self.assertEqual(SUB_LANES, {"choice_gguf": "choice"})

    def test_each_lane_runs_on_its_own_inputs(self):
        cases = {
            "crates/xybrid-core/src/runtime_adapter/candle/whisper.rs": {"candle", "policy_routing"},
            "crates/xybrid-sdk/Cargo.toml": {"candle", "policy_routing", "transcribecpp"},
            "crates/transcribe-cpp-sys/build.rs": {"transcribecpp"},
            "vendor/transcribe-cpp": {"transcribecpp"},
            "integration-tests/tests/transcribecpp_batch.rs": {"candle", "policy_routing", "transcribecpp"},
            # The whisper.cpp lane reads one suite of integration-tests, not the crate.
            "integration-tests/tests/whispercpp_integration.rs": {"candle", "whispercpp", "policy_routing"},
            "integration-tests/src/fixtures.rs": {"candle", "whispercpp", "policy_routing", "transcribecpp"},
            "integration-tests/fixtures/input/jfk.wav": {"candle", "whispercpp", "policy_routing", "transcribecpp"},
            "integration-tests/fixtures/input/mls-fr-1-8s.wav": {"candle", "whispercpp", "policy_routing"},
            "integration-tests/tests/tts_integration.rs": {"candle", "policy_routing"},
            "crates/whisper-cpp-sys/build.rs": {"whispercpp"},
            "vendor/whisper-cpp": {"whispercpp"},
            "crates/xybrid-core/src/runtime_adapter/whisper_cpp/mod.rs": {"whispercpp", "policy_routing"},
            "crates/xybrid-cli/src/main.rs": {"policy_routing"},
            ".cargo/config.toml": {"policy_routing"},
            "Cargo.toml": {"policy_routing"},
            "Cargo.lock": {"candle", "whispercpp", "policy_routing", "transcribecpp"},
            "integration-tests/tests/llamacpp_release.rs": {"candle", "policy_routing", "llamacpp"},
            "crates/llama-cpp-sys/build.rs": {"whispercpp", "policy_routing", "llamacpp", "transcribecpp"},
            # whisper.cpp builds against xybrid-llama's ggml.
            "crates/xybrid-llama/src/lib.rs": {"whispercpp", "policy_routing", "llamacpp"},
            ".github/llamacpp-version.json": {"llamacpp"},
            "tools/scripts/llamacpp_update.py": {"llamacpp"},
            "crates/xybrid-core/src/runtime_adapter/streaming_postprocess.rs": {"policy_routing", "llamacpp"},
            "crates/xybrid-core/src/runtime_adapter/grammar.rs": {"policy_routing", "llamacpp"},
            "crates/xybrid-observability/src/lib.rs": set(),
            "bindings/kotlin/build.gradle.kts": set(),
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), expected)

    def test_markdown_skips_the_lanes_that_excluded_it(self):
        self.assertEqual(self.lanes("crates/xybrid-core/src/audio/README.md"), set())
        self.assertEqual(self.lanes("integration-tests/README.md"), set())
        # The llama.cpp lane never excluded Markdown.
        self.assertEqual(self.lanes("crates/llama-cpp-sys/README.md"), {"llamacpp"})

    def test_a_llama_cpp_submodule_bump_runs_every_llama_lane(self):
        # Policy routing listed `vendor/llama-cpp/**`, which no submodule bump matches.
        self.assertEqual(self.lanes("vendor/llama-cpp"), {"whispercpp", "policy_routing", "llamacpp", "transcribecpp"})

    def test_the_natives_manifest_push_runs_every_check_the_llama_cpp_release_waits_on(self):
        # build-natives.yml's manifest PR is the last merge before a llama.cpp
        # release: release_plan() then requires each polled check to have
        # succeeded on that HEAD, so the push must select every polled lane.
        outputs = classify("push", {"files": [{"filename": "crates/llama-cpp-sys/natives-manifest.txt"}]})
        polled = [
            job for job in ci_jobs().values()
            if job_check_names(job) & llamacpp_update.REQUIRED_CHECKS
        ]
        self.assertGreaterEqual(len(polled), 5)
        for job in polled:
            with self.subTest(job=job.id):
                flag = OPTIONAL_JOBS.get(job.id, "full_ci")
                self.assertEqual(outputs[flag], "true")

    def test_sdk_lanes_run_on_their_bindings_and_sources(self):
        cases = {
            "bindings/kotlin/src/main/kotlin/ai/xybrid/Xybrid.kt": {"android", "react_native"},
            "bindings/apple/Sources/Xybrid/Xybrid.swift": {"apple", "react_native"},
            "bindings/flutter/lib/xybrid.dart": {"flutter"},
            "bindings/react-native/src/index.ts": {"react_native"},
            "bindings/unity/Runtime/Api/Xybrid.cs": {"unity_editor"},
            "crates/xybrid-bolt/src/lib.rs": {"android", "apple", "react_native", "unity_editor"},
            "crates/xybrid-observability/src/lib.rs": {"android", "apple", "flutter", "unity_editor"},
            "vendor/ort-ios/README.txt": {"apple"},
            "tools/scripts/stage_unity_native.py": {"unity_editor"},
            "tools/scripts/write-buildbuddy-rc.sh": {"android", "apple", "react_native", "unity_editor"},
            "tools/scripts/bazel-remote-fallback.sh": {"apple", "react_native"},
            # React Native's iOS job compares the app's notices with it.
            "crates/llama-cpp-sys/NOTICE": {"android", "apple", "react_native"},
            ".github/workflows/build-android.yml": {"android"},
            # The speech-free AAR gate and the engine contract it reads.
            "tools/scripts/verify_zzz_android.py": {"android"},
            "crates/zzz-sys/zzz_pull.py": {"android", "apple"},
            ".github/workflows/unity-editor.yml": {"unity_editor"},
            "bindings/flutter/README.md": set(),
            # Only verify-react-native-published.yml runs the published-package app.
            "bindings/react-native/consumer-smoke/qualify.ts": set(),
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path, among=self.SDK), expected)

    def test_dispatch_runs_every_job_and_the_named_lanes(self):
        everything = dispatch("")
        self.assertTrue(all(value == "true" for value in everything.values()))
        some = dispatch("candle, whispercpp")
        self.assertEqual({lane for lane in LANE_PATHS if some[lane] == "true"}, {"candle", "whispercpp"})
        self.assertTrue(all(some[key] == "true" for key in ("full_ci", *PATH_FILTERS)))
        choice = dispatch("choice")
        self.assertEqual({lane for lane in LANE_PATHS if choice[lane] == "true"}, {"choice", "choice_gguf"})
        for name in ("candel", "choice_gguf"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                dispatch(name)

    def test_dispatch_on_master_runs_every_lane(self):
        # A skipped lane would put a newer, skipped check run on master's HEAD
        # under the name llamacpp_update.check_problems() requires to succeed.
        # Failing would skip every job instead, which is worse.
        for lanes in ("", "llamacpp", "candel"):
            with self.subTest(lanes=lanes), contextlib.redirect_stderr(io.StringIO()):
                self.assertTrue(all(value == "true" for value in dispatch(lanes, "refs/heads/master").values()))
        self.assertEqual(dispatch("llamacpp", "refs/heads/topic")["whispercpp"], "false")


    def test_the_nightly_runs_every_job_but_the_lanes_with_their_own(self):
        outputs = nightly()
        skipped = {key for key, value in outputs.items() if value == "false"}
        self.assertEqual(skipped, {lane for lane in LANE_PATHS
                                   if lane in OWN_NIGHTLY_LANES or SUB_LANES.get(lane) in OWN_NIGHTLY_LANES})
        self.assertEqual(set(outputs), {"full_ci", *PATH_FILTERS, *LANE_PATHS})
        self.assertTrue(all(value in ("true", "false") for value in outputs.values()))

    def test_own_nightly_lanes_are_the_called_lane_files_with_a_schedule(self):
        # A scheduled lane file left in ci.yml's nightly would rebuild twice
        # (cold: its cache steps skip on the schedule event); one left out
        # without a schedule of its own would never run nightly.
        scheduled = set()
        for job in ci_jobs().values():
            if job.uses:
                callee = gen_workflow_index.parse_workflow(WORKFLOWS / job.uses.rsplit("/", 1)[1])
                if "schedule" in callee.events:
                    scheduled.add(OPTIONAL_JOBS[job.id])
        self.assertEqual(scheduled, set(OWN_NIGHTLY_LANES))
        self.assertLessEqual(set(OWN_NIGHTLY_LANES), set(LANE_PATHS))


class NightlyScheduleTests(unittest.TestCase):
    """ci.yml's scheduled run: selected by ci_gate.py nightly, done before the release plan."""

    @staticmethod
    def daily_minute(workflow: str) -> int:
        text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
        crons = re.findall(r"^\s+- cron: '(\d+) (\d+) \* \* \*'(?:\s+#.*)?$", text, re.M)
        if len(crons) != 1:
            raise AssertionError(f"{workflow} should have exactly one daily cron, found {crons}")
        minute, hour = crons[0]
        return int(hour) * 60 + int(minute)

    def test_the_gate_selects_the_nightly_before_any_diff_lookup(self):
        # A schedule event has no `before` commit and no pull request, so the
        # compare lookup below the dispatch branch would fail.
        step = job_text("ci.yml", "tooling-changes")
        nightly_branch = step.index('if [ "$EVENT_NAME" = "schedule" ]; then\n'
                                    '            python3 tools/scripts/ci_gate.py nightly | tee -a "$GITHUB_OUTPUT"\n'
                                    '            exit 0\n')
        self.assertLess(nightly_branch, step.index("compare/$BEFORE_SHA...$CURRENT_SHA"))

    def test_the_nightly_has_its_own_concurrency_group(self):
        # Under github.ref it would share a group with nothing today, but a
        # push or manual run must never cancel it, nor it them.
        workflow = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        group = re.search(r"^concurrency:\n  group: (.*)$", workflow, re.M)[1]
        self.assertIn("github.event_name == 'schedule' && 'nightly'", group)

    def test_it_finishes_before_the_release_plan_reads_heads_checks(self):
        # check_problems() counts an unfinished check as not passed, so a
        # nightly still running at the release plan delays the release a day.
        nightly = self.daily_minute("ci.yml")
        release_plan = self.daily_minute("llamacpp-update.yml")
        self.assertGreaterEqual(release_plan - nightly, 4 * 60)


class BazelGateTests(unittest.TestCase):
    """bazel.yml's required job: the same registry, its own row."""

    def relevant(self, *paths: str) -> bool:
        return bazel("pull_request", pr_files(*paths))["relevant"] == "true"

    def test_bazel_inputs_run_the_required_job(self):
        for path in (
            "MODULE.bazel", "crates/xybrid-core/src/lib.rs", "bazel/ggml/android.bzl",
            "crates/xybrid-core/BUILD.bazel", "spike/BUILD.bazel", "tools/scripts/ci_gate.py",
            "vendor/llama-cpp", "vendor/whisper-cpp", "vendor/transcribe-cpp",
            "integration-tests/fixtures/models/models.json",
            "xtask/src/main.rs", "bindings/flutter/rust/src/lib.rs", "tools/windows-smoke/Program.cs",
            "bindings/unity/Runtime/Bolt/XybridBolt.cs", "bindings/web/test/fixtures/rust-metadata-gguf.json",
            "bindings/godot/rust/Cargo.toml",
            ".github/actions/free-disk-space/action.yml", ".github/workflows/bazel.yml",
        ):
            with self.subTest(path=path):
                self.assertTrue(self.relevant(path))

    def test_other_changes_skip_it(self):
        for path in (
            "README.md", "crates/xybrid-core/README.md", "docs/content/docs/index.mdx",
            "crates/xybrid-core/docs/guide.mdx", ".github/workflows/ci.yml",
            "bindings/flutter/lib/xybrid.dart", "bindings/apple/Sources/Xybrid/Xybrid.swift",
            "bindings/web/test/fixtures/hf-tree-smollm2-gguf.json",
            # Nothing in Bazel builds the Godot crate; only its manifest counts.
            "bindings/godot/rust/src/lib.rs",
        ):
            with self.subTest(path=path):
                self.assertFalse(self.relevant(path))

    def test_an_uncertain_file_list_runs_it(self):
        self.assertTrue(self.relevant())
        self.assertEqual(bazel("push", {"files": []})["relevant"], "true")

    def test_a_merge_group_reads_its_diff_against_master(self):
        self.assertEqual(bazel("merge_group", {"files": pr_files("crates/xybrid-core/src/lib.rs")[0]})["relevant"], "true")
        self.assertEqual(bazel("merge_group", {"files": pr_files("README.md")[0]})["relevant"], "false")
        self.assertEqual(bazel("merge_group", {"files": []})["relevant"], "true")

    def test_the_master_only_lanes_skip_pull_requests_and_the_merge_queue(self):
        # A queued group holding a macOS runner, or fetching the MSVC payload,
        # would run once per queued PR.
        jobs = gen_workflow_index.read_jobs(WORKFLOWS / "bazel.yml")
        for job in ("bazel-macos-metal", "bazel-windows-msvc"):
            with self.subTest(job=job):
                self.assertEqual(
                    jobs[job].condition, "github.event_name == 'push' || github.event_name == 'workflow_dispatch'"
                )

    def test_the_push_trigger_lists_the_same_paths(self):
        # Pushes to master filter at the trigger; pull requests filter in the
        # `changes` job through this registry. Both must select the same runs.
        self.assertEqual(push_paths("bazel.yml"), BAZEL_PATHS)

    def test_a_failed_gate_runs_bazel_rather_than_passing_it(self):
        # A skipped required check counts as passing, so an erroring gate must
        # not skip the required job.
        jobs = gen_workflow_index.read_jobs(WORKFLOWS / "bazel.yml")
        for job in ("bazel", "bazel-linux-vulkan"):
            with self.subTest(job=job):
                self.assertEqual(
                    jobs[job].condition,
                    "${{ !cancelled() && (needs.changes.result != 'success' || needs.changes.outputs.relevant == 'true') }}",
                )

    def test_the_changes_job_reads_the_registry(self):
        changes = job_text("bazel.yml", "changes")
        self.assertIn('python3 tools/scripts/ci_gate.py bazel "$EVENT_NAME"', changes)
        self.assertIn('compare/$QUEUE_BASE_SHA...$QUEUE_HEAD_SHA', changes)
        self.assertIn("sparse-checkout: tools/scripts/ci_gate.py", changes)
        self.assertIn("shell: bash", changes)


class MergeQueueTests(unittest.TestCase):
    """Both required workflows report in the merge queue, gated on what lands."""

    SHA = "0123456789abcdef0123456789abcdef01234567"

    def test_both_required_workflows_run_on_merge_groups(self):
        for workflow in ("ci.yml", "bazel.yml"):
            with self.subTest(workflow=workflow):
                text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
                self.assertRegex(text, r"\n  merge_group:\n    types: \[checks_requested\]\n")

    def test_ci_compares_a_merge_group_with_its_base(self):
        step = job_text("ci.yml", "tooling-changes")
        self.assertIn(
            "BEFORE_SHA: ${{ github.event_name == 'merge_group' && github.event.merge_group.base_sha "
            "|| github.event.before }}",
            step,
        )
        self.assertIn('compare/$BEFORE_SHA...$CURRENT_SHA', step)

    def test_a_merge_group_never_cancels_another_groups_run(self):
        # The queue ref repeats when a PR is re-queued onto the same base; a
        # group keyed on it lets the old group's re-run cancel the live one.
        expected = {
            "ci.yml": "github.event_name == 'merge_group' && format('queue-{0}', github.event.merge_group.head_sha)",
            "bazel.yml": "github.event_name == 'merge_group' && format('queue-{0}', github.event.merge_group.head_sha)",
        }
        for workflow, key in expected.items():
            with self.subTest(workflow=workflow):
                text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
                group = re.search(r"^concurrency:\n  group: (.*)$", text, re.M)[1]
                self.assertIn(key, group)

    @staticmethod
    def own_step(job, command):
        """The text of the step that runs `command`, from its `- name:` line."""
        end = job.index(command)
        return job[job.rindex("- name:", 0, end):end]

    def test_ci_guards_a_queued_release_pr_before_selecting_jobs(self):
        step = job_text("ci.yml", "tooling-changes")
        guard = step.index("ci_gate.py release-guard")
        self.assertLess(guard, step.index("ci_gate.py changes"))
        self.assertIn("if: github.event_name == 'merge_group'", self.own_step(step, "ci_gate.py release-guard"))

    def test_ci_checks_the_queue_strategy_before_anything_reads_a_group(self):
        job = job_text("ci.yml", "tooling-changes")
        check = job.index("ci_gate.py queue-strategy")
        self.assertLess(check, job.index("ci_gate.py release-guard"))
        self.assertLess(check, job.index("ci_gate.py changes"))
        step = self.own_step(job, "ci_gate.py queue-strategy")
        self.assertIn("if: github.event_name == 'merge_group'", step)
        self.assertIn('gh api --paginate --slurp "repos/$REPOSITORY/rules/branches/$BRANCH?per_page=100"', step)
        self.assertIn("| jq 'add // []'", step, "every page joins into one list of rules")
        self.assertIn("shell: bash", step, "pipefail: a refused strategy must fail the step")

    @staticmethod
    def queue_rule(strategy, ruleset_id=7):
        return {
            "type": "merge_queue",
            "ruleset_source": "xybrid-ai/xybrid",
            "ruleset_id": ruleset_id,
            "parameters": {"grouping_strategy": strategy, "max_entries_to_merge": 5, "merge_method": "SQUASH"},
        }

    def test_a_queue_that_lands_only_passing_groups_is_accepted(self):
        rules = [{"type": "deletion"}, self.queue_rule("ALLGREEN")]
        self.assertIn("ALLGREEN", queue_strategy("master", rules))

    def test_a_queue_that_lands_failed_groups_is_refused(self):
        with self.assertRaisesRegex(ValueError, "ruleset 9.*'HEADGREEN'.*Require all queue entries to pass required checks"):
            queue_strategy("master", [self.queue_rule("ALLGREEN"), self.queue_rule("HEADGREEN", ruleset_id=9)])

    def test_a_queue_whose_strategy_cannot_be_read_is_refused(self):
        # Classic branch protection is unreadable to GITHUB_TOKEN: no rule shows.
        for rules in ([], [{"type": "required_status_checks"}], [{"type": "merge_queue"}]):
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                queue_strategy("master", rules)
        with self.assertRaisesRegex(ValueError, "repository ruleset that targets master"):
            queue_strategy("master", [])
        with self.assertRaises(ValueError):
            queue_strategy("master", {"message": "Not Found"})

    def test_the_queued_pull_request_comes_from_the_group_ref(self):
        self.assertEqual(queued_pr(f"refs/heads/gh-readonly-queue/master/pr-911-{self.SHA}"), 911)
        self.assertEqual(queued_pr(f"gh-readonly-queue/master/pr-7-{self.SHA}"), 7)
        for ref in ("refs/heads/master", f"refs/heads/gh-readonly-queue/master/pr-x-{self.SHA}", "refs/pull/9/merge"):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                queued_pr(ref)

    def test_a_release_pr_must_land_the_tree_release_prep_built(self):
        self.assertIn("is the tree that lands", release_guard("release/v0.24.0", "aaa", "aaa"))
        with self.assertRaisesRegex(ValueError, "Hold the queue.*merge master into release/v0.24.0"):
            release_guard("release/v0.24.0", "aaa", "bbb")

    def test_other_pull_requests_may_land_on_any_tree(self):
        for branch in ("theGlenn/feature", "dependabot/cargo/serde-1.0", "release-notes"):
            with self.subTest(branch=branch):
                self.assertIn("not a release branch", release_guard(branch, "aaa", "bbb"))


class PipelineShapeTests(unittest.TestCase):
    """ci.yml and the registry describe the same jobs."""

    def test_every_job_is_always_on_gated_by_full_ci_or_gated_by_its_flag(self):
        for job in ci_jobs().values():
            if job.id == "ci-success":
                continue
            with self.subTest(job=job.id):
                if job.id in ALWAYS_JOBS:
                    self.assertIsNone(job.condition, "an always-on job has no path gate")
                else:
                    flag = OPTIONAL_JOBS.get(job.id, "full_ci")
                    self.assertEqual(job.condition, f"needs.tooling-changes.outputs.{flag} == 'true'")
                    self.assertIn("tooling-changes", job.needs)

    def test_ci_success_needs_exactly_the_non_advisory_jobs(self):
        jobs = ci_jobs()
        required = jobs["ci-success"].needs
        self.assertEqual(len(required), len(set(required)), "a job is listed twice")
        self.assertEqual(set(required), set(jobs) - {"ci-success"} - ADVISORY_JOBS)
        self.assertLessEqual(ADVISORY_JOBS, set(jobs), "an advisory job no longer exists")
        self.assertLessEqual(set(OPTIONAL_JOBS), set(jobs), "a gated job no longer exists")
        self.assertLessEqual(ALWAYS_JOBS, set(required))

    def test_the_detector_outputs_one_line_per_flag(self):
        workflow = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        for flag in ("full_ci", *PATH_FILTERS, *LANE_PATHS):
            with self.subTest(flag=flag):
                self.assertIn(f"      {flag}: ${{{{ steps.filter.outputs.{flag} }}}}\n", workflow)
        self.assertEqual(set(OPTIONAL_JOBS.values()) - set(PATH_FILTERS) - set(LANE_PATHS), set())

    def test_a_manual_run_on_master_head_counts_as_master(self):
        # Check runs attach to the commit: a branch whose tip is master's HEAD
        # must not narrow the lanes either.
        workflow = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        self.assertRegex(workflow, r'if ! MASTER_SHA="\$\(gh api [^\n]*\)" \\\n\s+\|\| \[ "\$CURRENT_SHA" = "\$MASTER_SHA" \]; then\n\s+REF=refs/heads/master')
        self.assertIn('ci_gate.py dispatch "$LANES" --ref "$REF"', workflow)

    def test_master_push_runs_are_never_cancelled(self):
        # A push selects lanes from its own diff; cancelling it would drop the
        # lanes and the cache saves of the commit before.
        workflow = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        group = re.search(r"^concurrency:\n  group: (.*)$", workflow, re.M)[1]
        self.assertIn("github.event_name == 'push' && github.sha", group)

    def test_repo_checks_run_every_tooling_test_and_the_index(self):
        workflow = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
        start = workflow.index("  repo-checks:\n")
        block = workflow[start:workflow.index("\n  clippy:\n", start)]
        self.assertIn("python3 tools/scripts/gen_workflow_index.py --check", block)
        self.assertIn("bash tools/scripts/version-sync.sh --check", block)
        self.assertIn("python3 -m unittest discover -s tools/scripts/tests -p 'test_*.py'", block)

    def test_each_lane_file_is_called_with_every_secret_it_declares(self):
        for job in ci_jobs().values():
            if not job.uses:
                continue
            callee = job.uses.rsplit("/", 1)[1]
            caller = job_text("ci.yml", job.id)
            for secret in sorted(workflow_call_secrets(callee)):
                with self.subTest(job=job.id, secret=secret):
                    self.assertIn(f"{secret}: ${{{{ secrets.{secret} }}}}", caller)
            self.assertNotIn("secrets: inherit", caller, "pass each secret a lane declares, nothing more")

    def test_lane_files_declare_no_concurrency_group(self):
        # In a called run, github.ref is the caller's: a lane file's group
        # would match its own nightly schedule run on master and cancel the
        # push run whose checks the llama.cpp release reads. ci.yml's group
        # already cancels superseded runs.
        for job in ci_jobs().values():
            if job.uses:
                callee = job.uses.rsplit("/", 1)[1]
                with self.subTest(lane=callee):
                    self.assertEqual(gen_workflow_index.parse_workflow(WORKFLOWS / callee).concurrency, ())

    def test_the_gguf_job_follows_its_own_row(self):
        caller = job_text("ci.yml", "choice-conformance")
        self.assertIn("gguf: ${{ needs.tooling-changes.outputs.choice_gguf }}", caller)
        lane = gen_workflow_index.read_jobs(WORKFLOWS / "test-choice-conformance.yml")
        self.assertEqual(lane["label-token"].condition, "inputs.gguf != 'false'")
        self.assertTrue(lane["label-token"].runs_on.startswith("macos"))

    def test_decision_conformance_runs_on_its_own_row(self):
        self.assertEqual(ci_jobs()["decision-conformance"].condition, "needs.tooling-changes.outputs.decision == 'true'")
        self.assertEqual(OPTIONAL_JOBS["decision-conformance"], "decision")

    def test_the_unity_lane_may_publish_its_check(self):
        caller = job_text("ci.yml", "unity-editor")
        self.assertRegex(caller, r"(?m)^    permissions:\n      contents: read\n      checks: write$")

    def test_each_nightly_alias_names_the_same_job_as_its_prefixed_check(self):
        # A lane file's schedule reports its jobs unprefixed; each alias must be
        # exactly a job of the file ci.yml's caller calls.
        callers = {job.check_name: job for job in ci_jobs().values() if job.uses}
        for nightly, prefixed in llamacpp_update.CHECK_ALIASES.items():
            with self.subTest(check=prefixed):
                caller, _, job = prefixed.partition(" / ")
                self.assertEqual(job, nightly)
                lane = callers[caller].uses.rsplit("/", 1)[1]
                self.assertIn(nightly, check_names(lane))
                self.assertIn("schedule", gen_workflow_index.parse_workflow(WORKFLOWS / lane).events)

    def test_every_job_of_a_scheduled_lane_has_an_alias(self):
        # Without one, a failed push run of that job is never replaced by the
        # nightly's success, and the release stays blocked.
        for job in ci_jobs().values():
            if not job.uses:
                continue
            lane = job.uses.rsplit("/", 1)[1]
            if "schedule" not in gen_workflow_index.parse_workflow(WORKFLOWS / lane).events:
                continue
            for name in check_names(lane):
                with self.subTest(lane=lane, job=name):
                    self.assertEqual(llamacpp_update.CHECK_ALIASES.get(name), f"{job.check_name} / {name}")

    def test_each_inherited_release_check_names_the_gate_that_skips_it(self):
        # A required check a push skipped is inherited from the newest run
        # whose inputs still match HEAD, judged by this gate: a wrong row would
        # let a stale result through or keep the release waiting.
        gated = {}
        for job in ci_jobs().values():
            for name in job_check_names(job) & llamacpp_update.REQUIRED_CHECKS:
                if job.id in OPTIONAL_JOBS:
                    gated[name] = OPTIONAL_JOBS[job.id]
        self.assertIn("Decision conformance / Decision CPU conformance", llamacpp_update.GATED_CHECKS)
        for name, gate in llamacpp_update.GATED_CHECKS.items():
            with self.subTest(check=name):
                self.assertEqual(gate, gated.get(name))

    def test_every_check_the_llama_cpp_release_waits_on_exists(self):
        # A misspelt or renamed job leaves the automation waiting forever.
        names = set()
        for workflow in gen_workflow_index.load(WORKFLOWS):
            if {"push", "pull_request"} <= set(workflow.events):
                names |= check_names(workflow.file)
        self.assertEqual(llamacpp_update.REQUIRED_CHECKS - names, set())


class RequiredGateTests(unittest.TestCase):
    def needs(self, *paths):
        return {
            "tooling-changes": {"result": "success", "outputs": classify("pull_request", pr_files(*paths))},
            "repo-checks": {"result": "success"},
            "fmt": {"result": "success"},
            "clippy": {"result": "success"},
            "tooling-tests": {"result": "skipped"},
        }

    def test_docs_only_accepts_skipped_matrix(self):
        needs = self.needs("README.md")
        needs["clippy"]["result"] = "skipped"
        check_jobs(needs)

    def test_code_accepts_irrelevant_skips(self):
        check_jobs(self.needs("crates/xybrid-core/src/lib.rs"))

    def test_mixed_change_cannot_mask_a_failed_required_check(self):
        for result in ("failure", "cancelled", "skipped"):
            needs = self.needs("CHANGELOG.md", "vendor/llama-cpp")
            needs["clippy"]["result"] = result
            with self.subTest(result=result), self.assertRaises(ValueError):
                check_jobs(needs)

    def test_always_on_jobs_cannot_fail_or_skip_even_on_docs_only_changes(self):
        # Docs-only PRs are where the install pins and agent skills get edited.
        for job in ALWAYS_JOBS - {"tooling-changes"}:
            for result in ("failure", "cancelled", "skipped"):
                needs = self.needs("README.md", "docs/content/docs/quickstart.mdx")
                needs[job] = {"result": result}
                with self.subTest(job=job, result=result), self.assertRaises(ValueError):
                    check_jobs(needs)

    def test_a_gated_job_is_optional_only_when_its_inputs_are_untouched(self):
        needs = self.needs("crates/xybrid-core/src/lib.rs")
        needs["bindings-drift"] = {"result": "skipped"}
        check_jobs(needs)
        for path in ("crates/xybrid-bolt/src/lib.rs", "bindings/unity/Runtime/Bolt/XybridError.cs"):
            needs = self.needs(path)
            needs["bindings-drift"] = {"result": "skipped"}
            with self.subTest(path=path), self.assertRaises(ValueError):
                check_jobs(needs)

    def test_a_required_lane_skip_follows_its_own_flag_not_full_ci(self):
        # The llama.cpp lane runs on a Markdown-only change inside its paths.
        needs = self.needs("crates/llama-cpp-sys/README.md")
        needs["llamacpp-validate"] = {"result": "skipped"}
        with self.assertRaises(ValueError):
            check_jobs(needs)
        needs = self.needs("crates/xybrid-observability/src/lib.rs")
        needs["llamacpp-validate"] = {"result": "skipped"}
        check_jobs(needs)

    def test_the_onnx_runtime_legs_cannot_be_skipped_when_their_script_changes(self):
        with self.assertRaises(ValueError):
            check_jobs(self.needs("tools/scripts/stage_unity_desktop_ort.py"))

    def test_missing_or_failed_detection_cannot_pass(self):
        for detector in ({}, {"result": "failure"}, {"result": "skipped"}, {"result": "success"}):
            with self.subTest(detector=detector), self.assertRaises(ValueError):
                check_jobs({"tooling-changes": detector})


if __name__ == "__main__":
    unittest.main()

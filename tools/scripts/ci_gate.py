#!/usr/bin/env python3
"""Select CI jobs and verify the single required CI Success check.

This file is the path registry: the one place that decides which ci.yml jobs a
change needs. `changes` prints one `key=true|false` line per flag for the
`tooling-changes` job's outputs (`dispatch` and `nightly` for a manual and the
scheduled run); `check` reads `toJSON(needs)` in CI Success and fails unless
every required job passed or was skipped for a recorded reason.

Two kinds of flag:

  * PATH_FILTERS: jobs that build from the workspace. A docs-only change
    (`full_ci` false) skips them whatever its paths.
  * LANE_PATHS: lanes (a backend with real models, ...) that run exactly when
    one of their paths changes, as the per-lane workflows' `paths:` filters
    did, in GitHub's own filter syntax.

A new backend or real-model suite is one ci.yml job gated on its flag
(`if: needs.tooling-changes.outputs.<flag> == 'true'`), one LANE_PATHS row,
its OPTIONAL_JOBS entry, its line in tooling-changes' outputs, and an entry in
CI Success's needs. test_ci_gate.py fails until they agree. BAZEL_PATHS is
bazel.yml's gate, read with `ci_gate.py bazel`.

Merge queue: ci.yml and bazel.yml also run on `merge_group`, the commit
GitHub's merge queue tests before it lands on master. A merge group is read
like a push: its changed files are the comparison of the group's parent
(`merge_group.base_sha`) with its head. The queue stacks one group per queued
pull request, so the parent is master for the first and the group ahead of it
otherwise, and each group selects for its own pull request, as each master
push selects for its own commits. That is sound only while every group must
pass on its own: the queue's ruleset keeps "Require all queue entries to pass
required checks" on ("Only merge non-failing pull requests" in classic branch
protection), or a failed group could land under a later one that never ran its
jobs. `queue-strategy` enforces it, failing every group unless the queue's
ruleset says so. `release-guard` keeps a release PR's tested tree equal to its
release branch's tree, the tree release-prep builds the draft from (that the
draft was built from the branch head is checked before queueing, by
release_draft_check.py).
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


# What a cargo invocation over the workspace compiles or reads: every member
# (the crates, macros, xtask, integration-tests with its fixtures, the Flutter,
# Godot and web runtime crates), the vendored sources the sys crates build, the
# manifests, lockfile and cargo config, the web metadata fixtures
# xybrid-core's inline tests compare against, and rustfmt's and clippy's
# configs. Both tools take theirs from the nearest directory above a member,
# so outside the member prefixes that means the root, bindings/,
# bindings/flutter/, bindings/godot/ and bindings/web/, each with or without a
# leading dot.
_RUST_WORKSPACE = (
    r"crates/|macros/|xtask/|integration-tests/|bindings/flutter/rust/|bindings/godot/rust/"
    r"|bindings/web/runtime/|bindings/web/test/fixtures/rust-metadata-|vendor/"
    r"|Cargo\.(toml|lock)$|\.cargo/"
    r"|(bindings/((flutter|godot|web)/)?)?\.?(rustfmt|clippy)\.toml$"
)

PATH_FILTERS = {
    # The ONNX Runtime staging legs download and load the archives the script
    # pins; nothing else in the tree changes what they do.
    "ort_staging": r"^tools/scripts/stage_unity_desktop_ort\.py$",
    # bindings-drift regenerates the committed Kotlin/JNI, Swift/C header and
    # Unity C# bindings and compiles the Unity C# (with its hand-written Api
    # layer). Each is generated from the whole bolt crate (its exports and their
    # doc comments) over the facade types it wraps, so a change to either runs it.
    "bindings_drift": r"^(crates/xybrid-bolt/|crates/xybrid-ffi-facade/|bindings/(kotlin|apple)/|bindings/unity/Runtime/(Bolt/|BoltSupplement/|Api/)|tools/unity-bolt-compile-check/|tools/scripts/gen_(kotlin_bolt|unity_bolt_csharp)\.py$)",
    # The suite exports manual observations to a local receiver, so it also
    # covers the facade those handles wrap, and runs the shared observability
    # scenario (tools/scripts/observability_capture/) end to end, so it also
    # covers the SDK and the observability crate that export it.
    "python_sdk": r"^(bindings/python/|tools/scripts/(gen_python_bolt\.py|build-python-bolt\.sh)$|tools/scripts/observability_capture/|crates/xybrid-bolt/|crates/xybrid-ffi-facade/|crates/xybrid-sdk/|crates/xybrid-observability/)",
    # The Web SDK job lints, tests and packs bindings/web with its sibling
    # @xybrid/observability, and has Bazel build //bindings/web/runtime:runtime
    # for CPU and WebGPU: xybrid-llama over llama-cpp-sys and the pinned
    # llama.cpp (//:llama_browser, stamped by llama_browser_version.py from
    # the commit .github/llamacpp-version.json records), with the module's
    # toolchains and patches, crates resolved from the workspace's manifests
    # and lockfile, and the notices the package copies. No other workspace
    # crate is in that graph. Loading it also loads the root package, whose
    # globs and labels reach into the whisper.cpp and transcribe.cpp
    # submodules, and the //bindings/kotlin package, which holds a toolchain
    # MODULE.bazel registers. A unit test reads the MNIST metadata fixture.
    "web": r"^(bindings/web/|bindings/observability-js/|crates/(xybrid-llama|llama-cpp-sys)/|vendor/(llama|whisper|transcribe)-cpp$|MODULE\.bazel$|BUILD\.bazel$|bindings/kotlin/(.*/)?BUILD(\.bazel)?$|\.bazel(rc|version|ignore)$|bazel/|[^/]+\.patch$|tools/scripts/(llama_browser_version\.py|BUILD\.bazel)$|(.*/)?Cargo\.toml$|Cargo\.lock$|NOTICE$|\.github/llamacpp-version\.json$|integration-tests/fixtures/models/mnist/model_metadata\.json$)",
    # The observability contract job tests the portable crate and its JS twin
    # against the contract fixtures they share (crates/xybrid-observability/
    # contract), packs the JS package with the root notice, and runs one SDK
    # lib test with `test-util`, which compiles xybrid-sdk over xybrid-core
    # and the macros (`cargo tree -p xybrid-sdk --features test-util`).
    "observability": r"^(crates/xybrid-(observability|sdk|core)/|macros/|bindings/observability-js/|(.*/)?Cargo\.toml$|Cargo\.lock$|\.cargo/|NOTICE$)",
    # The cargo jobs: Format, both Clippy jobs, the platform and feature checks
    # (macOS, desktop, Windows vision, Vulkan) and test-llm. A change to a
    # binding's own sources or a lane file gives them nothing to compile. The
    # Vulkan check installs the SDK it builds against with the one script here
    # (through the setup-vulkan-sdk action), and it and the macOS check run
    # the native dependency check (native_build_drift.py over native_build.py).
    "rust": rf"^({_RUST_WORKSPACE}|tools/scripts/(install-vulkan-sdk-linux\.sh|native_build(_drift)?\.py)$)",
    # Test runs the whole workspace's tests, and one of them
    # (xybrid-ffi-facade's every_name_a_binding_registers_is_accepted) scans
    # every binding's sources for the name it registers. A workspace test that
    # starts reading a file outside these paths adds it here.
    "rust_tests": rf"^({_RUST_WORKSPACE}|bindings/.*\.(cs|java|kt|py|rs|swift|ts)$)",
}

# Lane -> paths, in GitHub's `on.<event>.paths` syntax: `*` stays within a
# directory, `**` crosses directories, and the last pattern a path matches
# decides, so a later `!pattern` excludes and a later pattern re-includes. A
# submodule bump changes one path, the gitlink itself (`vendor/llama-cpp`), which
# `vendor/llama-cpp/**` does not match.
LANE_PATHS: Dict[str, List[str]] = {
    # Candle is the pure-Rust framework behind xybrid-core's `candle` feature.
    "candle": [
        "crates/xybrid-core/src/runtime_adapter/candle/**",
        "crates/xybrid-core/src/audio/**",
        "crates/xybrid-core/Cargo.toml",
        # The executor holds the candle-conditional dispatch arms (the
        # SafeTensors -> "candle" runtime mapping and its
        # #[cfg(not(feature = "candle"))] counterpart). Without this path the
        # Candle jobs did not run on either commit that retired Candle from the
        # platform presets.
        "crates/xybrid-core/src/execution/**",
        # The presets themselves live here; a change that drops candle from one
        # must be seen by the job that still builds with it.
        "crates/xybrid-sdk/Cargo.toml",
        "integration-tests/**",
        "Cargo.lock",
        "!**.md",
    ],
    # Both whisper.cpp jobs run integration-tests' whispercpp_integration.rs,
    # so of that crate the row lists what that test binary builds from and
    # reads: the manifest, the library (the fixture helpers), a build script
    # should the crate gain one, the test file, its two clips, and what
    # fetch-model resolves the weights with. The crate's other suites are not
    # its inputs. whisper.cpp compiles against the ggml xybrid-llama-sys
    # builds, hence the llama.cpp paths; crates/llama-cpp-sys/** also makes
    # the natives manifest's merge run every check the llama.cpp release
    # waits on.
    "whispercpp": [
        "crates/whisper-cpp-sys/**",
        "crates/xybrid-whisper/**",
        "crates/llama-cpp-sys/**",
        "crates/xybrid-llama/**",
        "crates/xybrid-core/src/runtime_adapter/whisper_cpp/**",
        "crates/xybrid-core/src/audio/**",
        "crates/xybrid-core/src/execution/**",
        "crates/xybrid-core/Cargo.toml",
        "integration-tests/Cargo.toml",
        "integration-tests/build.rs",
        "integration-tests/src/**",
        "integration-tests/tests/whispercpp_integration.rs",
        "integration-tests/download.sh",
        "integration-tests/fixtures/input/jfk.wav",
        "integration-tests/fixtures/input/mls-fr-1-8s.wav",
        "integration-tests/fixtures/models/models.json",
        "integration-tests/fixtures/models/whisper-tiny-ggml/**",
        "vendor/llama-cpp",
        "vendor/whisper-cpp",
        "Cargo.lock",
        "!**.md",
    ],
    "transcribecpp": [
        "vendor/transcribe-cpp",
        "vendor/llama-cpp",
        "crates/transcribe-cpp-sys/**",
        "crates/llama-cpp-sys/**",
        "crates/xybrid-core/src/execution/**",
        "crates/xybrid-core/src/audio/**",
        "crates/xybrid-core/src/ir/**",
        "crates/xybrid-core/src/runtime_adapter/transcribe_cpp.rs",
        "crates/xybrid-core/src/runtime_adapter/mod.rs",
        "crates/xybrid-core/Cargo.toml",
        "crates/xybrid-sdk/**",
        "integration-tests/Cargo.toml",
        "integration-tests/tests/transcribecpp_*.rs",
        "integration-tests/src/fixtures.rs",
        "integration-tests/download.sh",
        "integration-tests/fixtures/input/jfk.wav",
        "integration-tests/fixtures/models/models.json",
        "Cargo.lock",
        "!**.md",
    ],
    "policy_routing": [
        "crates/xybrid-core/**",
        "crates/xybrid-cli/**",
        "crates/xybrid-sdk/**",
        "crates/llama-cpp-sys/**",
        "crates/xybrid-llama/**",
        "integration-tests/**",
        "vendor/llama-cpp",
        "Cargo.toml",
        "Cargo.lock",
        ".cargo/**",
        "!**.md",
    ],
    "llamacpp": [
        "vendor/llama-cpp",
        "crates/llama-cpp-sys/**",
        "crates/xybrid-llama/**",
        "crates/xybrid-core/src/runtime_adapter/llama_cpp/**",
        "crates/xybrid-core/src/runtime_adapter/streaming_postprocess.rs",
        "crates/xybrid-core/src/runtime_adapter/grammar.rs",
        ".github/llamacpp-version.json",
        "tools/scripts/llamacpp_update.py",
        "tools/scripts/native_build.py",
        "integration-tests/tests/llamacpp_release.rs",
        "crates/xybrid-core/tests/llamacpp_stream_text.rs",
        "crates/xybrid-core/tests/qwen4_smoke.rs",
    ],
    # The SDK lanes (lane files ci.yml calls). Each lists its own file, which
    # holds the jobs. Markdown inside these paths never affects a build.
    "android": [
        "bindings/kotlin/**",
        "crates/xybrid-bolt/**",
        "crates/xybrid-ffi-facade/**",
        "crates/xybrid-core/**",
        "crates/xybrid-sdk/**",
        "crates/xybrid-observability/**",
        "tools/scripts/android-dlopen-gate.sh",
        "tools/scripts/android-dlopen-probe.c",
        "tools/scripts/verify_android_jni.py",
        "tools/scripts/verify_android_r8.py",
        "tools/scripts/verify_android_api_level.py",
        # The Xybrid Maven publisher, its pinned R2 client and tests.
        "tools/scripts/maven.py",
        "tools/scripts/maven-requirements.txt",
        "tools/scripts/tests/test_maven.py",
        "tools/scripts/tests/test_maven_integration.py",
        # The speech-free AAR gate, the helper it loads that the lines above
        # miss, and zzz_pull.py's notice contract it reads; the AAR's speech
        # selects name //bazel/zzz.
        "tools/scripts/verify_zzz_android.py",
        "tools/scripts/verify_unity_android_natives.py",
        "crates/zzz-sys/**",
        "bazel/zzz/**",
        # Writes the BuildBuddy config the AAR build reads.
        "tools/scripts/write-buildbuddy-rc.sh",
        # The shared observability scenario's receiver and checker.
        "tools/scripts/observability_capture/**",
        "xtask/**",
        # llama.cpp's Android build config and sources (see //:llama_android_dl),
        # with the definition-driven options, archives and backend select its
        # targets load (crates/llama-cpp-sys/native-build.json is listed below).
        "BUILD.bazel",
        "bazel/ggml/**",
        "bazel/llama.bzl",
        "bazel/native_build.bzl",
        # The Android NDK toolchains: @androidndk (API 28) and the AAR arm64
        # slice's @androidndk_api29 (see //bazel/toolchains/android), the patch
        # that generates both, and the .bazelrc NDK download pins.
        "MODULE.bazel",
        "bazel/toolchains/android/**",
        "rules_android_ndk.patch",
        ".bazelrc",
        "crates/llama-cpp-sys/**",
        "vendor/llama-cpp",
        "vendor/ort-android/**",
        "Cargo.lock",
        "Cargo.toml",
        ".github/workflows/build-android.yml",
        "!**.md",
    ],
    "apple": [
        "bindings/apple/**",
        "crates/xybrid-bolt/**",
        "crates/xybrid-ffi-facade/**",
        "crates/xybrid-core/**",
        "crates/xybrid-sdk/**",
        "crates/xybrid-observability/**",
        "crates/xybrid-llama/**",
        "crates/llama-cpp-sys/**",
        # The Bazel graph that assembles the xcframework: sim triple + ort-sys
        # annotation, the llama iOS arms, --config=ios, the fetched sim-ORT
        # rule, and the committed device ORT slice.
        "MODULE.bazel",
        "BUILD.bazel",
        ".bazelrc",
        "bazel/**",
        "vendor/ort-ios/**",
        "Cargo.lock",
        "Cargo.toml",
        # The speech engine's Bazel wiring (its iOS arms select the isolated
        # engine) and the XCFramework gate, which reads zzz_pull.py's notice
        # contract.
        "crates/zzz-sys/**",
        "tools/scripts/verify_zzz_apple.py",
        # The shared observability scenario the runtime job runs and checks.
        "tools/scripts/observability_capture/**",
        # Writes the BuildBuddy cache config the XCFramework build reads, and
        # retries that build, then runs it without the cache, when BuildBuddy
        # fails.
        "tools/scripts/write-buildbuddy-rc.sh",
        "tools/scripts/bazel-remote-fallback.sh",
        ".github/workflows/build-apple.yml",
        "!**.md",
    ],
    "flutter": [
        "bindings/flutter/**",
        "crates/xybrid-ffi-facade/**",
        # The Flutter crate links the SDK and core through the facade, and FRB
        # mirrors types it reaches there: a change in them can break the
        # native build or leave the committed glue stale.
        "crates/xybrid-sdk/**",
        "crates/xybrid-core/**",
        "crates/xybrid-observability/**",
        "xtask/**",
        # The shared observability scenario's receiver and checker.
        "tools/scripts/observability_capture/**",
        "tools/scripts/flutter-consumer-check.sh",
        "tools/scripts/flutter_native_inputs.py",
        ".github/workflows/build-flutter.yml",
        "!**.md",
    ],
    "react_native": [
        "bindings/react-native/**",
        "bindings/apple/**",
        "bindings/kotlin/**",
        "crates/xybrid-bolt/**",
        "crates/xybrid-ffi-facade/**",
        # The BuildBuddy config both native builds read, and the fallback the
        # XCFramework build runs through.
        "tools/scripts/write-buildbuddy-rc.sh",
        "tools/scripts/bazel-remote-fallback.sh",
        # The iOS job compares the example app's XybridNotices.bundle with it.
        "crates/llama-cpp-sys/NOTICE",
        ".github/workflows/build-react-native.yml",
        # The published-package app; verify-react-native-published.yml runs
        # it, and no job here builds it.
        "!bindings/react-native/consumer-smoke/**",
        "!**.md",
    ],
    "unity_editor": [
        "bindings/unity/**",
        "crates/xybrid-bolt/**",
        "crates/xybrid-ffi-facade/**",
        # The SDK and the observability crate it links: the observability
        # runtime scenario exercises their export, content rules and
        # lifecycle through the C# API. xybrid-core is left to the Apple,
        # Android and Flutter lanes, which run the same scenario on its changes.
        "crates/xybrid-sdk/**",
        "crates/xybrid-observability/**",
        "tools/unity-runtime-smoke/**",
        "tools/scripts/stage_unity_native.py",
        "tools/scripts/stage_unity_desktop_ort.py",
        "tools/scripts/bazel-output.sh",
        "tools/scripts/write-buildbuddy-rc.sh",
        "tools/scripts/observability_capture/**",
        ".github/workflows/unity-editor.yml",
        "!**.md",
    ],
    # The conformance lanes. Choice conformance regenerates and verifies the
    # choice-scoring artifacts against pinned sha256s, then scores FORMS
    # through core, the SDK and the CLI, and Qwen3.5 labels through the
    # llama.cpp backend.
    "choice": [
        "integration-tests/fixtures/choice/**",
        "integration-tests/fixtures/models/models.json",
        "integration-tests/fixtures/models/cua-s1-forms/**",
        "integration-tests/download.sh",
        "integration-tests/Cargo.toml",
        "integration-tests/src/**",
        "integration-tests/tests/choice_forms_conformance.rs",
        "tools/conformance/**",
        "tools/scripts/check_choice_provenance.py",
        "tools/scripts/tests/test_check_choice_provenance.py",
        "tools/scripts/stage_unity_desktop_ort.py",
        "vendor/llama-cpp",
        "crates/llama-cpp-sys/**",
        "crates/xybrid-llama/**",
        "crates/xybrid-core/**",
        # Inside crates/xybrid-core/**; repeated because the GGUF job's row
        # lists them and must stay a subset of this one.
        "crates/xybrid-core/src/runtime_adapter/llm.rs",
        "crates/xybrid-core/src/runtime_adapter/llama_cpp/**",
        "crates/xybrid-core/src/execution/choice/**",
        "crates/xybrid-sdk/**",
        "crates/xybrid-cli/**",
        "Cargo.toml",
        "Cargo.lock",
        ".cargo/**",
        ".github/workflows/test-choice-conformance.yml",
        "!**.md",
    ],
    # Decision conformance builds the pinned upstream llama.cpp, collects a
    # fresh reference and compares xybrid's decision path with it bit for bit
    # (about 27 minutes). Its inputs: the decision fixtures and tooling, the
    # d1 model entry and its downloader, the fixtures crate and the suite, the
    # llama.cpp gitlink and wrapper, and every workspace crate the suite and
    # the CLI boundary tests compile (`cargo tree -p xybrid-cli --features
    # llm-llamacpp`). Every member's manifest too: the suite builds with
    # `--locked`, and a manifest edit that leaves the workspace's lockfile
    # stale fails it. And the other gitlinks, which its checkout fetches.
    # No other change can move the numbers, so the release
    # inherits a skipped run (GATED_CHECKS in llamacpp_update.py); the
    # nightly schedule covers what no commit changes, such as the runner
    # image or the Rust release.
    "decision": [
        "integration-tests/fixtures/decision/**",
        "integration-tests/fixtures/models/models.json",
        "integration-tests/fixtures/models/d1-2b-q4km/**",
        "integration-tests/download.sh",
        "integration-tests/build.rs",
        "integration-tests/src/**",
        "integration-tests/tests/decision_conformance.rs",
        "tools/conformance/decision/**",
        # stage_native.py takes the archives it stages from native-build.json.
        "tools/scripts/native_build.py",
        "vendor/llama-cpp",
        "vendor/whisper-cpp",
        "vendor/transcribe-cpp",
        "crates/llama-cpp-sys/**",
        "crates/xybrid-llama/**",
        "crates/xybrid-core/**",
        "crates/xybrid-sdk/**",
        "crates/xybrid-cli/**",
        "crates/xybrid-observability/**",
        "macros/**",
        "**/Cargo.toml",
        "Cargo.lock",
        ".cargo/**",
        ".github/workflows/test-decision-conformance.yml",
        "!**.md",
    ],
    # Not a job of its own: ci.yml passes it to the choice lane as `gguf`,
    # which gates the Qwen GGUF job (a macOS runner). That job rebuilds or
    # re-verifies the GGUFs from what these paths hold: the recipe and
    # converter (tools/conformance, except the decision tooling), the choice
    # fixtures and provenance its checker digests, models.json, the llama.cpp
    # gitlink the provenance pins, the checker itself, and the lane file.
    # Then it scores labels on them, so it also runs when what decides the
    # scores changes: the natives build, xybrid-llama's readout, and the
    # backend's label scorer, chat render and label math. Not everything
    # those tests compile: that would spend the macOS runner on most core
    # changes, and the nightly run covers the rest.
    "choice_gguf": [
        "tools/conformance/**",
        "!tools/conformance/decision/**",
        "integration-tests/fixtures/choice/**",
        "integration-tests/fixtures/models/models.json",
        "vendor/llama-cpp",
        "tools/scripts/check_choice_provenance.py",
        "crates/llama-cpp-sys/**",
        "crates/xybrid-llama/**",
        "crates/xybrid-core/src/runtime_adapter/llm.rs",
        "crates/xybrid-core/src/runtime_adapter/llama_cpp/**",
        "crates/xybrid-core/src/execution/choice/**",
        ".github/workflows/test-choice-conformance.yml",
        "!**.md",
    ],
}

# Rows that narrow a step inside another lane rather than select a job: a
# manual run that names the lane selects them too.
SUB_LANES = {"choice_gguf": "choice"}

# Lanes whose file keeps its own nightly `schedule`, a cold rebuild that skips
# its caches. ci.yml's nightly leaves them out, sub-lanes included, rather than
# run them a second time. test_ci_gate.py keeps this equal to the lane files
# ci.yml calls that declare a schedule.
OWN_NIGHTLY_LANES = ("choice", "decision")

# bazel.yml's required job (`Bazel graph + RBE targets`) and its Vulkan lane
# run on a pull request when one of these paths changes (`ci_gate.py bazel`),
# and bazel.yml's push trigger lists the same paths (test_ci_gate.py keeps the
# two equal). Not selected by PIPELINE_PATHS: a ci.yml edit is no Bazel input.
BAZEL_PATHS = [
    "MODULE.bazel",
    ".bazelrc",
    ".bazelversion",
    ".bazelignore",
    "BUILD.bazel",
    "**/BUILD.bazel",
    # Starlark that BUILD files load: toolchain logic lives here, and
    # `**/BUILD.bazel` alone would let a .bzl-only change slip through.
    "**/*.bzl",
    "bazel/**",
    "tools/scripts/**",
    "rules_android_ndk.patch",
    "rules_foreign_cc.patch",
    "rules_rust.patch",
    "hermetic_llvm.patch",
    "emsdk.patch",
    "crates/**",
    "bindings/kotlin/**",
    "bindings/web/runtime/**",
    "macros/**",
    "vendor/llama-cpp",
    "vendor/ort-macos/**",
    "vendor/ort-android/**",
    "Cargo.toml",
    "Cargo.lock",
    "tools/unity-runtime-smoke/**",
    # Also built or read by the jobs: the whisper.cpp and transcribe.cpp sources,
    # //integration-tests:all and the fixtures crate tests read,
    # //xtask:xtask_test, the Flutter cdylib, the Windows bolt smoke, the C#
    # the DLL audit reads its required exports from, and the Rust metadata
    # fixtures xybrid-core's inline tests read.
    "vendor/whisper-cpp",
    "vendor/transcribe-cpp",
    "integration-tests/**",
    "xtask/**",
    "bindings/flutter/rust/**",
    # No Bazel target builds the Godot crate, but the lockfile resolution
    # reads every member's manifest, so a manifest edit can break it.
    "bindings/godot/rust/Cargo.toml",
    "tools/windows-smoke/**",
    "bindings/unity/Runtime/Bolt/XybridBolt.cs",
    "bindings/web/test/fixtures/rust-metadata-*.json",
    # The shared actions this workflow's jobs are built from.
    ".github/actions/**",
    ".github/workflows/bazel.yml",
    # Markdown inside any path above cannot change a Bazel build.
    "!**.md",
    "!**.mdx",
]

# Paths that select every flag and lane: the pipeline itself, the shared
# actions its jobs are built from, this registry, and the checkout and
# toolchain config that applies to the whole tree. A job that checks out
# submodules fetches what .gitmodules names, actions/checkout writes every
# file through .gitattributes, and a root rustup toolchain file overrides the
# stable toolchain setup-rust installs for every cargo call.
PIPELINE_PATHS = [
    ".github/workflows/ci.yml",
    ".github/actions/**",
    "tools/scripts/ci_gate.py",
    ".gitmodules",
    "**/.gitattributes",
    "rust-toolchain",
    "rust-toolchain.toml",
]

# ci.yml job -> the flag that selects it. CI Success accepts a skip only when
# that flag is false. Every other job it needs runs on any change that is not
# docs-only (`full_ci`), except ALWAYS_JOBS, which run on every change.
OPTIONAL_JOBS = {
    "fmt": "rust",
    "clippy": "rust",
    "check-platform-macos": "rust",
    "check-platform-desktop": "rust",
    "check-vision-platforms": "rust",
    "check-llamacpp-vulkan": "rust",
    "clippy-llm": "rust",
    "test-llm": "rust",
    "test": "rust_tests",
    "tooling-tests": "ort_staging",
    "bindings-drift": "bindings_drift",
    "python-sdk": "python_sdk",
    "web": "web",
    "observability": "observability",
    "test-candle": "candle",
    "test-whispercpp-integration": "whispercpp",
    "test-whispercpp-cpu": "whispercpp",
    "test-transcribecpp-batch": "transcribecpp",
    "test-policy-routing": "policy_routing",
    "llamacpp-validate": "llamacpp",
    "android": "android",
    "apple": "apple",
    "flutter": "flutter",
    "react-native": "react_native",
    "unity-editor": "unity_editor",
    "choice-conformance": "choice",
    "decision-conformance": "decision",
}
ALWAYS_JOBS = {"tooling-changes", "repo-checks"}

# Jobs ci.yml runs that CI Success does not require: a failure shows on the
# pull request without blocking the merge. Empty: every lane gates CI Success,
# so one green check means every lane the change selected passed. A lane that
# turns flaky comes back here, and out of CI Success's needs, while it is
# fixed: two lines, which test_ci_gate.py checks agree.
ADVISORY_JOBS: set = set()

_GLOB_SPECIAL = set("?+[]")


def glob_regex(pattern: str) -> "re.Pattern[str]":
    """GitHub's path-filter glob as a regex.

    `**/` is any directory prefix (none included), `**` anything, `*` anything
    but `/`. `?`, `+` and `[]` are refused: no registry row needs them, and
    their GitHub meanings are easy to get wrong.
    """
    if _GLOB_SPECIAL & set(pattern):
        raise ValueError(f"Unsupported path-filter character in {pattern!r}")
    out, index = [], 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(out))


def path_selected(patterns: Sequence[str], path: str) -> bool:
    """Whether `path` passes a GitHub `paths:` list: the last matching pattern decides."""
    selected = False
    for pattern in patterns:
        negated = pattern.startswith("!")
        if glob_regex(pattern[1:] if negated else pattern).fullmatch(path):
            selected = not negated
    return selected


def any_selected(patterns: Sequence[str], paths: Iterable[str]) -> bool:
    return any(path_selected(patterns, path) for path in paths)


def docs_path(path: str) -> bool:
    return path.endswith(".md") or path.startswith(
        ("docs/", "examples/", ".github/ISSUE_TEMPLATE/")
    ) or path == "LICENSE"


def changed_paths(event: str, payload: object) -> Tuple[List[str], bool]:
    """Every changed path (a rename counts both names) and whether the list may be truncated."""
    if event == "pull_request":
        # gh api --paginate --slurp returns an array of pages. GitHub caps
        # pull-request files at 3,000; run every check if it may be truncated.
        if not isinstance(payload, list) or not all(isinstance(page, list) for page in payload):
            raise ValueError("Expected pull-request file pages")
        files = [entry for page in payload for entry in page]
        limit = 3000
    elif event in ("push", "merge_group"):
        # The compare endpoint returns at most 300 changed files. A merge
        # group compares its parent (master, or the group queued ahead of it)
        # with its head, so the list holds its own pull request's changes.
        if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
            raise ValueError("Expected a commit comparison with files")
        files = payload["files"]
        limit = 300
    else:
        raise ValueError(f"Unsupported event: {event}")

    paths = []
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("Expected a changed-file record")
        for key in ("filename", "previous_filename"):
            if key == "previous_filename" and key not in entry:
                continue
            path = entry.get(key)
            if not isinstance(path, str) or not path:
                raise ValueError(f"Missing or invalid {key}")
            paths.append(path)
    return paths, not files or len(files) >= limit


def classify(event: str, payload: object) -> Dict[str, str]:
    paths, uncertain = changed_paths(event, payload)
    full_ci = uncertain or not all(docs_path(path) for path in paths)
    # A README beside the pipeline is still documentation.
    every = full_ci and (uncertain or any_selected(PIPELINE_PATHS, paths))
    selected = {"full_ci": full_ci}
    selected.update({
        key: every or (full_ci and any(re.search(pattern, path) for path in paths))
        for key, pattern in PATH_FILTERS.items()
    })
    selected.update({lane: every or any_selected(patterns, paths) for lane, patterns in LANE_PATHS.items()})
    return {key: str(value).lower() for key, value in selected.items()}


def bazel(event: str, payload: object) -> Dict[str, str]:
    """bazel.yml's gate: whether a Bazel input changed."""
    paths, uncertain = changed_paths(event, payload)
    return {"relevant": str(uncertain or any_selected(BAZEL_PATHS, paths)).lower()}


def dispatch(lanes: str, ref: str = "") -> Dict[str, str]:
    """A manual run: every job, and the named lanes (all of them when none are named).

    On master `lanes` is ignored: a skipped lane reports a check run under the
    same name as the push run's, and llamacpp_update.check_problems() reads the
    newest run per name on master's HEAD, so the skip would hide the success.
    Failing instead would skip every job and do the same to every check.
    """
    named = [lane for lane in lanes.replace(",", " ").split() if lane]
    if named and ref == "refs/heads/master":
        print(
            "CI gate: lanes are ignored on master, which runs every lane: skipped lanes would replace "
            "the checks the llama.cpp release reads on HEAD. Re-run a push run's failed jobs instead.",
            file=sys.stderr,
        )
        named = []
    choices = sorted(set(LANE_PATHS) - set(SUB_LANES))
    unknown = sorted(set(named) - set(choices))
    if unknown:
        raise ValueError(f"Unknown lane(s) {', '.join(unknown)}; choose from {', '.join(choices)}")
    selected = {"full_ci": True}
    selected.update({key: True for key in PATH_FILTERS})
    selected.update({
        lane: not named or lane in named or SUB_LANES.get(lane) in named for lane in LANE_PATHS
    })
    return {key: str(value).lower() for key, value in selected.items()}


def nightly() -> Dict[str, str]:
    """ci.yml's scheduled run on master: every job and every lane but OWN_NIGHTLY_LANES.

    A push runs only what its diff selects, so a lane can go weeks without a
    run while what no commit changes (the runner image, a toolchain or package
    release, an upstream download) breaks it. The scheduled run checks HEAD as
    a whole. Its checks land on master's HEAD under the push run's names, so
    llamacpp_update.check_problems() reads them: a failed nightly holds the
    llama.cpp release until a rerun passes or the next push. The lanes left out
    report their caller job as skipped, a name no release check reads; their
    own nightlies report the checks it does.
    """
    selected = {"full_ci": True}
    selected.update({key: True for key in PATH_FILTERS})
    selected.update({
        lane: lane not in OWN_NIGHTLY_LANES and SUB_LANES.get(lane) not in OWN_NIGHTLY_LANES
        for lane in LANE_PATHS
    })
    return {key: str(value).lower() for key, value in selected.items()}


_QUEUE_REF = re.compile(r"^(?:refs/heads/)?gh-readonly-queue/.+/pr-([0-9]+)-[0-9a-f]{40}$")


def queued_pr(head_ref: str) -> int:
    """The pull request a merge group was created for, from its head ref.

    GitHub names the group's branch `gh-readonly-queue/<base>/pr-<number>-<base sha>`;
    the named pull request is the last one in the group.
    """
    match = _QUEUE_REF.match(head_ref)
    if match is None:
        raise ValueError(f"Not a merge-queue ref: {head_ref!r}")
    return int(match[1])


def release_guard(pr_branch: str, pr_tree: str, group_tree: str) -> str:
    """Refuse a merge group that would land a release PR on a tree other than its branch's.

    release-prep builds the draft's artifacts (the Android zip, the web and
    observability archives) from the release branch, and release-publish
    compares only the Flutter manifest and the XCFramework checksum with the
    merge commit. Before the merge queue, the up-to-date rule made the squash
    commit's tree the release branch's tree. The queue does not update the
    branch, so the release PR's own group must hold exactly that tree: master
    already merged into the branch and no pull request queued ahead of it.
    Only the trees are compared: that release-prep recreated the draft from
    the branch head is checked before queueing, by release_draft_check.py.
    """
    if not pr_branch.startswith("release/v"):
        return f"{pr_branch} is not a release branch; nothing to check."
    if pr_tree != group_tree:
        raise ValueError(
            f"{pr_branch} would land a tree other than its own: master has moved past the branch, or "
            "another pull request is queued ahead of it, and release-prep built the draft from the "
            "branch. Hold the queue: stop queueing and let it drain, merge master into "
            f"{pr_branch} and push if it lacks master, wait until tools/scripts/release_draft_check.py "
            "passes for its version (the draft was built from the branch head), then queue the release PR "
            "with no pull request queued ahead of it (.github/workflows/README.md, "
            "\"A release PR in the queue\")."
        )
    return (
        f"{pr_branch}'s tree is the tree that lands; release_draft_check.py checks that the draft "
        "was built from it (not checked here)."
    )


def queue_strategy(branch: str, rules: object) -> str:
    """Refuse a merge group unless the branch's merge queue lands only groups that passed.

    `rules` is `GET /repos/{owner}/{repo}/rules/branches/{branch}`: the active
    ruleset rules on the branch, which any token that can read the repository
    may read. Per-group job selection and release_guard both assume that a
    queued pull request lands only when its own group passed: the ruleset's
    "Require all queue entries to pass required checks" ("Only merge
    non-failing pull requests" in classic branch protection),
    `grouping_strategy` ALLGREEN. Under HEADGREEN a failed group lands with a later group that
    passed, so a release PR whose guard failed, or a pull request whose group
    skipped the jobs it needed, would still merge. Merge limits batch merges,
    never builds: every queued pull request still gets its own group, so
    ALLGREEN is all that is needed. GITHUB_TOKEN cannot read classic branch
    protection, so a queue configured there is refused too: its setting cannot
    be checked.
    """
    if not isinstance(rules, list):
        raise ValueError(f"Expected the list of rules on {branch}, got {type(rules).__name__}")
    queues = [rule for rule in rules if isinstance(rule, dict) and rule.get("type") == "merge_queue"]
    if not queues:
        raise ValueError(
            f"No ruleset requires a merge queue on {branch}, so this group cannot check that a failed group "
            "never lands under a passing one. Configure the merge queue in a repository ruleset that "
            f"targets {branch} (Settings > Rules > Rulesets), with \"Require all queue entries to pass "
            "required checks\" on, not in classic branch protection, whose settings GITHUB_TOKEN cannot read "
            "(.github/workflows/README.md, \"Merge queue\")."
        )
    for rule in queues:
        parameters = rule.get("parameters")
        strategy = parameters.get("grouping_strategy") if isinstance(parameters, dict) else None
        if strategy != "ALLGREEN":
            source = f"{rule.get('ruleset_source', '?')} ruleset {rule.get('ruleset_id', '?')}"
            raise ValueError(
                f"The merge queue on {branch} ({source}) has grouping strategy {strategy!r}: a failed group "
                "can land with a later one that passed, which per-group job selection and the release guard "
                "do not allow. Turn on \"Require all queue entries to pass required checks\" (ALLGREEN) in "
                "that ruleset."
            )
    return f"{branch}'s merge queue lands a pull request only when its own group passed (ALLGREEN)."


def check_jobs(needs: dict) -> None:
    detector = needs.get("tooling-changes", {})
    if detector.get("result") != "success":
        raise ValueError("CI change detection did not succeed")
    outputs = detector.get("outputs", {})
    for key in ("full_ci", *PATH_FILTERS, *LANE_PATHS):
        if outputs.get(key) not in ("true", "false"):
            raise ValueError(f"Missing or invalid change-detection output: {key}")

    for name, job in needs.items():
        result = job.get("result")
        if result == "success":
            continue
        if result == "skipped" and name not in ALWAYS_JOBS:
            if outputs[OPTIONAL_JOBS.get(name, "full_ci")] == "false":
                continue
        raise ValueError(f"Required CI job {name} finished with {result!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    changes = commands.add_parser("changes", help="classify a push, pull request or merge group's changed files")
    changes.add_argument("event", choices=("push", "pull_request", "merge_group"))
    changes.add_argument("files", type=Path)
    gate = commands.add_parser("bazel", help="whether a push, pull request or merge group changed a Bazel input")
    gate.add_argument("event", choices=("push", "pull_request", "merge_group"))
    gate.add_argument("files", type=Path)
    manual = commands.add_parser("dispatch", help="select jobs for a workflow_dispatch run")
    manual.add_argument("lanes", nargs="?", default="", help="comma-separated lanes; empty selects every lane")
    manual.add_argument("--ref", default="", help="the run's github.ref")
    commands.add_parser("nightly", help="select jobs for the scheduled run on master")
    queue = commands.add_parser("queued-pr", help="print the pull request a merge group's head ref names")
    queue.add_argument("head_ref")
    strategy = commands.add_parser(
        "queue-strategy", help="refuse a merge queue that can land failed groups (the branch's rules on stdin)"
    )
    strategy.add_argument("branch", help="the merge queue's base branch")
    guard = commands.add_parser("release-guard", help="refuse a merge group that changes a release PR's tree")
    guard.add_argument("pr_branch", help="the queued pull request's head branch")
    guard.add_argument("pr_tree", help="tree SHA of the pull request's head commit")
    guard.add_argument("group_tree", help="tree SHA of the merge group's head commit")
    commands.add_parser("check", help="verify CI Success's needs (JSON on stdin)")
    args = parser.parse_args()
    try:
        if args.command == "changes":
            outputs = classify(args.event, json.loads(args.files.read_text()))
        elif args.command == "bazel":
            outputs = bazel(args.event, json.loads(args.files.read_text()))
        elif args.command == "dispatch":
            outputs = dispatch(args.lanes, args.ref)
        elif args.command == "nightly":
            outputs = nightly()
        elif args.command == "queued-pr":
            print(queued_pr(args.head_ref))
            return 0
        elif args.command == "queue-strategy":
            print(queue_strategy(args.branch, json.load(sys.stdin)))
            return 0
        elif args.command == "release-guard":
            print(release_guard(args.pr_branch, args.pr_tree, args.group_tree))
            return 0
        else:
            check_jobs(json.load(sys.stdin))
            print("All required CI jobs passed or were correctly skipped.")
            return 0
        for key, value in outputs.items():
            print(f"{key}={value}")
    except (OSError, ValueError, TypeError, AttributeError) as error:
        print(f"CI gate: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

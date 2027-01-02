#!/usr/bin/env python3
"""Fingerprint committed native inputs for the Flutter release manifest."""

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CRATE = "bindings/flutter/rust"

# What the libraries are built from. Bazel builds every target but
# i686-linux-android from //bindings/flutter/rust, which links the workspace
# crates (and macros, a proc-macro of xybrid-sdk) and vendored native code,
# using toolchains set up by bazel/, the root Bazel files and the patches
# MODULE.bazel applies. Its third-party crates come from one resolution of the
# whole workspace that merges every member's features (the library's tokio
# gets "full" from integration-tests), so every Cargo.toml counts, wherever it
# lives. cargokit's build tool cargo-builds the i686 slice, which also reads
# .cargo/. Workflows are not tracked, because CI-only edits after the bump are
# routine. That leaves the build settings release-prep.yml holds itself
# outside the digest: NDK_VERSION and the LTO setting of the i686 slice, and
# the Bazel --config flags each target is built with (what each config means
# is in .bazelrc, which is tracked). A change to one reaches a release only
# through a push to its release branch, which runs prep again;
# release_draft_check.py checks that run recreated the draft before the release
# PR is queued, and nothing enforces running it.
NATIVE_DIRS = (
    "crates/", "macros/", "vendor/", "bazel/", ".cargo/",
    f"{CRATE}/", "bindings/flutter/cargokit/build_tool/",
)
NATIVE_ROOT_FILES = frozenset({
    ".bazelignore", ".bazelrc", ".bazelversion", ".gitmodules", "BUILD.bazel",
    "Cargo.lock", "MODULE.bazel", "MODULE.bazel.lock", "rust-toolchain", "rust-toolchain.toml",
})
# The native build matrix and its flags live in this script.
SPEECH_BUILD = "tools/scripts/zzz_release.py"
# cargo's download list of prebuilt llama.cpp archives. No Bazel target reads
# it, and cargo uses a row only while wrapper.cpp, wrapper.h, build.rs and the
# llama.cpp pin match the ones it records; those are checked themselves, so a
# manifest change can only swap a source build for an archive of the same
# sources.
NATIVES_MANIFEST = "crates/llama-cpp-sys/natives-manifest.txt"
# A crate's tests, benches and examples compile only into their own targets:
# Bazel's library targets take src/**/*.rs and each test target names its
# file, and cargo builds them only for cargo test, bench or run --example. No
# library include!s a file from them. Release branches do pick up test fixes
# after the bump, and failing on those would teach maintainers to apply the
# fix without reading the list.
_CRATE_ONLY = re.compile(r"^(?:crates/[^/]+|macros|bindings/flutter/rust)/(?:tests|benches|examples)/")


def feeds_libraries(path: str) -> bool:
    """Whether a change to PATH can change the shipped Flutter libraries."""
    if path.endswith(".md") or path == NATIVES_MANIFEST:
        return False
    if path.rsplit("/", 1)[-1] == "Cargo.toml":
        return True
    if _CRATE_ONLY.match(path):
        return False
    if "/" not in path:
        return path in NATIVE_ROOT_FILES or path.endswith(".patch")
    return path == SPEECH_BUILD or path.startswith(NATIVE_DIRS)



def tree_entries(repo: Path, ref: str) -> dict[bytes, bytes]:
    """Keep Git's raw mode, type, object ID and path, including gitlinks."""
    tree = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{tree}}"],
        cwd=repo,
    ).strip().decode("ascii")
    entries = subprocess.check_output(["git", "ls-tree", "-r", "-z", tree], cwd=repo)
    tracked = {}
    for entry in entries.split(b"\0"):
        if entry:
            _, path = entry.split(b"\t", 1)
            if feeds_libraries(os.fsdecode(path)):
                tracked[path] = entry
    return tracked


def digest(ref: str, repo: Path = REPO_ROOT) -> str:
    entries = tree_entries(repo, ref)
    content = hashlib.sha256()
    for path in sorted(entries):
        content.update(entries[path])
        content.update(b"\0")
    return content.hexdigest()


def changed_inputs(before: str, after: str, repo: Path = REPO_ROOT) -> list[str]:
    old, new = tree_entries(repo, before), tree_entries(repo, after)
    return [os.fsdecode(path) for path in sorted(old.keys() | new.keys())
            if old.get(path) != new.get(path)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", nargs="?", help="Tree to fingerprint (default: HEAD)")
    parser.add_argument("--diff", nargs=2, metavar=("BEFORE", "AFTER"),
                        help="List native input paths that differ between two trees")
    args = parser.parse_args()
    if args.diff and args.ref:
        parser.error("pass either a ref or --diff")
    try:
        if args.diff:
            for path in changed_inputs(*args.diff):
                print(path)
        else:
            print(digest(args.ref or "HEAD"))
    except subprocess.CalledProcessError as error:
        print(f"Could not read Flutter native inputs ({error}).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

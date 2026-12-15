"""transcribe.cpp is wired into Cargo and Bazel by hand; keep the copies equal.

Three things are written down twice:

- the stock-ggml rewrites of src/transcribe.cpp: `STOCK_GGML_REWRITES` in
  crates/transcribe-cpp-sys/build.rs and `REWRITES` in
  tools/scripts/transcribe_stock_ggml.py (used by //:transcribe_stock_ggml);
- the library sources: build.rs parses upstream's src/CMakeLists.txt, while
  //:transcribe globs src/**/*.cpp and //:transcribe_miniz names miniz.c;
- the pinned commit: build.rs's `TRANSCRIBE_CPP_COMMIT`, the
  `TRANSCRIBE_COMMIT` stamp in BUILD.bazel, and the submodule gitlink.
"""

import importlib.util
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
VENDOR = ROOT / "vendor/transcribe-cpp"
BUILD_RS = ROOT / "crates/transcribe-cpp-sys/build.rs"


def rust_string(literal):
    """Decode a Rust string literal body: escapes and line continuations."""
    out = []
    i = 0
    while i < len(literal):
        c = literal[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        nxt = literal[i + 1]
        if nxt == "\n":
            # A backslash at end of line skips the newline and the next
            # line's leading whitespace.
            i += 2
            while i < len(literal) and literal[i] in " \t\n":
                i += 1
            continue
        out.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\", "'": "'"}[nxt])
        i += 2
    return "".join(out)


def cargo_rewrites():
    text = BUILD_RS.read_text()
    block = re.search(r"const STOCK_GGML_REWRITES: &\[\(&str, &str\)\] = &\[(.*?)\n\];", text, re.S)
    if block is None:
        raise AssertionError("build.rs: STOCK_GGML_REWRITES was not found")
    strings = [rust_string(s) for s in re.findall(r'"((?:[^"\\]|\\.)*)"', block.group(1), re.S)]
    if len(strings) % 2:
        raise AssertionError("build.rs: STOCK_GGML_REWRITES has an odd number of strings")
    return list(zip(strings[0::2], strings[1::2]))


def python_rewrites():
    path = ROOT / "tools/scripts/transcribe_stock_ggml.py"
    spec = importlib.util.spec_from_file_location("transcribe_stock_ggml", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [tuple(pair) for pair in module.REWRITES]


def cmake_sources():
    """The add_library(transcribe ...) list, parsed the way build.rs parses it."""
    text = (VENDOR / "src/CMakeLists.txt").read_text()
    body = text[text.index("add_library(transcribe") + len("add_library(transcribe"):]
    sources = []
    for line in body.splitlines():
        line = line.split("#", 1)[0].strip()
        done = ")" in line
        line = line.split(")", 1)[0]
        sources.extend(line.split())
        if done:
            return sorted(sources)
    raise AssertionError("src/CMakeLists.txt: unterminated add_library(transcribe")


def bazel_sources():
    """What //:transcribe's glob plus //:transcribe_miniz compile, relative to src/."""
    src = VENDOR / "src"
    cpp = [p.relative_to(src).as_posix() for p in src.rglob("*.cpp")]
    return sorted(cpp + ["third_party/miniz/miniz.c"])


class TranscribeRewriteTests(unittest.TestCase):
    def test_cargo_and_bazel_apply_the_same_rewrites(self):
        cargo = cargo_rewrites()
        self.assertTrue(cargo, "build.rs lists no rewrite")
        self.assertEqual(cargo, python_rewrites())


@unittest.skipUnless((VENDOR / "src/CMakeLists.txt").is_file(), "vendor/transcribe-cpp not checked out")
class TranscribeSourceTests(unittest.TestCase):
    def test_notice_carries_upstream_license_texts(self):
        notice = (ROOT / "crates/transcribe-cpp-sys/NOTICE").read_bytes()
        for path in ("LICENSE", "src/third_party/miniz/LICENSE", "src/third_party/silero_vad/LICENSE"):
            with self.subTest(path=path):
                self.assertIn((VENDOR / path).read_bytes(), notice)

    def test_bazel_glob_matches_upstream_source_list(self):
        self.assertEqual(cmake_sources(), bazel_sources())

    def test_each_rewrite_matches_exactly_once(self):
        text = (VENDOR / "src/transcribe.cpp").read_text()
        for old, _ in python_rewrites():
            self.assertEqual(text.count(old), 1, old)


class TranscribeCommitTests(unittest.TestCase):
    def test_commit_stamps_match_the_gitlink(self):
        cargo = re.search(r'const TRANSCRIBE_CPP_COMMIT: &str = "([0-9a-f]{40})";', BUILD_RS.read_text())
        self.assertIsNotNone(cargo, "build.rs: TRANSCRIBE_CPP_COMMIT was not found")
        # BUILD.bazel spells the define as TRANSCRIBE_COMMIT=\\"<sha>\\" (two backslashes).
        bazel = re.search(r'TRANSCRIBE_COMMIT=\\\\"([0-9a-f]+)\\\\"', (ROOT / "BUILD.bazel").read_text())
        self.assertIsNotNone(bazel, "BUILD.bazel: the TRANSCRIBE_COMMIT stamp was not found")
        gitlink = subprocess.run(
            ["git", "ls-files", "-s", "vendor/transcribe-cpp"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.split()
        self.assertEqual(gitlink[0], "160000", "vendor/transcribe-cpp is not a submodule")
        self.assertEqual(cargo.group(1), gitlink[1])
        self.assertTrue(gitlink[1].startswith(bazel.group(1)), (bazel.group(1), gitlink[1]))


if __name__ == "__main__":
    unittest.main()

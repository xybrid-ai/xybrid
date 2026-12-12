#!/usr/bin/env python3
"""Fail when a registry telemetry label or the traffic token is read at build time.

Registry analytics labels (`ci=1`, the `binding`, a first-party `app` label)
and the `XYBRID_TRAFFIC_TOKEN` are read when the SDK runs, never when it or an
app is built. A value read at build time is compiled into the binary and
ships to every user of the build: a build machine's `XYBRID_CI=1` or traffic
token would then label real users' requests as Xybrid's own.

This check scans tracked sources for the build-time reads that carry such a
value into a build:

- Rust: `env!("…")`, `option_env!("…")`, and `cargo:rustc-env=…` in build
  scripts;
- Dart: `String.fromEnvironment`, `bool.fromEnvironment`, `int.fromEnvironment`
  and `bool.hasEnvironment`, and `--dart-define` in scripts and workflows;
- Gradle: `buildConfigField`, `resValue`, and environment reads in the build
  script (`System.getenv`, `providers.environmentVariable`).

A read is an error when the name it reads names a label or the token
(`XYBRID_TRAFFIC_TOKEN`, `XYBRID_CI`, `CI`, an app label, a binding), or when
it sits in a call that sets a label (`app_label(`, `appLabel:`, `binding(`,
`set_binding(`, …). The report names the file, line and variable, never the
line's text, so a value written next to a `--dart-define` is not echoed.

Usage:
    check_build_time_labels.py            # every git-tracked file
    check_build_time_labels.py PATH...    # these files or directories
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Variable or field names that carry a label or the token.
LABEL_NAME = re.compile(
    r"TRAFFIC_TOKEN|(?:^|_)CI$|APP_?LABEL|(?:^|_)BINDING(?:$|_)",
    re.IGNORECASE,
)

# Calls and named arguments that set a label: a build-time read inside one is
# an error whatever the variable is called. A call may open up to two lines
# before the read.
LABEL_SINK = re.compile(
    r"\b(?:app_label|appLabel|set_app_label|setAppLabel|binding|set_binding|"
    r"set_fallback_binding|with_binding|setBinding)\s*[:(]"
)
SINK_LOOKBEHIND = 2

RUST_READ = re.compile(r"\b(?:option_env|env)\s*!\s*\(\s*\"([^\"]+)\"")
RUST_BUILD_ENV = re.compile(r"cargo::?rustc-env=([A-Za-z0-9_]+)")
DART_READ = re.compile(
    r"\b(?:String|bool|int)\s*\.\s*(?:fromEnvironment|hasEnvironment)\s*\(\s*['\"]([^'\"]+)['\"]"
)
DART_DEFINE = re.compile(r"--dart-define(?:=|\s+)['\"]?([A-Za-z0-9_]+)=")
GRADLE_FIELD = re.compile(
    r"\b(?:buildConfigField|resValue)\b\s*\(?\s*['\"][^'\"]*['\"]\s*,\s*['\"]([^'\"]+)['\"]"
)
GRADLE_ENV = re.compile(
    r"\b(?:System\s*\.\s*getenv|environmentVariable)\s*\(\s*['\"]([^'\"]+)['\"]"
)

SCRIPT_SUFFIXES = (".sh", ".bash", ".yml", ".yaml", ".just", ".mk")
SCRIPT_NAMES = ("justfile", "Justfile", "Makefile")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    construct: str
    name: str
    reason: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.construct} reads {self.name!r} at build time ({self.reason})"


def patterns_for(path: str) -> list[tuple[str, re.Pattern[str]]]:
    """The build-time reads that apply to a file, by its name."""
    name = os.path.basename(path)
    if name.endswith(".rs"):
        found = [("env!/option_env!", RUST_READ)]
        if name == "build.rs":
            found.append(("cargo:rustc-env", RUST_BUILD_ENV))
        return found
    if name.endswith(".dart"):
        return [("Dart fromEnvironment", DART_READ)]
    if name.endswith((".gradle", ".gradle.kts")):
        return [
            ("Gradle buildConfigField/resValue", GRADLE_FIELD),
            ("Gradle build-script environment", GRADLE_ENV),
        ]
    if name.endswith(SCRIPT_SUFFIXES) or name in SCRIPT_NAMES:
        return [("--dart-define", DART_DEFINE)]
    return []


def inside_label_sink(before: str) -> bool:
    """Whether the end of `before` is still inside a label setter's argument.

    Finds the last setter in `before` and walks forward from it: the read is
    outside once the call's parentheses close, a statement ends (`;`), or a
    named argument (`appLabel:`) ends at a top-level comma.
    """
    sinks = list(LABEL_SINK.finditer(before))
    if not sinks:
        return False
    sink = sinks[-1]
    named = sink.group(0).endswith(":")
    depth = 0
    for char in before[sink.end():]:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                return False
        elif char == ";" or (char == "," and named and depth == 0):
            return False
    return True


def scan_text(path: str, text: str) -> list[Finding]:
    """Findings for one file's contents."""
    patterns = patterns_for(path)
    if not patterns:
        return []
    lines = text.splitlines()
    findings = []
    for index, line in enumerate(lines):
        for construct, pattern in patterns:
            for match in pattern.finditer(line):
                name = match.group(1)
                before = "\n".join(
                    lines[max(0, index - SINK_LOOKBEHIND) : index] + [line[: match.start()]]
                )
                if LABEL_NAME.search(name):
                    reason = "a label or traffic-token variable"
                elif inside_label_sink(before):
                    reason = "passed to a label setter"
                else:
                    continue
                findings.append(Finding(path, index + 1, construct, name, reason))
    return findings


def scan_file(path: Path, display: str) -> list[Finding]:
    if not patterns_for(display):
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return scan_text(display, text)


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout
    return [name for name in out.decode("utf-8", "replace").split("\0") if name]


def walk(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*") if p.is_file())


# The check's own self-test writes offending samples on purpose.
SELF = {"tools/scripts/check_build_time_labels.py", "tools/scripts/tests/test_check_build_time_labels.py"}


def main(argv: list[str]) -> int:
    findings: list[Finding] = []
    if argv:
        for arg in argv:
            for path in walk(Path(arg)):
                findings += scan_file(path, str(path))
    else:
        for name in tracked_files(REPO):
            if name not in SELF:
                findings += scan_file(REPO / name, name)

    if not findings:
        print("build-time labels: no registry label or traffic token is read at build time")
        return 0
    for finding in findings:
        print(f"error: {finding}", file=sys.stderr)
    print(
        "\nRegistry labels and XYBRID_TRAFFIC_TOKEN must be read at run time only: a value "
        "read at build time ships inside the binary and labels every user of the build. "
        "Pass an app label as a string literal; the SDK reads XYBRID_CI and the traffic "
        "token from the environment when it runs. See docs/telemetry/registry.md.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

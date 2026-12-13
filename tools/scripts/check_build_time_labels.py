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
- Gradle: `buildConfigField`, `resValue` (positional or named arguments), and
  environment reads in the build script (`System.getenv`,
  `providers.environmentVariable`).

A read is an error when the name it reads names a label or the token
(`XYBRID_TRAFFIC_TOKEN`, `XYBRID_CI`, `CI`, an app label, a binding), or when
it sits in a call that sets a label (`app_label(`, `appLabel:`, `binding(`,
`set_binding(`, …) or sets such a variable (`set_var("XYBRID_CI", …)`,
Gradle's `environment("XYBRID_TRAFFIC_TOKEN", …)`). Line breaks inside a call
don't hide a read: the check scans each file as a whole and reports the line
the read starts on.

An app label must also be a string literal where it is set
(`app_label("offlinegpt")`, `appLabel: 'offlinegpt'`). A variable could hold
a value read at build time anywhere in the program, so any other argument is
an error. Only the SDK's own plumbing, which passes the caller's label on,
may pass a plain variable (`LABEL_FORWARDERS`).

The report names the file, line and variable or setter, never the line's
text, so a value written next to a `--dart-define` is not echoed.

Usage:
    check_build_time_labels.py            # every git-tracked file
    check_build_time_labels.py PATH...    # these files or directories
"""

from __future__ import annotations

import bisect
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

# Calls that set an environment variable. With a label or token variable as
# the key (LABEL_NAME), the value is a label too: a sink like LABEL_SINK.
ENV_SETTER = re.compile(r"\b(?:set_var|environment)\s*\(\s*['\"]([^'\"\n]+)['\"]\s*,")

# Names in the reads below never span lines; the space around them may.
RUST_READ = re.compile(r"\b(?:option_env|env)\s*!\s*\(\s*\"([^\"\n]+)\"")
RUST_BUILD_ENV = re.compile(r"cargo::?rustc-env=([A-Za-z0-9_]+)")
DART_READ = re.compile(
    r"\b(?:String|bool|int)\s*\.\s*(?:fromEnvironment|hasEnvironment)\s*\(\s*['\"]([^'\"\n]+)['\"]"
)
DART_DEFINE = re.compile(r"--dart-define(?:=|\s+)['\"]?([A-Za-z0-9_]+)=")
GRADLE_FIELD = re.compile(
    r"\b(?:buildConfigField|resValue)\b\s*\(?\s*['\"][^'\"\n]*['\"]\s*,\s*['\"]([^'\"\n]+)['\"]"
)
# Kotlin DSL named arguments, in any order: `buildConfigField(type = "String",
# name = "XYBRID_CI", value = …)`.
GRADLE_NAMED_FIELD = re.compile(
    r"\b(?:buildConfigField|resValue)\s*\((?:[^()]|\([^()]*\))*?\bname\s*[=:]\s*['\"]([^'\"\n]+)['\"]"
)
GRADLE_ENV = re.compile(
    r"\b(?:System\s*\.\s*getenv|environmentVariable)\s*\(\s*['\"]([^'\"\n]+)['\"]"
)

# Where an app label is set, by language. Its argument must be a literal.
RUST_APP_LABEL_SINK = re.compile(r"\b(app_label|set_app_label)\s*\(")
DART_APP_LABEL_SINK = re.compile(r"\b(appLabel)\s*:|\b(setAppLabel)\s*\(")
# Text before a match that makes it a declaration, not a call: `fn
# app_label(`, `void setAppLabel(`, `Future<void> setAppLabel(`.
DECLARATION = re.compile(r"(?:\bfn|\bvoid|>)\s*$")
# A string literal, as Rust (optionally `.into()`, `.to_string()`,
# `.to_owned()` or `String::from(…)`) or Dart (optionally `const`) writes one.
# No escapes or `$` interpolation: a label needs neither.
STRING_LITERAL = re.compile(
    r"""(?:const\s+)?(?:'[^'\\$\n]*'|"[^"\\$\n]*")"""
    r"""(?:\s*\.\s*(?:into|to_string|to_owned)\s*\(\s*\))?"""
    r"""|String\s*::\s*from\s*\(\s*"[^"\\$\n]*"\s*\)"""
)
# `label: ` in front of a named argument, as in `setAppLabel(label: …)`.
NAMED_ARGUMENT = re.compile(r"^[A-Za-z_]\w*\s*:(?!:)\s*")
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")

# The SDK's own label plumbing: these files define the label setters and pass
# the caller's label on, so a plain variable is fine there. Everywhere else an
# app label must be a literal.
LABEL_FORWARDERS = (
    "crates/xybrid-sdk/src/lib.rs",
    "bindings/flutter/lib/src/xybrid.dart",
    "bindings/flutter/rust/src/api/sdk_client.rs",
    "bindings/flutter/rust/src/frb_generated.rs",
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
    not_literal: bool = False

    def __str__(self) -> str:
        if self.not_literal:
            return (
                f"{self.path}:{self.line}: {self.name} is not given a string literal "
                f"({self.reason})"
            )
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
            ("Gradle buildConfigField/resValue", GRADLE_NAMED_FIELD),
            ("Gradle build-script environment", GRADLE_ENV),
        ]
    if name.endswith(SCRIPT_SUFFIXES) or name in SCRIPT_NAMES:
        return [("--dart-define", DART_DEFINE)]
    return []


def inside_label_sink(before: str) -> bool:
    """Whether the end of `before` is still inside a label setter's argument.

    Finds the last setter in `before`, a label setter or an environment
    setter with a label key, and walks forward from it: the read is outside
    once the call's parentheses close, a statement ends (`;`), or a named
    argument (`appLabel:`) ends at a top-level comma.
    """
    sinks = list(LABEL_SINK.finditer(before)) + [
        setter for setter in ENV_SETTER.finditer(before) if LABEL_NAME.search(setter.group(1))
    ]
    if not sinks:
        return False
    sink = max(sinks, key=lambda found: found.end())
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


def line_starts(text: str) -> list[int]:
    """The offset where each line of `text` starts."""
    return [0] + [match.end() for match in re.finditer(r"\n", text)]


def line_index(starts: list[int], offset: int) -> int:
    """The 0-based line holding `offset`."""
    return bisect.bisect_right(starts, offset) - 1


def in_line_comment(prefix: str) -> bool:
    """Whether a `//` comment starts in `prefix`, one line up to a match."""
    quote = None
    escaped = False
    for index, char in enumerate(prefix):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif prefix.startswith("//", index):
            return True
    return False


def call_argument(text: str, start: int, quotes: str) -> tuple[str, int]:
    """The argument that starts at `start`, and where it ends.

    It ends at a top-level comma or semicolon, or at the bracket that closes
    the call. Brackets and commas inside `quotes` strings don't count.
    """
    depth = 0
    quote = None
    index = start
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = None
        elif char in quotes:
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and char in ",;":
            break
        index += 1
    return text[start:index].strip(), index


def is_label_forwarder(path: str) -> bool:
    normalized = path.replace(os.sep, "/")
    return any(normalized == name or normalized.endswith("/" + name) for name in LABEL_FORWARDERS)


def non_literal_app_labels(
    path: str, text: str, starts: list[int], reads: list[int]
) -> list[Finding]:
    """App labels set from anything but a string literal.

    `reads` holds the offsets of build-time reads already reported, so a read
    passed straight to a setter is reported once.
    """
    if path.endswith(".rs"):
        sink, quotes = RUST_APP_LABEL_SINK, '"'
    elif path.endswith(".dart"):
        sink, quotes = DART_APP_LABEL_SINK, "'\""
    else:
        return []
    forwarder = is_label_forwarder(path)
    findings = []
    for match in sink.finditer(text):
        index = line_index(starts, match.start())
        prefix = text[starts[index] : match.start()]
        if DECLARATION.search(prefix) or in_line_comment(prefix):
            continue
        argument, end = call_argument(text, match.end(), quotes)
        if match.group(0).endswith("("):
            argument = NAMED_ARGUMENT.sub("", argument, count=1)
        if not argument or STRING_LITERAL.fullmatch(argument):
            continue
        if forwarder and IDENTIFIER.fullmatch(argument):
            continue
        if any(match.end() <= read < end for read in reads):
            continue
        setter = next(group for group in match.groups() if group)
        findings.append(
            Finding(
                path,
                index + 1,
                "app label",
                setter,
                "an app label must be a string literal, so no value read at build time can reach it",
                not_literal=True,
            )
        )
    return findings


def scan_text(path: str, text: str) -> list[Finding]:
    """Findings for one file's contents."""
    patterns = patterns_for(path)
    if not patterns:
        return []
    starts = line_starts(text)
    findings = []
    reads = []
    seen = set()
    for construct, pattern in patterns:
        for match in pattern.finditer(text):
            name = match.group(1)
            index = line_index(starts, match.start())
            if (index, name) in seen:
                continue
            before = text[starts[max(0, index - SINK_LOOKBEHIND)] : match.start()]
            if LABEL_NAME.search(name):
                reason = "a label or traffic-token variable"
            elif inside_label_sink(before):
                reason = "passed to a label setter or label variable"
            else:
                continue
            seen.add((index, name))
            reads.append(match.start())
            findings.append(Finding(path, index + 1, construct, name, reason))
    findings += non_literal_app_labels(path, text, starts, reads)
    return sorted(findings, key=lambda finding: finding.line)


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

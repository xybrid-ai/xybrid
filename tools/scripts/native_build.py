#!/usr/bin/env python3
"""Read, validate and resolve crates/llama-cpp-sys/native-build.json.

The definition is the reviewed record of how xybrid builds llama.cpp: the
static archives a build links, in link order, which of them upstream installs
and which xybrid stages itself, the CMake options every build shares, the
system libraries upstream links, and the published platform matrix. Cargo's
build script reads it through crates/llama-cpp-sys/native_build.rs and Bazel
through //bazel:llama.bzl; this module reads and validates it for the
prebuilt publisher, the release readiness check and the decision conformance
stager, and native_build_drift.py compares it with upstream's own CMake link
model.

A profile is the definition resolved for one OS and one set of features:

* cmake: every option for that OS, in definition order, each feature option
  set ON or OFF
* archives: the archives whose required features are all enabled, in link
  order, named by the platform's toolchain
* system_libraries: the system libraries upstream links on that OS
* external_builds: the ExternalProject steps upstream runs

A published slice's features are its feature set's plus those its OS implies
for Cargo (Metal and Accelerate on Apple).

Commands:

  sha256                     print the definition's SHA-256
  matrix                     print the published (target, feature set) pairs
  archives TARGET SET        print a slice's archive file names
  check-slice DIR TARGET SET fail unless DIR/lib or DIR/lib64 holds each of the
                             slice's archives as a static archive whose first
                             member is whole, and DIR/include exists
  profiles [--check FILE]    print every published profile as JSON, or fail when
                             FILE differs from it
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
DEFINITION = ROOT / "crates/llama-cpp-sys/native-build.json"
# Every published profile, which build.rs's reader is tested against
# (crates/llama-cpp-sys/tests/native_build.rs).
PROFILES = ROOT / "crates/llama-cpp-sys/tests/native-build-profiles.json"
SCHEMA = 1
OSES = ("android", "ios", "linux", "macos", "windows")
INSTALL_KINDS = ("upstream", "stage")
# The first bytes of every static archive, MSVC's .lib included.
ARCHIVE_MAGIC = b"!<arch>\n"
# Each member starts with a header of this size: name, mtime, uid, gid,
# mode, the member's size in ASCII decimal at bytes 48-58, then "`\n".
MEMBER_HEADER = 60


class DefinitionError(ValueError):
    """The definition is malformed, or a request names something it lacks."""


@dataclass(frozen=True)
class CMakeOption:
    name: str
    value: str | None
    feature: str | None
    os: tuple[str, ...] | None


@dataclass(frozen=True)
class Archive:
    name: str
    requires: tuple[str, ...]
    ggml: bool
    build_dir: str
    install: str
    # The file stem CMake links when the archive is no target of the tree,
    # such as one an ExternalProject builds.
    imported: str | None

    @property
    def staged(self) -> bool:
        return self.install == "stage"


@dataclass(frozen=True)
class SystemLibrary:
    kind: str  # "dylib" or "framework"
    name: str
    requires: tuple[str, ...]
    os: tuple[str, ...] | None
    # Linked on some hosts only, such as Threads::Threads, which is empty on
    # glibc 2.34 and later. The drift check accepts it either way.
    optional: bool

    @property
    def link(self) -> str:
        """The library as `kind=name`, the form `cargo:rustc-link-lib` takes."""
        return f"{self.kind}={self.name}"


@dataclass(frozen=True)
class ExternalBuild:
    name: str
    requires: tuple[str, ...]


@dataclass(frozen=True)
class FeatureSet:
    name: str
    features: tuple[str, ...]
    os: tuple[str, ...] | None


@dataclass(frozen=True)
class Platform:
    target: str
    os: str
    archive_names: str
    publish: tuple[str, ...]
    # The features Bazel's //:llama builds for this platform; None when Bazel
    # does not build llama.cpp for it.
    bazel: tuple[str, ...] | None


@dataclass(frozen=True)
class Definition:
    path: Path
    sha256: str
    features: tuple[str, ...]
    cmake: tuple[CMakeOption, ...]
    archives: tuple[Archive, ...]
    system_libraries: tuple[SystemLibrary, ...]
    external_builds: tuple[ExternalBuild, ...]
    feature_sets: dict[str, FeatureSet]
    implied_features: dict[str, tuple[str, ...]]
    archive_names: dict[str, dict[str, str]]
    platforms: dict[str, Platform]

    def archive(self, name: str) -> Archive:
        for archive in self.archives:
            if archive.name == name:
                return archive
        raise DefinitionError(f"no archive named {name!r}")


@dataclass(frozen=True)
class ResolvedArchive:
    name: str
    # Its file name under the toolchain's naming rule: what consumers link.
    file: str
    # The file llama.cpp's build tree holds, in build_dir; it differs from
    # `file` for an imported archive.
    build_file: str
    build_dir: str
    staged: bool
    ggml: bool
    imported: str | None


@dataclass(frozen=True)
class Profile:
    os: str
    features: tuple[str, ...]
    cmake: tuple[tuple[str, str], ...]
    archives: tuple[ResolvedArchive, ...]
    system_libraries: tuple[SystemLibrary, ...]
    external_builds: tuple[str, ...]

    @property
    def files(self) -> list[str]:
        return [archive.file for archive in self.archives]

    @property
    def ggml_link(self) -> list[str]:
        """What a consumer of the shared ggml links after itself, in order."""
        return [f"static={archive.name}" for archive in self.archives if archive.ggml] + [
            library.link for library in self.system_libraries
        ]


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def _fail(where: str, message: str) -> DefinitionError:
    return DefinitionError(f"{where}: {message}")


def _record(value: Any, where: str, allowed: Iterable[str], required: Iterable[str] = ()) -> dict:
    """A JSON object with known keys, any of which may carry a `note`."""
    if not isinstance(value, dict):
        raise _fail(where, "expected an object")
    unknown = sorted(set(value) - set(allowed) - {"note"})
    if unknown:
        raise _fail(where, f"unknown keys {unknown}")
    missing = [key for key in required if key not in value]
    if missing:
        raise _fail(where, f"missing keys {missing}")
    if "note" in value:
        _string(value["note"], f"{where}.note")
    return value


def _mapping(value: Any, where: str) -> dict:
    """A JSON object whose keys the definition names, such as target triples."""
    if not isinstance(value, dict) or not value:
        raise _fail(where, "expected a non-empty object")
    for key in value:
        _string(key, where)
    return value


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise _fail(where, "expected a non-empty string without surrounding spaces")
    return value


def _strings(value: Any, where: str, allowed: Iterable[str] | None = None) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise _fail(where, "expected a list of strings")
    items = tuple(_string(item, where) for item in value)
    if len(set(items)) != len(items):
        raise _fail(where, "lists a value twice")
    if allowed is not None:
        allowed = set(allowed)
        unknown = [item for item in items if item not in allowed]
        if unknown:
            raise _fail(where, f"unknown values {unknown}")
    return items


def _bool(entry: dict, key: str, where: str) -> bool:
    value = entry.get(key, False)
    if not isinstance(value, bool):
        raise _fail(where, f"{key} must be true or false")
    return value


def _oses(entry: dict, where: str) -> tuple[str, ...] | None:
    if "os" not in entry:
        return None
    oses = _strings(entry["os"], f"{where}.os", OSES)
    if not oses:
        raise _fail(f"{where}.os", "must not be empty; leave it out to mean every OS")
    return oses


def triple_os(target: str) -> str:
    """The OS of a target triple, as Cargo's CARGO_CFG_TARGET_OS names it."""
    if "android" in target:
        return "android"
    if "apple-ios" in target:
        return "ios"
    if "apple-darwin" in target:
        return "macos"
    if "windows" in target:
        return "windows"
    return "linux"


def triple_naming(target: str) -> str:
    """The archive naming rule build.rs derives for a triple it does not find listed."""
    if target.endswith("-msvc"):
        return "msvc"
    if "windows" in target:
        return "mingw"
    return "unix"


def _unique(names: list[str], where: str) -> None:
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise _fail(where, f"names {duplicates} more than once")


def parse(text: bytes, path: Path = DEFINITION) -> Definition:
    """Parse and validate a definition. Raises DefinitionError on any problem."""
    try:
        raw = json.loads(text)
    except ValueError as error:
        raise DefinitionError(f"{path}: not valid JSON: {error}") from error
    raw = _record(raw, "definition", (
        "schema", "notes", "features", "cmake", "archives", "system_libraries",
        "external_builds", "feature_sets", "implied_features", "archive_names", "platforms",
    ), ("schema", "features", "cmake", "archives", "system_libraries", "feature_sets",
        "archive_names", "platforms"))
    if raw["schema"] != SCHEMA:
        raise _fail("schema", f"this reader understands schema {SCHEMA}, not {raw['schema']!r}")
    _strings(raw.get("notes", []), "notes")

    features = tuple(_mapping(raw["features"], "features"))
    for name, description in raw["features"].items():
        _string(description, f"features.{name}")

    cmake = []
    if not isinstance(raw["cmake"], list):
        raise _fail("cmake", "expected a list")
    for index, entry in enumerate(raw["cmake"]):
        where = f"cmake[{index}]"
        entry = _record(entry, where, ("name", "value", "feature", "os"), ("name",))
        if ("value" in entry) == ("feature" in entry):
            raise _fail(where, "set exactly one of value and feature")
        feature = _string(entry["feature"], f"{where}.feature") if "feature" in entry else None
        if feature is not None and feature not in features:
            raise _fail(where, f"unknown feature {feature!r}")
        value = _string(entry["value"], f"{where}.value") if "value" in entry else None
        cmake.append(CMakeOption(_string(entry["name"], f"{where}.name"), value, feature, _oses(entry, where)))
    _unique([option.name for option in cmake], "cmake")

    archives = []
    if not isinstance(raw["archives"], list) or not raw["archives"]:
        raise _fail("archives", "expected a non-empty list")
    for index, entry in enumerate(raw["archives"]):
        where = f"archives[{index}]"
        entry = _record(entry, where, ("name", "requires", "ggml", "build_dir", "install", "imported"),
                        ("name", "build_dir", "install"))
        name = _string(entry["name"], f"{where}.name")
        if not all(character.isalnum() or character in "-_" for character in name):
            raise _fail(where, "name may only hold letters, digits, - and _")
        if entry["install"] not in INSTALL_KINDS:
            raise _fail(where, f"install must be one of {list(INSTALL_KINDS)}")
        build_dir = _string(entry["build_dir"], f"{where}.build_dir")
        if build_dir.startswith("/") or "\\" in build_dir or ".." in build_dir.split("/"):
            raise _fail(where, "build_dir must be a relative path inside the build tree")
        if PurePosixPath(build_dir).as_posix() != build_dir:
            # One spelling per directory: the drift check compares it as text.
            raise _fail(where, f"build_dir must be written {PurePosixPath(build_dir).as_posix()!r}")
        imported = _string(entry["imported"], f"{where}.imported") if "imported" in entry else None
        archives.append(Archive(
            name, _strings(entry.get("requires", []), f"{where}.requires", features),
            _bool(entry, "ggml", where), build_dir, entry["install"], imported,
        ))
    _unique([archive.name for archive in archives], "archives")

    system_libraries = []
    if not isinstance(raw["system_libraries"], list):
        raise _fail("system_libraries", "expected a list")
    for index, entry in enumerate(raw["system_libraries"]):
        where = f"system_libraries[{index}]"
        entry = _record(entry, where, ("name", "framework", "requires", "os", "optional"))
        if ("name" in entry) == ("framework" in entry):
            raise _fail(where, "set exactly one of name and framework")
        kind = "framework" if "framework" in entry else "dylib"
        system_libraries.append(SystemLibrary(
            kind, _string(entry[kind if kind == "framework" else "name"], where),
            _strings(entry.get("requires", []), f"{where}.requires", features),
            _oses(entry, where), _bool(entry, "optional", where),
        ))
    _unique([library.link for library in system_libraries], "system_libraries")

    external_builds = []
    if not isinstance(raw.get("external_builds", []), list):
        raise _fail("external_builds", "expected a list")
    for index, entry in enumerate(raw.get("external_builds", [])):
        where = f"external_builds[{index}]"
        entry = _record(entry, where, ("name", "requires"), ("name",))
        external_builds.append(ExternalBuild(
            _string(entry["name"], f"{where}.name"),
            _strings(entry.get("requires", []), f"{where}.requires", features),
        ))
    _unique([build.name for build in external_builds], "external_builds")

    feature_sets = {}
    for name, entry in _mapping(raw["feature_sets"], "feature_sets").items():
        where = f"feature_sets.{name}"
        entry = _record(entry, where, ("features", "os"), ("features",))
        feature_sets[name] = FeatureSet(name, _strings(entry["features"], f"{where}.features", features),
                                        _oses(entry, where))
    if "base" not in feature_sets or feature_sets["base"].features or feature_sets["base"].os:
        raise _fail("feature_sets", "must define `base`, with no features, on every OS")

    implied = {}
    for os_name, entry in raw.get("implied_features", {}).items():
        if os_name not in OSES:
            raise _fail("implied_features", f"unknown OS {os_name!r}")
        implied[os_name] = _strings(entry, f"implied_features.{os_name}", features)

    naming = {}
    for key, entry in _mapping(raw["archive_names"], "archive_names").items():
        where = f"archive_names.{key}"
        entry = _record(entry, where, ("default", "ggml"), ("default",))
        rule = {scope: _string(pattern, f"{where}.{scope}") for scope, pattern in entry.items() if scope != "note"}
        for scope, pattern in rule.items():
            if pattern.count("{name}") != 1:
                raise _fail(f"{where}.{scope}", "must contain {name} exactly once")
        naming[key] = rule
    if "unix" not in naming:
        raise _fail("archive_names", "must define `unix`")

    platforms = {}
    for target, entry in _mapping(raw["platforms"], "platforms").items():
        where = f"platforms.{target}"
        entry = _record(entry, where, ("os", "archive_names", "publish", "bazel"), ("os",))
        os_name = entry["os"]
        if os_name not in OSES:
            raise _fail(where, f"os must be one of {list(OSES)}")
        names_key = entry.get("archive_names", "unix")
        if names_key not in naming:
            raise _fail(where, f"unknown archive_names {names_key!r}")
        # build.rs takes the OS from Cargo and derives the naming of a triple
        # it does not find listed, so both must follow from the triple.
        if os_name != triple_os(target):
            raise _fail(where, f"os {os_name!r} is not the triple's OS, {triple_os(target)!r}")
        if names_key != triple_naming(target):
            raise _fail(where, f"archive_names {names_key!r} is not the triple's, {triple_naming(target)!r}")
        publish = _strings(entry.get("publish", []), f"{where}.publish", feature_sets)
        for feature_set in publish:
            allowed = feature_sets[feature_set].os
            if allowed is not None and os_name not in allowed:
                raise _fail(where, f"publishes {feature_set!r}, which {os_name} does not support")
        bazel = _strings(entry["bazel"], f"{where}.bazel", features) if "bazel" in entry else None
        platforms[target] = Platform(target, os_name, names_key, publish, bazel)

    return Definition(
        path=path,
        sha256=hashlib.sha256(text).hexdigest(),
        features=features,
        cmake=tuple(cmake),
        archives=tuple(archives),
        system_libraries=tuple(system_libraries),
        external_builds=tuple(external_builds),
        feature_sets=feature_sets,
        implied_features=implied,
        archive_names=naming,
        platforms=platforms,
    )


def load(path: Path = DEFINITION) -> Definition:
    return parse(path.read_bytes(), path)


# --------------------------------------------------------------------------
# Resolution: an OS and a set of features to what a build configures, links
# and stages. Every rule is a filter over the definition, in its order.
# crates/llama-cpp-sys/native_build.rs implements the same rules for Cargo,
# //bazel:llama.bzl for Bazel; Python and Rust are both checked against the
# published profiles in PROFILES.
# --------------------------------------------------------------------------

def archive_file(definition: Definition, archive: Archive, names: str = "unix", stem: str | None = None) -> str:
    """An archive's file name under a toolchain's naming rule (`unix`, `msvc`, `mingw`)."""
    rule = definition.archive_names[names]
    pattern = rule.get("ggml", rule["default"]) if archive.ggml else rule["default"]
    return pattern.replace("{name}", stem or archive.name)


def _enabled(requires: Iterable[str], features: set[str]) -> bool:
    return set(requires) <= features


def resolve(definition: Definition, os_name: str, features: Iterable[str], names: str = "unix") -> Profile:
    """The definition resolved for one OS and an explicit set of features."""
    features = set(features)
    unknown = features - set(definition.features)
    if unknown:
        raise DefinitionError(f"unknown features {sorted(unknown)}")
    if os_name not in OSES:
        raise DefinitionError(f"unknown OS {os_name!r}")
    cmake = tuple(
        (option.name, option.value if option.value is not None
         else ("ON" if option.feature in features else "OFF"))
        for option in definition.cmake
        if option.os is None or os_name in option.os
    )
    archives = tuple(
        ResolvedArchive(archive.name, archive_file(definition, archive, names),
                        archive_file(definition, archive, names, archive.imported), archive.build_dir,
                        archive.staged, archive.ggml, archive.imported)
        for archive in definition.archives
        if _enabled(archive.requires, features)
    )
    system = tuple(
        library for library in definition.system_libraries
        if _enabled(library.requires, features) and (library.os is None or os_name in library.os)
    )
    external = tuple(build.name for build in definition.external_builds if _enabled(build.requires, features))
    ordered = tuple(feature for feature in definition.features if feature in features)
    return Profile(os_name, ordered, cmake, archives, system, external)


def feature_set_features(definition: Definition, os_name: str, feature_set: str) -> tuple[str, ...]:
    """A feature set's features plus those its OS implies (Cargo and published slices)."""
    if feature_set not in definition.feature_sets:
        raise DefinitionError(f"unknown feature set {feature_set!r}")
    entry = definition.feature_sets[feature_set]
    if entry.os is not None and os_name not in entry.os:
        raise DefinitionError(f"feature set {feature_set!r} is not supported on {os_name}")
    implied = definition.implied_features.get(os_name, ())
    return tuple(feature for feature in definition.features if feature in set(entry.features) | set(implied))


def platform(definition: Definition, target: str) -> Platform:
    if target not in definition.platforms:
        raise DefinitionError(f"{target} is not a platform in {definition.path.name}")
    return definition.platforms[target]


def published_profile(definition: Definition, target: str, feature_set: str) -> Profile:
    """The profile of one published slice."""
    if feature_set not in platform(definition, target).publish:
        raise DefinitionError(f"{target} publishes no {feature_set!r} slice")
    return slice_profile(definition, target, feature_set)


def publish_matrix(definition: Definition) -> list[tuple[str, str]]:
    """Every published (target, feature set) pair, sorted."""
    return sorted((target, feature_set)
                  for target, entry in definition.platforms.items()
                  for feature_set in entry.publish)


def profiles_document(definition: Definition) -> dict:
    """Every published profile: the table build.rs's reader is tested against."""
    rows = []
    for target, feature_set in publish_matrix(definition):
        profile = published_profile(definition, target, feature_set)
        rows.append({
            "target": target,
            "feature_set": feature_set,
            "features": list(profile.features),
            "cmake": dict(profile.cmake),
            "archives": profile.files,
            "staged": [archive.file for archive in profile.archives if archive.staged],
            "ggml_link": profile.ggml_link,
        })
    return {
        "generated_by": "python3 tools/scripts/native_build.py profiles",
        "definition_sha256": definition.sha256,
        "profiles": rows,
    }


def render(document: dict) -> str:
    """JSON with one line per profile field, so a definition change diffs by field."""
    lines = ["{"]
    for key in ("generated_by", "definition_sha256"):
        lines.append(f"  {json.dumps(key)}: {json.dumps(document[key])},")
    lines.append('  "profiles": [')
    for index, profile in enumerate(document["profiles"]):
        fields = [f"      {json.dumps(key)}: {json.dumps(value)}" for key, value in profile.items()]
        closing = "    }," if index < len(document["profiles"]) - 1 else "    }"
        lines += ["    {", ",\n".join(fields), closing]
    lines += ["  ]", "}"]
    return "\n".join(lines) + "\n"


def slice_profile(definition: Definition, target: str, feature_set: str) -> Profile:
    """The profile of a prebuilt slice: a listed target and a feature set its OS supports."""
    entry = platform(definition, target)
    features = feature_set_features(definition, entry.os, feature_set)
    return resolve(definition, entry.os, features, entry.archive_names)


def slice_problems(definition: Definition, directory: Path, target: str, feature_set: str) -> list[str]:
    """Why a prebuilt slice directory cannot be published or linked; empty when complete."""
    profile = slice_profile(definition, target, feature_set)
    problems = []
    if not (directory / "include").is_dir():
        problems.append("no include/ directory")
    for name in profile.files:
        present = [directory / sub / name for sub in ("lib", "lib64") if (directory / sub / name).is_file()]
        if not present:
            problems.append(f"required archive {name} is missing")
        elif present[0].stat().st_size == 0:
            problems.append(f"required archive {name} is empty")
        else:
            with present[0].open("rb") as stream:
                head = stream.read(len(ARCHIVE_MAGIC) + MEMBER_HEADER)
            if not head.startswith(ARCHIVE_MAGIC):
                problems.append(f"required archive {name} is not a static archive")
            elif not _first_member_fits(head, present[0].stat().st_size):
                problems.append(f"required archive {name} holds no members")
    return problems


def _first_member_fits(head: bytes, size: int) -> bool:
    """Whether an archive's first member header is whole and its member ends inside the file."""
    header = head[len(ARCHIVE_MAGIC):]
    if len(header) != MEMBER_HEADER or header[58:] != b"`\n":
        return False
    digits = header[48:58].strip()
    return digits.isdigit() and len(head) + int(digits) <= size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--definition", type=Path, default=DEFINITION)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sha256")
    commands.add_parser("matrix")
    command = commands.add_parser("archives")
    command.add_argument("target")
    command.add_argument("feature_set")
    command = commands.add_parser("check-slice")
    command.add_argument("directory", type=Path)
    command.add_argument("target")
    command.add_argument("feature_set")
    command = commands.add_parser("profiles")
    command.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    try:
        definition = load(args.definition)
        if args.command == "sha256":
            print(definition.sha256)
        elif args.command == "matrix":
            for target, feature_set in publish_matrix(definition):
                print(target, feature_set)
        elif args.command == "archives":
            print("\n".join(slice_profile(definition, args.target, args.feature_set).files))
        elif args.command == "check-slice":
            problems = slice_problems(definition, args.directory, args.target, args.feature_set)
            for problem in problems:
                print(f"native_build: {args.target} {args.feature_set}: {problem}", file=sys.stderr)
            return 1 if problems else 0
        elif args.command == "profiles":
            text = render(profiles_document(definition))
            if args.check is None:
                sys.stdout.write(text)
            elif not args.check.is_file() or args.check.read_text() != text:
                print(f"native_build: {args.check} is stale; regenerate it with "
                      f"`python3 tools/scripts/native_build.py profiles > {args.check}`", file=sys.stderr)
                return 1
    except (DefinitionError, OSError) as error:
        print(f"native_build: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Fetch and privately stage one pinned Phonon/Kitten speech engine before native builds."""

from __future__ import annotations

import sys

# Check before importing verifier dependencies or touching any private inputs.
# In particular, hashlib.file_digest is only available starting in Python 3.11.
if sys.version_info < (3, 11):
    print(
        "zzz-pull: Python 3.11+ is required "
        f"(found {sys.version_info[0]}.{sys.version_info[1]}); "
        "invoke this tool with Python 3.11+ or set XYBRID_ZZZ_PYTHON for Cargo builds",
        file=sys.stderr,
    )
    raise SystemExit(1)

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MANIFEST = Path(__file__).resolve().with_name("natives-manifest.json")
DEFAULT_ROOT = Path.home() / ".cache/xybrid/zzz"
PROFILE = "phonon-kitten-tts2"
MODELS = ["phonon", "kitten-tts2"]
APIS = {"zzz_embed": 1}
HEADERS = ["include/zzz_embed.h"]
STAGED_ARCHIVE = ".pinned-archive.tar.gz"
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_PAYLOAD_BYTES = 256 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
CHUNK_BYTES = 1024 * 1024
SCHEMA4_RELEASE_TAG = "v0.1.0-rc.8"
FROZEN_RELEASE_TAGS = {f"v0.1.0-rc.{number}" for number in range(1, 9)}
# Immutable schema-5 contract. A change to any notice byte requires a new
# receipt schema, not a receipt or manifest that blesses its own replacement.
SCHEMA5_NOTICE_FILES = {
    "LICENSES/Go-BSD-3-Clause.txt": "2d36597f7117c38b006835ae7f537487207d8ec407aa9d9980794b2030cbc067",
    "LICENSES/KittenTTS-APACHE-2.0.txt": "787aa312b93eee80b636f35652469df29efdb7582239d6a9c088467555a3c7fd",
    "LICENSES/LLVM-compiler-rt.txt": "1a8f1058753f1ba890de984e48f0242a3a5c29a6a8f2ed9fd813f36985387e8d",
    "LICENSES/PrismML-llama-MIT.txt": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
    "LICENSES/Zig-MIT.txt": "5c537d6853e005298a285d508cff9ac7192cea23576c840d485b2b586a7ff177",
    "LICENSES/compiler-rt-release_80.txt": "dd27f8c290bcdc8368549cd7cd98710a9dbdc34122f2e096a1edb97824ed4148",
    "LICENSES/musl-COPYRIGHT.txt": "f9bc4423732350eb0b3f7ed7e91d530298476f8fec0c6c427a1c04ade22655af",
    "LICENSES/musl-math-NOTICES.txt": "84cdee129cf7ea3d37731292a0b41bebe53d370b3206859b2748df9050fc6da5",
    "LICENSES/xn-APACHE-2.0.txt": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "LICENSES/xn-MIT.txt": "23f18e03dc49df91622fe2a76176497404e46ced8a715d9d2b67a7446571cca3",
    "LICENSES/xn-ptts-APACHE-2.0.txt": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "LICENSES/xn-ptts-MIT.txt": "23f18e03dc49df91622fe2a76176497404e46ced8a715d9d2b67a7446571cca3",
    "RUNTIME_TERMS.md": "6efce1cf8639bb04218b01a3fe69ae5fcc0ad31befb6fbaf271c6fe9e7d4ff93",
    "THIRD_PARTY_NOTICES.md": "cbf1b58004ae71c11e7ddda97a116d255118641bf81ffacd25ad837a26be6bab",
}
WINDOWS_TARGET = "x86_64-pc-windows-msvc"
WINDOWS_RESOLVED = "x86_64-windows.win10...win11_dt-msvc"
ZIG_TARGETS = {
    WINDOWS_TARGET: "x86_64-windows-msvc",
    "aarch64-apple-darwin": "aarch64-macos-none",
    "aarch64-apple-ios": "aarch64-ios-none",
    "aarch64-apple-ios-sim": "aarch64-ios-simulator",
    "aarch64-linux-android": "aarch64-linux-android",
    "aarch64-unknown-linux-gnu": "aarch64-linux-gnu",
    "x86_64-unknown-linux-gnu": "x86_64-linux-gnu",
}
# The engine release's slice name for each Rust target; a pin's slice and archive name use it.
SLICES = {
    WINDOWS_TARGET: "windows-x86_64",
    "aarch64-apple-darwin": "macos-arm64",
    "aarch64-apple-ios": "ios-arm64",
    "aarch64-apple-ios-sim": "ios-arm64-simulator",
    "aarch64-linux-android": "android-arm64",
    "aarch64-unknown-linux-gnu": "linux-arm64",
    "x86_64-unknown-linux-gnu": "linux-x86_64",
}
# Targets added with schema 5 (pinned from rc.9). Frozen rc.8 has no such archives.
# Mirrors the engine release slice contract; these are requirements, not pins.
NEW_TARGET_CONTRACTS = {
    WINDOWS_TARGET: (
        "windows-x86_64", "x86_64_v3", "win10", ["ntdll", "kernel32", "msvcrt"]
    ),
    "aarch64-apple-ios": ("ios-arm64", "baseline", "16.0", ["System"]),
    "aarch64-apple-ios-sim": (
        "ios-arm64-simulator", "baseline", "16.0", ["System"]
    ),
    "aarch64-unknown-linux-gnu": (
        "linux-arm64", "baseline", "glibc-2.28", ["c", "m", "pthread", "dl"]
    ),
}


class StageError(ValueError):
    """An error safe to display without private paths, API bodies or receipts."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise StageError(message)


def expect(record: dict, key: str, value: object, label: str) -> None:
    # JSON comparison also distinguishes true from 1, including nested API versions.
    require(
        key in record
        and json.dumps(record[key], sort_keys=True)
        == json.dumps(value, sort_keys=True),
        f"{label} mismatch: {key}",
    )


def json_object(data: bytes, label: str) -> dict:
    try:
        result = json.loads(data)
    except (ValueError, UnicodeError):
        raise StageError(f"invalid {label}") from None
    require(isinstance(result, dict), f"invalid {label}")
    return result


@dataclass(frozen=True)
class Pin:
    release_tag: str
    entry: dict

    @property
    def notices(self) -> dict[str, str]:
        return self.entry.get("notice_files", {})

    @property
    def files(self) -> set[str]:
        return {
            self.entry["library"],
            *self.entry["headers"],
            "RECEIPT.json",
            "share/zzz_embed.json",
            *self.notices,
        }

    @property
    def directories(self) -> set[str]:
        return {"lib", "include", "share"} | ({"LICENSES"} if self.notices else set())

    @property
    def key(self) -> tuple[str, ...]:
        return (self.release_tag, self.entry["target"], PROFILE, self.entry["sha256"])


def select_pin(target: str, manifest: Path = DEFAULT_MANIFEST) -> Pin:
    """The target's pin from the manifest file."""
    require(target in ZIG_TARGETS, "unsupported zzz target")
    return select_pin_from(target, json_object(manifest.read_bytes(), "engine manifest"))


def select_pin_from(target: str, data: dict) -> Pin:
    """The target's pin from a parsed manifest, so one read can validate every row."""
    require(target in ZIG_TARGETS, "unsupported zzz target")
    # The manifest is public: it pins archives by checksum and names nothing
    # about where the engine is built. The archive checksum already fixes the
    # receipt bytes, so a source pin here would add no safety.
    require(
        set(data) == {"schema_version", "engine", "release_tag", "archives"},
        "unexpected engine manifest keys",
    )
    expect(data, "schema_version", 1, "manifest")
    expect(data, "engine", "zzz", "manifest")
    tag = data.get("release_tag")
    require(
        isinstance(tag, str)
        and re.fullmatch(r"v\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?", tag),
        "invalid release tag",
    )
    entries = data.get("archives")
    require(
        isinstance(entries, list) and all(isinstance(e, dict) for e in entries),
        "invalid archive pins",
    )
    matches = [
        e for e in entries if e.get("target") == target and e.get("profile") == PROFILE
    ]
    require(len(matches) == 1, "missing or duplicate target/profile pin")
    entry = matches[0]
    for field, value in {
        "profile": PROFILE,
        "models": MODELS,
        "backend": "cpu",
        "apis": APIS,
        "library": "lib/zzz_embed.lib" if target == WINDOWS_TARGET else "lib/libzzz_embed.a",
        "headers": HEADERS,
    }.items():
        expect(entry, field, value, "pin")
    schema = entry.get("receipt_schema")
    require(type(schema) is int and schema in (4, 5), "pin mismatch: receipt_schema")
    if schema == 4:
        require(tag == SCHEMA4_RELEASE_TAG, "schema 4 requires the frozen rc.8 release")
        require(target not in NEW_TARGET_CONTRACTS, "schema 4 has no pin for this target")
        require("notice_files" not in entry, "schema 4 cannot carry notice pins")
    else:
        require(tag not in FROZEN_RELEASE_TAGS, "frozen releases cannot use schema 5")
        expect(entry, "notice_files", SCHEMA5_NOTICE_FILES, "pin")
    if target == WINDOWS_TARGET:
        require(tag not in {"v0.1.0-rc.9", "v0.1.0-rc.10", "v0.1.0-rc.11"},
                "release predates Windows support")
    expect(entry, "slice", SLICES[target], "pin")
    expect(entry, "archive", f"zzz-{PROFILE}-{SLICES[target]}-{tag}.tar.gz", "pin")
    require(
        isinstance(entry.get("sha256"), str)
        and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]),
        "invalid archive checksum pin",
    )
    for field in ("cpu", "deployment_minimum"):
        require(
            isinstance(entry.get(field), str) and bool(entry[field]),
            f"invalid pin: {field}",
        )
    libs = entry.get("system_libraries")
    require(
        isinstance(libs, list) and libs and all(isinstance(v, str) and v for v in libs),
        "invalid system library pins",
    )
    if target in NEW_TARGET_CONTRACTS:
        _, cpu, minimum, libraries = NEW_TARGET_CONTRACTS[target]
        for field, value in {
            "cpu": cpu, "deployment_minimum": minimum, "system_libraries": libraries
        }.items():
            expect(entry, field, value, "pin")
    return Pin(tag, entry)


def receipt_target_mismatch(receipt: dict, pin: Pin) -> str | None:
    # Only names from the public target table may enter diagnostics. A receipt
    # may be unverified, malformed, or contain private data in any other field.
    for target, zig_target in ZIG_TARGETS.items():
        if receipt.get("target") == zig_target and target != pin.entry["target"]:
            return (
                f"receipt target mismatch: requested '{pin.entry['target']}', "
                f"provided '{target}'"
            )
    return None


def validate_receipt(receipt: dict, metadata: dict, pin: Pin) -> None:
    entry = pin.entry
    mismatch = receipt_target_mismatch(receipt, pin)
    require(mismatch is None, mismatch or "receipt mismatch: target")
    if entry["receipt_schema"] == 5:
        expect(receipt, "notice_files", pin.notices, "receipt")
    else:
        require("notice_files" not in receipt, "schema 4 cannot carry notice files")
    for field, value in {
        "schema_version": entry["receipt_schema"],
        "release_tag": pin.release_tag,
        "engine_version": pin.release_tag[1:],
        "abi_version": entry["apis"]["zzz_embed"],
        "target": ZIG_TARGETS[entry["target"]],
        "position_independent": True,
        "header": entry["headers"][0],
    }.items():
        expect(receipt, field, value, "receipt")
    for field in (
        "slice",
        "profile",
        "models",
        "apis",
        "library",
        "headers",
        "backend",
        "cpu",
        "deployment_minimum",
    ):
        expect(receipt, field, entry[field], "receipt")
    dependencies = receipt.get("dependencies")
    require(isinstance(dependencies, dict), "invalid receipt dependencies")
    expect(
        dependencies,
        "system_libraries",
        entry["system_libraries"],
        "receipt dependencies",
    )
    expect(dependencies, "compiler_runtime", "bundled", "receipt dependencies")
    resolved = receipt.get("resolved_target")
    minimum = re.escape(entry["deployment_minimum"])
    target_patterns = {
        WINDOWS_TARGET: re.escape(WINDOWS_RESOLVED),
        "aarch64-apple-darwin": rf"aarch64-macos\.{minimum}(?:\.\.\.[0-9.]+)?-none",
        "aarch64-apple-ios": rf"aarch64-ios\.{minimum}(?:\.\.\.[0-9.]+)?-none",
        "aarch64-apple-ios-sim": rf"aarch64-ios\.{minimum}(?:\.\.\.[0-9.]+)?-simulator",
        "aarch64-linux-android": rf"aarch64-linux(?:\.[0-9.]+)?-android\.{minimum}",
        "aarch64-unknown-linux-gnu": rf"aarch64-linux(?:\.[0-9.]+)?-gnu\.{re.escape(entry['deployment_minimum'].removeprefix('glibc-'))}",
        "x86_64-unknown-linux-gnu": rf"x86_64-linux(?:\.[0-9.]+)?-gnu\.{re.escape(entry['deployment_minimum'].removeprefix('glibc-'))}",
    }
    require(
        isinstance(resolved, str)
        and re.fullmatch(target_patterns[entry["target"]], resolved),
        "receipt mismatch: resolved_target",
    )
    if entry["target"] == "aarch64-linux-android":
        expect(receipt, "android_api", int(entry["deployment_minimum"]), "receipt")
        expect(receipt, "elf_max_page_size", 16384, "receipt")
    for field in ("apis", "models", "headers", "backend"):
        expect(metadata, field, entry[field], "embedded metadata")
    expect(metadata, "abi_version", entry["apis"]["zzz_embed"], "embedded metadata")
    expect(metadata, "target", resolved, "embedded metadata")


def is_link(path: Path) -> bool:
    # Path.is_symlink() misses Windows directory junctions.
    if os.name != "nt":
        return path.is_symlink()
    try:
        return bool(path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except FileNotFoundError:
        return False


def require_private(paths: list[Path], message: str) -> None:
    if os.name != "nt":
        require(all(not path.stat().st_mode & 0o077 for path in paths), message)
        return
    # Windows stat() mode bits do not describe access. Check the owner and
    # every inherited/explicit grant in one invocation of Windows PowerShell.
    # Paths travel as ASCII JSON on stdin, never as command text.
    script = r"""
$ErrorActionPreference = 'Stop'
$user = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$trusted = @($user, 'S-1-5-18', 'S-1-5-32-544') # user, SYSTEM, Administrators
$paths = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
foreach ($path in $paths) {
    # Use the built-in .NET Framework APIs even when launched from pwsh,
    # whose PSModulePath can shadow Windows PowerShell's security module.
    $acl = if ([IO.Directory]::Exists($path)) {
        [IO.Directory]::GetAccessControl($path)
    } else {
        [IO.File]::GetAccessControl($path)
    }
    $sid = [Security.Principal.SecurityIdentifier]
    if ($acl.GetOwner($sid).Value -notin $trusted) { exit 1 }
    # Python 3.13 mkdir(0700) grants OWNER RIGHTS (S-1-3-4). It refers
    # to the file's actual owner, which we checked separately above.
    $rules = $acl.GetAccessRules($true, $true, $sid)
    if (!$rules.Count) { exit 1 }
    foreach ($rule in $rules) {
        if ($rule.AccessControlType -eq 'Allow' -and
            $rule.IdentityReference.Value -ne 'S-1-3-4' -and
            $rule.IdentityReference.Value -notin $trusted) { exit 1 }
    }
}
exit 0
"""
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        check = subprocess.run(
            [str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
            input=json.dumps([str(path.absolute()) for path in paths]).encode("ascii"),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise StageError("cannot verify Windows private permissions") from None
    require(check.returncode == 0, message)


def open_regular(path: Path):
    require(not is_link(path), "input links are not allowed")
    descriptor = os.open(
        path, os.O_RDONLY | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    )
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise StageError("expected a regular input file")
    return os.fdopen(descriptor, "rb")


def inspect_archive(
    path: Path, pin: Pin, destination: Path | None = None
) -> dict[str, str]:
    """Verify compressed bytes first; never use tarfile.extract or trust a stamp."""
    with open_regular(path) as compressed:
        require(
            os.fstat(compressed.fileno()).st_size <= MAX_ARCHIVE_BYTES,
            "archive exceeds size limit",
        )
        digest = hashlib.file_digest(compressed, "sha256").hexdigest()
        require(digest == pin.entry["sha256"], "archive checksum mismatch")
        compressed.seek(0)
        with tarfile.open(fileobj=compressed, mode="r:gz") as archive:
            root = pin.entry["archive"].removesuffix(".tar.gz")
            files: dict[str, tarfile.TarInfo] = {}
            seen = set()
            total = 0
            for member in archive:
                require(
                    member.name not in seen and len(seen) < 32,
                    "duplicate or excessive archive entries",
                )
                seen.add(member.name)
                relative = member.name.removeprefix(root + "/")
                if member.isdir():
                    require(
                        member.name == root
                        or (
                            relative in pin.directories
                            and member.name == f"{root}/{relative}"
                        ),
                        "unexpected archive directory",
                    )
                else:
                    require(
                        member.isreg()
                        and relative in pin.files
                        and member.name == f"{root}/{relative}",
                        "unsafe or unexpected archive entry",
                    )
                    require(
                        0 < member.size <= MAX_PAYLOAD_BYTES, "invalid payload size"
                    )
                    total += member.size
                    files[relative] = member
                require(total <= MAX_PAYLOAD_BYTES, "payload exceeds size limit")
            require(set(files) == pin.files, "missing archive payload")
            documents = []
            for name in ("RECEIPT.json", "share/zzz_embed.json"):
                require(
                    files[name].size <= MAX_JSON_BYTES, "metadata exceeds size limit"
                )
                with archive.extractfile(files[name]) as source:
                    documents.append(json_object(source.read(), name))
            validate_receipt(*documents, pin)
            # Notice bytes are checked against independently pinned schema
            # semantics before any destination files are written.
            for name, expected_hash in pin.notices.items():
                with archive.extractfile(files[name]) as source:
                    require(
                        hashlib.file_digest(source, "sha256").hexdigest()
                        == expected_hash,
                        "notice payload checksum mismatch",
                    )
            hashes = {}
            for name, member in files.items():
                digest = hashlib.sha256()
                with archive.extractfile(member) as source:
                    if destination is None:
                        hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
                        continue
                    output = destination / name
                    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with output.open("xb") as staged:
                        output.chmod(0o600)
                        while chunk := source.read(CHUNK_BYTES):
                            digest.update(chunk)
                            staged.write(chunk)
                hashes[name] = digest.hexdigest()
            return hashes


def private_directory(path: Path) -> None:
    require(not is_link(path), "private directory must not be a link")
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    require(path.is_dir(), "expected a private directory")
    require_private([path], "staging and cache directories require private permissions (0700)")


def verify_staged(path: Path, pin: Pin) -> Path:
    require(
        not is_link(path) and path.is_dir(), "missing or unsafe staged directory"
    )
    expected = pin.files | {STAGED_ARCHIVE}
    found = set()
    paths = [path]
    for current, directories, files in os.walk(path, followlinks=False):
        directory = Path(current)
        for name in directories + files:
            item = directory / name
            relative = item.relative_to(path).as_posix()
            require(not is_link(item), "staged links are not allowed")
            paths.append(item)
            if name in directories:
                require(relative in pin.directories, "unexpected staged directory")
            else:
                require(
                    item.is_file() and relative in expected, "unexpected staged file"
                )
                found.add(relative)
    require(found == expected, "missing staged payload or pinned archive")
    require_private(paths, "staged inputs require private permissions")
    try:
        hashes = inspect_archive(path / STAGED_ARCHIVE, pin)
    except StageError as error:
        if str(error) == "archive checksum mismatch":
            # A wrong single-slice override otherwise fails at its checksum,
            # before the verifier can explain which target was supplied. Read
            # only a bounded receipt for a diagnostic hint, never for acceptance.
            try:
                with open_regular(path / "RECEIPT.json") as source:
                    data = source.read(MAX_JSON_BYTES + 1)
                require(len(data) <= MAX_JSON_BYTES, "metadata exceeds size limit")
                receipt = json_object(data, "receipt")
                mismatch = receipt_target_mismatch(receipt, pin)
            except (OSError, ValueError):
                mismatch = None
            if mismatch:
                raise StageError(mismatch) from None
        raise
    for name, expected_hash in hashes.items():
        with open_regular(path / name) as source:
            require(
                hashlib.file_digest(source, "sha256").hexdigest() == expected_hash,
                "staged payload differs from pinned archive",
            )
    return path.absolute()


def verify_prebuilt(path: Path, pin: Pin) -> Path:
    """Accept a single slice or a private root with Rust-target children."""
    require(
        not is_link(path) and path.is_dir(), "missing or unsafe staged directory"
    )
    child = path / pin.entry["target"]
    if child.exists() or is_link(child):
        require_private([path], "prebuilt root requires private permissions (0700)")
        # An explicitly supplied child always wins, even if it is invalid.
        # Never fetch or fall back to a different target on verification failure.
        return verify_staged(child, pin)
    require(
        (path / "RECEIPT.json").exists(),
        f"missing prebuilt slice for requested target '{pin.entry['target']}'; "
        "expected a verified slice or a private root/<Rust target> directory",
    )
    return verify_staged(path, pin)


def github_environment(use_gh_auth: bool) -> tuple[str, dict[str, str]]:
    repository = os.environ.get("ZZZ_RELEASE_REPOSITORY", "")
    require(
        re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repository) is not None,
        "set ZZZ_RELEASE_REPOSITORY to OWNER/REPO",
    )
    token = os.environ.get("ZZZ_GITHUB_TOKEN")
    require(
        bool(token) or (use_gh_auth and not os.environ.get("CI")),
        "set ZZZ_GITHUB_TOKEN; local gh credentials require --use-gh-auth",
    )
    environment = dict(os.environ)
    for name in (
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GH_DEBUG",
        "GH_HOST",
        "ZZZ_GITHUB_TOKEN",
        "ZZZ_RELEASE_REPOSITORY",
    ):
        environment.pop(name, None)
    environment["GH_PROMPT_DISABLED"] = "1"
    if token:
        environment["GH_TOKEN"] = token
    return repository, environment


def github_api(endpoint: str, environment: dict[str, str], output=None):
    accept = (
        "application/octet-stream"
        if output is not None
        else "application/vnd.github+json"
    )
    try:
        result = subprocess.run(
            [
                "gh",
                "api",
                "--hostname",
                "github.com",
                "--method",
                "GET",
                "-H",
                f"Accept: {accept}",
                "-H",
                "X-GitHub-Api-Version: 2022-11-28",
                endpoint,
            ],
            env=environment,
            stdout=output if output is not None else subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise StageError(
            "authenticated release request failed; check gh installation and access"
        ) from None
    require(
        result.returncode == 0,
        "authenticated release request failed; check credentials and release access",
    )
    if output is None:
        require(
            len(result.stdout) <= MAX_JSON_BYTES, "release response exceeds size limit"
        )
        return json_object(result.stdout, "release response")


def fetch_archive(pin: Pin, cache: Path, use_gh_auth: bool = False) -> Path:
    directory = cache.joinpath(*pin.key)
    archive = directory / "archive.tar.gz"
    private_directory(cache)
    for component in pin.key:
        cache /= component
        private_directory(cache)
    if archive.exists() or is_link(archive):
        require_private([archive], "cached archive requires private permissions")
        inspect_archive(archive, pin)
        return archive
    repository, environment = github_environment(use_gh_auth)
    release = github_api(
        f"repos/{repository}/releases/tags/{pin.release_tag}", environment
    )
    expect(release, "tag_name", pin.release_tag, "release")
    expect(release, "draft", False, "release")
    assets = release.get("assets")
    require(
        isinstance(assets, list) and all(isinstance(a, dict) for a in assets),
        "invalid release assets",
    )
    matches = [a for a in assets if a.get("name") == pin.entry["archive"]]
    require(len(matches) == 1, "missing or duplicate pinned release asset")
    asset = matches[0]
    require(
        type(asset.get("id")) is int and asset["id"] > 0, "invalid release asset id"
    )
    require(
        type(asset.get("size")) is int and 0 < asset["size"] <= MAX_ARCHIVE_BYTES,
        "invalid release asset size",
    )
    expect(asset, "state", "uploaded", "release asset")
    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=directory) as temp:
        downloaded = Path(temp) / "archive.tar.gz"
        with downloaded.open("xb") as output:
            downloaded.chmod(0o600)
            github_api(
                f"repos/{repository}/releases/assets/{asset['id']}", environment, output
            )
        require(
            downloaded.stat().st_size == asset["size"], "release asset size mismatch"
        )
        inspect_archive(downloaded, pin)
        os.replace(downloaded, archive)
    return archive


def stage_archive(archive: Path, pin: Pin, destination: Path) -> Path:
    inspect_archive(archive, pin)
    private_directory(destination)
    parent = destination
    for component in pin.key[:-1]:
        parent /= component
        private_directory(parent)
    staged = parent / pin.entry["sha256"]
    if staged.exists() or is_link(staged):
        return verify_staged(staged, pin)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=parent) as temp:
        # Rename a subdirectory of the temporary root, never the root itself.
        # TemporaryDirectory cleanup raises FileNotFoundError on Python 3.11
        # when its renamed root is already gone.
        temporary = Path(temp) / pin.entry["sha256"][:16]
        temporary.mkdir(mode=0o700)
        copied = temporary / STAGED_ARCHIVE
        with open_regular(archive) as source, copied.open("xb") as output:
            copied.chmod(0o600)
            shutil.copyfileobj(source, output, CHUNK_BYTES)
        inspect_archive(copied, pin, temporary)
        verify_staged(temporary, pin)
        try:
            temporary.rename(staged)
        except OSError:
            if not staged.exists():
                raise
            verify_staged(staged, pin)
    return verify_staged(staged, pin)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Requires Python 3.11+ and gh for downloads. Set ZZZ_RELEASE_REPOSITORY and ZZZ_GITHUB_TOKEN in private CI configuration. Outputs the slice directory for XYBRID_ZZZ_PREBUILT_DIR. Keep staging, receipts and archives out of public artifacts and caches.",
    )
    parser.add_argument("--target", required=True, choices=sorted(ZIG_TARGETS))
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_ROOT / "staged",
        help="Private staging base; slices are keyed by release/target/profile/checksum.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_ROOT / "archives",
        help="Private archive cache; every hit is reverified.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Use a local compressed archive instead of downloading.",
    )
    parser.add_argument(
        "--use-gh-auth",
        action="store_true",
        help="Explicitly allow configured gh credentials for local downloads (never CI).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify XYBRID_ZZZ_PREBUILT_DIR (a slice or private root/<Rust target>) without fetching or staging.",
    )
    args = parser.parse_args(argv)
    try:
        pin = select_pin(args.target)
        prebuilt = os.environ.get("XYBRID_ZZZ_PREBUILT_DIR")
        require(
            not (prebuilt and args.archive), "choose a staged override or local archive"
        )
        if prebuilt:
            result = verify_prebuilt(Path(prebuilt), pin)
        else:
            require(
                not args.verify_only, "--verify-only requires XYBRID_ZZZ_PREBUILT_DIR"
            )
            archive = args.archive or fetch_archive(
                pin, args.cache_dir, args.use_gh_auth
            )
            result = stage_archive(archive, pin, args.dest)
        print(result)
        return 0
    except StageError as error:
        print(f"zzz-pull: {error}", file=sys.stderr)
    except (OSError, ValueError, tarfile.TarError, EOFError):
        # Exceptions can embed private paths, receipt values, or API response bodies.
        print(
            "zzz-pull: unable to verify or stage the pinned engine inputs",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

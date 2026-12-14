#!/usr/bin/env python3
"""Compare the private engine release with every pin in natives-manifest.json.

    zzz_inventory.py [--manifest PATH] [--strict] [--inspect SLICE ...]
                     [--cache-dir DIR] [--use-gh-auth]

Every pin is validated by zzz_pull.py's select_pin before any credential is
read, and all pins must name one release tag. The tool then reads that
release (by tag, never a draft) and its complete asset list, and gives each
pin exactly one status from the digest GitHub computed for the asset, without
downloading anything:

  ok                  uploaded, 0 < size <= zzz_pull's archive limit, and the
                      digest is exactly "sha256:" + the pinned checksum
  missing             no asset carries the pinned archive name
  duplicate           more than one asset does
  not-uploaded        the asset's state is not "uploaded"
  invalid-size        empty, or larger than zzz_pull's archive limit
  digest-unavailable  GitHub reports no digest (never treated as ok)
  digest-mismatch     any other digest: another value, algorithm or case

A speech archive, zzz-phonon-kitten-tts2-<slice>-<tag>.tar.gz, that no pin
names is reported by slice, size and (when well formed) digest. Every other
asset is counted, never named.

Exit status: 0 when every pin is ok (unpinned speech archives get a notice),
1 on any pinned problem or error, and with --strict on unpinned speech
archives too, 2 on invalid arguments.

--inspect SLICE (repeatable) downloads that unpinned archive into a private
0700 directory under --cache-dir (default: a fresh private temporary
directory), checks its size and SHA-256 against the release before opening
it, walks it with zzz_pull.py's member rules (no sparse members; at most
1 MiB of headers and the payload limit decompressed), and prints only a
whitelist of its receipt: integers, regex-checked names, and yes/no
comparisons. When every check holds, including an unfrozen release tag and
the slice and target contract select_pin would require, it prints a
candidate natives-manifest.json row (public by design) for a maintainer to
adopt after review; nothing here writes a pin.
The download is deleted before the tool exits, whatever the outcome; a
delete that fails is reported (without its path) and exits 1.

Credentials follow zzz_pull.py: ZZZ_RELEASE_REPOSITORY and ZZZ_GITHUB_TOKEN,
or (locally, never under CI) --use-gh-auth for the configured gh login. The
repository, URLs, asset and release ids, uploaders, labels, release text and
gh's stderr are never printed; errors are fixed messages. Standard library
only; Python 3.11+; run it as `python3 -I` so nothing beside it can shadow the
standard library while the token is in the environment.
"""

from __future__ import annotations

import sys

# Checked before zzz_pull.py is loaded: hashlib.file_digest needs 3.11.
if sys.version_info < (3, 11):
    print(
        "zzz-inventory: Python 3.11+ is required "
        f"(found {sys.version_info[0]}.{sys.version_info[1]})",
        file=sys.stderr,
    )
    raise SystemExit(1)

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path


def sibling(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[2]
# The verifier that ships in the published crate is the single source of the
# pin, credential, request, size and archive-member rules. It is loaded by
# path and never edited for this tool: a change to it reruns build.rs and
# invalidates Bazel's zzz repositories. Every use below reads PULL.<name> at
# call time.
PULL = sibling("xybrid_zzz_inventory_pull", ROOT / "crates/zzz-sys/zzz_pull.py")

OK = "ok"
MISSING = "missing"
DUPLICATE = "duplicate"
NOT_UPLOADED = "not-uploaded"
INVALID_SIZE = "invalid-size"
DIGEST_MISMATCH = "digest-mismatch"
DIGEST_UNAVAILABLE = "digest-unavailable"
STATUSES = (OK, MISSING, DUPLICATE, NOT_UPLOADED, INVALID_SIZE, DIGEST_MISMATCH, DIGEST_UNAVAILABLE)

# One page of the asset list. A full page may hide a second one, so the
# listing is refused rather than read as complete.
MAX_LISTED_ASSETS = 100
# Release slices join lowercase alphanumeric runs with "-" or "_"
# (linux-x86_64, ios-x86_64-simulator); nothing else may name one.
SLICE = r"[a-z0-9]+(?:[-_][a-z0-9]+)*"
MAX_SLICE = 64
SHA256_DIGEST = re.compile(r"sha256:([0-9a-f]{64})")
# The library select_pin requires of every row.
LIBRARY = "lib/libzzz_embed.a"
# Only schema 5 can be pinned for a release after the frozen rc.8.
RECEIPT_SCHEMA = 5
WITHHELD = "<withheld>"

# Receipt values printed verbatim must match these, or print as WITHHELD.
_VERSION = r"[0-9]{1,4}(?:\.[0-9]{1,4}){0,3}"
ENGINE_TARGET = r"[a-z0-9_]{1,16}-[a-z0-9_]{1,16}-[a-z0-9_]{1,16}"
RESOLVED_TARGET = (
    rf"[a-z0-9_]{{1,16}}-[a-z0-9_]{{1,16}}(?:\.{_VERSION}(?:\.\.\.{_VERSION})?)?"
    rf"-[a-z0-9_]{{1,16}}(?:\.{_VERSION})?"
)
CPU = r"[a-z0-9_]{1,32}"
DEPLOYMENT_MINIMUM = rf"(?:glibc-)?{_VERSION}"
SYSTEM_LIBRARY = r"[A-Za-z0-9_+.-]{1,32}"
MAX_SYSTEM_LIBRARIES = 16
# Engine (Zig) targets zzz_pull.py does not know yet, mapped to the Rust
# target a pin would name and the slice its row must carry. Extend only after
# review; ZIG_TARGETS covers the adopted ones, whose rows select_pin checks.
EXTRA_TARGETS = {"x86_64-ios-simulator": ("x86_64-apple-ios", "ios-x86_64-simulator")}
# What tarfile may read while it walks the member headers: the 512-byte
# headers of at most 32 entries, their extended (pax or GNU long-name) records
# and the end-of-archive blocks; real archives use a few KiB. tarfile reads an
# extended header in full, and parses it into memory, before it yields the
# member, so the budget is enforced on the decompressed stream itself.
HEADER_BUDGET = 1024 * 1024
# Everything tarfile may unpack: the payload limit plus the header budget.
UNPACKED_LIMIT = PULL.MAX_PAYLOAD_BYTES + HEADER_BUDGET
# Fixed, path-free reports for a private download that outlived the run.
INSPECT_CLEANUP_FAILED = ("could not delete an inspected download; delete the .inspect-* "
                          "directory under --cache-dir by hand")
TEMPORARY_CLEANUP_FAILED = ("could not delete the download directory; delete the "
                            "zzz-inventory-* directory under the system temporary directory by hand")


@dataclass(frozen=True)
class Unpinned:
    """A speech archive the release carries and no pin names."""

    slice: str
    name: str
    size: int
    digest: str | None
    uploaded: bool
    asset_id: int  # for the download request only; never printed

    @property
    def sha256(self) -> str | None:
        match = SHA256_DIGEST.fullmatch(self.digest) if self.digest is not None else None
        return match[1] if match else None

    @property
    def shown_digest(self) -> str:
        if self.digest is None:
            return "unavailable"
        return f"sha256:{self.sha256}" if self.sha256 else WITHHELD


@dataclass(frozen=True)
class Inventory:
    pinned: tuple  # ((Pin, status), ...) in manifest order
    unpinned: tuple  # (Unpinned, ...) in listing order
    other: int

    @property
    def failures(self) -> list[str]:
        return [status for _, status in self.pinned if status != OK]


def load_pins(manifest: Path) -> list:
    """Every row through select_pin, from one read of the file; no credential is read here.

    One read: a manifest replaced between rows could otherwise let two
    identical rows each find the single row of the replacement.
    """
    data = PULL.json_object(manifest.read_bytes(), "engine manifest")
    entries = data.get("archives")
    PULL.require(
        isinstance(entries, list) and len(entries) > 0
        and all(isinstance(e, dict) and isinstance(e.get("target"), str) for e in entries),
        "invalid archive pins",
    )
    pins = []
    for entry in entries:
        pin = PULL.select_pin_from(entry["target"], data)
        # select_pin picks the row for this target and the speech profile; a
        # row it would never select (another profile) is refused here.
        PULL.require(pin.entry == entry, "unexpected engine manifest row")
        pins.append(pin)
    PULL.require(len({pin.release_tag for pin in pins}) == 1, "pins name more than one release tag")
    return pins


def gh_command(endpoint: str) -> list[str]:
    # zzz_pull.github_api's exact invocation for JSON responses.
    return [
        "gh", "api", "--hostname", "github.com", "--method", "GET",
        "-H", "Accept: application/vnd.github+json",
        "-H", "X-GitHub-Api-Version: 2022-11-28",
        endpoint,
    ]


def github_list(endpoint: str, environment: dict[str, str]):
    """GET a JSON array. zzz_pull.github_api accepts only objects."""
    try:
        result = subprocess.run(
            gh_command(endpoint),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise PULL.StageError(
            "authenticated release request failed; check gh installation and access"
        ) from None
    PULL.require(
        result.returncode == 0,
        "authenticated release request failed; check credentials and release access",
    )
    PULL.require(len(result.stdout) <= PULL.MAX_JSON_BYTES, "release response exceeds size limit")
    try:
        return json.loads(result.stdout)
    except (ValueError, UnicodeError):
        raise PULL.StageError("invalid release asset list") from None


def release_assets(data) -> list[dict]:
    """Keep the five public fields of each listed asset; drop everything else."""
    PULL.require(
        isinstance(data, list) and all(isinstance(asset, dict) for asset in data),
        "invalid release asset list",
    )
    PULL.require(
        len(data) < MAX_LISTED_ASSETS,
        "the release lists 100 or more assets; the listing may be truncated",
    )
    assets = []
    for asset in data:
        name, identifier, size = asset.get("name"), asset.get("id"), asset.get("size")
        state, digest = asset.get("state"), asset.get("digest")
        PULL.require(
            type(name) is str
            and type(identifier) is int and identifier > 0
            and type(size) is int
            and type(state) is str
            and (digest is None or type(digest) is str),
            "invalid release asset list",
        )
        assets.append({"name": name, "id": identifier, "size": size, "state": state, "digest": digest})
    return assets


def pin_status(pin, matches: list[dict]) -> str:
    if not matches:
        return MISSING
    if len(matches) > 1:
        return DUPLICATE
    asset = matches[0]
    if asset["state"] != "uploaded":
        return NOT_UPLOADED
    if not 0 < asset["size"] <= PULL.MAX_ARCHIVE_BYTES:
        return INVALID_SIZE
    if asset["digest"] is None:
        return DIGEST_UNAVAILABLE
    if asset["digest"] != "sha256:" + pin.entry["sha256"]:
        return DIGEST_MISMATCH
    return OK


def speech_archive(tag: str) -> re.Pattern:
    return re.compile(
        rf"zzz-{re.escape(PULL.PROFILE)}-(?P<slice>{SLICE})-{re.escape(tag)}\.tar\.gz"
    )


def classify(pins, assets: list[dict]) -> Inventory:
    """One status per pin; unpinned speech archives; a count of the rest."""
    PULL.require(len(pins) > 0, "invalid archive pins")
    tags = {pin.release_tag for pin in pins}
    PULL.require(len(tags) == 1, "pins name more than one release tag")
    pattern = speech_archive(tags.pop())
    pinned_names = {pin.entry["archive"] for pin in pins}
    pinned = tuple(
        (pin, pin_status(pin, [a for a in assets if a["name"] == pin.entry["archive"]]))
        for pin in pins
    )
    unpinned, other = [], 0
    for asset in assets:
        if asset["name"] in pinned_names:
            continue
        match = pattern.fullmatch(asset["name"])
        if match is None or len(match["slice"]) > MAX_SLICE:
            other += 1
            continue
        unpinned.append(Unpinned(
            slice=match["slice"], name=asset["name"], size=asset["size"],
            digest=asset["digest"], uploaded=asset["state"] == "uploaded",
            asset_id=asset["id"],
        ))
    return Inventory(pinned, tuple(unpinned), other)


def render(inventory: Inventory, tag: str, listed: int) -> list[str]:
    lines = [f"zzz-inventory: release {tag}: {listed} asset(s) listed",
             f"pinned archives ({len(inventory.pinned)}):"]
    for pin, status in inventory.pinned:
        lines.append(f"  {status:<18} {pin.entry['target']:<26} {pin.entry['archive']}")
    lines.append(f"unpinned speech archives ({len(inventory.unpinned)}):")
    for item in inventory.unpinned:
        lines.append(
            f"  {item.slice}  size={item.size}  digest={item.shown_digest}  "
            f"state={'uploaded' if item.uploaded else 'not-uploaded'}"
        )
    lines.append(f"other assets (counted, not named): {inventory.other}")
    return lines


# --- --inspect ---------------------------------------------------------------


def json_equal(value, expected) -> bool:
    # As zzz_pull.expect: JSON comparison also tells true from 1.
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def yes(condition: bool) -> str:
    return "yes" if condition else "no"


def small_int(value) -> int | None:
    return value if type(value) is int and 0 <= value < 1_000_000 else None


def matches(value, pattern: str, limit: int = 64) -> bool:
    return (
        type(value) is str and len(value) <= limit
        and re.fullmatch(pattern, value, re.ASCII) is not None
    )


def resolved_consistent(target: str, resolved: str, minimum: str) -> bool:
    """The resolved-target shape zzz_pull's target_patterns accept for the platform."""
    arch, system, abi = target.split("-")
    if system in ("macos", "ios"):
        # Apple: <arch>-<os>.<minimum>[...<sdk>]-<abi>
        pattern = (rf"{re.escape(arch)}-{system}\.{re.escape(minimum)}"
                   rf"(?:\.\.\.[0-9.]+)?-{re.escape(abi)}")
    elif system == "linux":
        # Linux and Android: <arch>-linux[.<kernel range>]-<abi>.<minimum>
        plain = re.escape(minimum.removeprefix("glibc-"))
        pattern = rf"{re.escape(arch)}-linux(?:\.[0-9.]+)?-{re.escape(abi)}\.{plain}"
    else:
        return False
    return re.fullmatch(pattern, resolved) is not None


class Bounded:
    """A decompressed stream that refuses to reach past `limit` bytes.

    While `header_budget` is set, reads (not seeks: tarfile seeks over each
    payload while it walks the headers) also draw it down.
    """

    def __init__(self, raw, limit: int, header_budget: int | None = None):
        self.raw, self.limit, self.header_budget = raw, limit, header_budget

    def read(self, size: int = -1) -> bytes:
        room = max(self.limit - self.raw.tell(), 0)
        headers = self.header_budget is not None and self.header_budget < room
        if headers:
            room = self.header_budget
        data = self.raw.read(room + 1 if size is None or size < 0 or size > room else size)
        PULL.require(len(data) <= room, "archive headers exceed size limit" if headers
                     else "unpacked archive exceeds size limit")
        if self.header_budget is not None:
            self.header_budget -= len(data)
        return data

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        PULL.require(whence in (io.SEEK_SET, io.SEEK_CUR), "unsupported archive seek")
        target = offset if whence == io.SEEK_SET else self.raw.tell() + offset
        PULL.require(0 <= target <= self.limit, "unpacked archive exceeds size limit")
        return self.raw.seek(target)

    def tell(self) -> int:
        return self.raw.tell()

    def seekable(self) -> bool:
        return True


def remove_private(path: Path) -> bool:
    """Delete a private download directory; False, never a path, when it stays."""
    try:
        shutil.rmtree(path)
    except OSError:
        return False
    return not path.exists()


def read_unpinned(path: Path, item: Unpinned, tag: str) -> tuple[dict, dict, bool]:
    """Size and digest first, then zzz_pull.inspect_archive's member rules.

    inspect_archive itself cannot run: it validates the receipt against a
    pinned target, and this archive has no pin yet.
    """
    entry = {
        "archive": item.name,
        "library": LIBRARY,
        "headers": list(PULL.HEADERS),
        "notice_files": dict(PULL.SCHEMA5_NOTICE_FILES),
    }
    pin = PULL.Pin(tag, entry)
    with PULL.open_regular(path) as compressed:
        PULL.require(
            os.fstat(compressed.fileno()).st_size == item.size,
            "unpinned archive size differs from the release asset",
        )
        PULL.require(
            hashlib.file_digest(compressed, "sha256").hexdigest() == item.sha256,
            "unpinned archive checksum differs from the release digest",
        )
        compressed.seek(0)
        try:
            return walk_unpinned(compressed, item, pin)
        except PULL.StageError:
            raise
        except Exception:
            # Hostile headers raise more than TarError: RecursionError on chained
            # extended headers, IndexError on a truncated sparse header, and
            # MemoryError. A fixed message keeps their frames out of the report.
            raise PULL.StageError("unable to read the unpinned archive") from None


def walk_unpinned(compressed, item: Unpinned, pin) -> tuple[dict, dict, bool]:
    """zzz_pull's member rules over the bounded stream; then the JSON and the notices."""
    with gzip.GzipFile(fileobj=compressed, mode="rb") as unpacked:
        stream = Bounded(unpacked, UNPACKED_LIMIT, header_budget=HEADER_BUDGET)
        with tarfile.open(fileobj=stream, mode="r:") as archive:
            root = item.name.removesuffix(".tar.gz")
            files: dict[str, tarfile.TarInfo] = {}
            seen = set()
            total = 0
            for member in archive:
                PULL.require(
                    member.name not in seen and len(seen) < 32,
                    "duplicate or excessive archive entries",
                )
                seen.add(member.name)
                relative = member.name.removeprefix(root + "/")
                if member.isdir():
                    PULL.require(
                        member.name == root
                        or (relative in pin.directories and member.name == f"{root}/{relative}"),
                        "unexpected archive directory",
                    )
                else:
                    PULL.require(
                        member.isreg()
                        # tarfile counts GNU sparse members as regular; their
                        # map can make the stream rewind and inflate again.
                        and member.type != tarfile.GNUTYPE_SPARSE
                        and member.sparse is None
                        and relative in pin.files
                        and member.name == f"{root}/{relative}",
                        "unsafe or unexpected archive entry",
                    )
                    PULL.require(0 < member.size <= PULL.MAX_PAYLOAD_BYTES, "invalid payload size")
                    total += member.size
                    files[relative] = member
                PULL.require(total <= PULL.MAX_PAYLOAD_BYTES, "payload exceeds size limit")
            PULL.require(set(files) == pin.files, "missing archive payload")
            # Every header is read; the payload reads below are bounded by size.
            stream.header_budget = None
            documents = []
            for name in ("RECEIPT.json", "share/zzz_embed.json"):
                PULL.require(files[name].size <= PULL.MAX_JSON_BYTES, "metadata exceeds size limit")
                with archive.extractfile(files[name]) as source:
                    data = source.read(PULL.MAX_JSON_BYTES + 1)
                PULL.require(len(data) <= PULL.MAX_JSON_BYTES, "metadata exceeds size limit")
                documents.append(PULL.json_object(data, name))
            notices_match = True
            for name, expected in PULL.SCHEMA5_NOTICE_FILES.items():
                with archive.extractfile(files[name]) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                        notices_match = False
    return documents[0], documents[1], notices_match


def assess(receipt: dict, metadata: dict, notices_match: bool, *, item: Unpinned,
           tag: str, pinned_targets: set[str]) -> tuple[list[str], dict | None, list[str]]:
    """The receipt whitelist, and a candidate row only when every check holds."""
    lines: list[str] = []
    failed: list[str] = []

    def line(label, ok, shown):
        lines.append(f"  {label}: {shown}")
        if not ok:
            failed.append(label)

    def equal(label, value, expected, description=None):
        same = json_equal(value, expected)
        line(label, same, f"equal to {description or json.dumps(expected)}: {yes(same)}")

    def checked(label, value, pattern, limit=64):
        ok = matches(value, pattern, limit)
        line(label, ok, value if ok else WITHHELD)
        return value if ok else None

    for field, required in (("schema_version", RECEIPT_SCHEMA),
                            ("abi_version", PULL.APIS["zzz_embed"])):
        value = small_int(receipt.get(field))
        line(field, value == required, WITHHELD if value is None else str(value))
    equal("release_tag", receipt.get("release_tag"), tag)
    frozen = tag in PULL.FROZEN_RELEASE_TAGS
    line("release", not frozen, "frozen: cannot take a schema-5 pin" if frozen else "not frozen")
    equal("engine_version", receipt.get("engine_version"), tag[1:])
    target = checked("target", receipt.get("target"), ENGINE_TARGET)
    resolved = checked("resolved_target", receipt.get("resolved_target"), RESOLVED_TARGET)
    equal("slice", receipt.get("slice"), item.slice, "the archive name's slice")
    for field, expected in (("profile", PULL.PROFILE), ("models", PULL.MODELS),
                            ("apis", PULL.APIS), ("library", LIBRARY),
                            ("headers", PULL.HEADERS), ("header", PULL.HEADERS[0]),
                            ("backend", "cpu")):
        equal(field, receipt.get(field), expected)
    cpu = checked("cpu", receipt.get("cpu"), CPU, 32)
    minimum = checked("deployment_minimum", receipt.get("deployment_minimum"), DEPLOYMENT_MINIMUM, 32)
    independent = receipt.get("position_independent")
    line("position_independent", independent is True,
         ("true" if independent else "false") if type(independent) is bool else WITHHELD)

    dependencies = receipt.get("dependencies")
    dependencies = dependencies if isinstance(dependencies, dict) else {}
    libraries = dependencies.get("system_libraries")
    if isinstance(libraries, list) and 0 < len(libraries) <= MAX_SYSTEM_LIBRARIES:
        shown = [name if matches(name, SYSTEM_LIBRARY, 32) else WITHHELD for name in libraries]
        line("dependencies.system_libraries", WITHHELD not in shown, ", ".join(shown))
        libraries = libraries if WITHHELD not in shown else None
    else:
        line("dependencies.system_libraries", False, WITHHELD)
        libraries = None
    runtime = dependencies.get("compiler_runtime") == "bundled"
    line("dependencies.compiler_runtime", runtime, "bundled" if runtime else "other")

    equal("notice_files", receipt.get("notice_files"), PULL.SCHEMA5_NOTICE_FILES,
          "the schema-5 contract")
    line("notice bytes", notices_match, f"match the schema-5 contract: {yes(notices_match)}")
    embedded = resolved is not None and json_equal(metadata.get("target"), resolved)
    line("share/zzz_embed.json target", embedded, f"equal to resolved_target: {yes(embedded)}")
    profile = all(json_equal(metadata.get(field), expected) for field, expected in (
        ("apis", PULL.APIS), ("models", PULL.MODELS), ("headers", PULL.HEADERS),
        ("backend", "cpu"), ("abi_version", PULL.APIS["zzz_embed"])))
    line("share/zzz_embed.json profile", profile,
         f"equal to the speech-only profile: {yes(profile)}")
    consistent = bool(target and resolved and minimum) and resolved_consistent(target, resolved, minimum)
    line("resolved_target shape", consistent,
         f"agrees with target and deployment_minimum: {yes(consistent)}")
    if target is not None and target.endswith("-android"):
        api = minimum is not None and minimum.isdigit() and json_equal(
            receipt.get("android_api"), int(minimum))
        line("android_api", api, f"equal to deployment_minimum: {yes(api)}")
        page = json_equal(receipt.get("elf_max_page_size"), 16384)
        line("elf_max_page_size", page, f"equal to 16384: {yes(page)}")

    rust = None
    if target is not None:
        known = {zig: name for name, zig in PULL.ZIG_TARGETS.items()}
        known |= {zig: name for zig, (name, _) in EXTRA_TARGETS.items()}
        rust = known.get(target)
    if rust is None:
        line("rust target", False, "unknown (map the engine target after review)")
    elif rust in pinned_targets:
        line("rust target", False, f"{rust} (already pinned)")
    else:
        line("rust target", True, rust)
        canonical = PULL.SLICES.get(rust) or next(
            slice_ for name, slice_ in EXTRA_TARGETS.values() if name == rust)
        line("canonical slice", item.slice == canonical,
             f"{canonical} (the archive name's slice: {yes(item.slice == canonical)})")
        contract = PULL.NEW_TARGET_CONTRACTS.get(rust)
        if contract is not None:
            # select_pin requires these of the target's pin.
            _, contract_cpu, contract_minimum, contract_libraries = contract
            agrees = (cpu == contract_cpu and minimum == contract_minimum
                      and libraries is not None and json_equal(libraries, contract_libraries))
            line("target contract", agrees,
                 f"cpu, deployment_minimum and system_libraries equal zzz_pull's: {yes(agrees)}")

    if failed:
        return lines, None, failed
    row = {
        "target": rust,
        "slice": item.slice,
        "profile": PULL.PROFILE,
        "archive": item.name,
        "sha256": item.sha256,
        "receipt_schema": RECEIPT_SCHEMA,
        "apis": dict(PULL.APIS),
        "models": list(PULL.MODELS),
        "library": LIBRARY,
        "headers": list(PULL.HEADERS),
        "backend": "cpu",
        "cpu": cpu,
        "deployment_minimum": minimum,
        "system_libraries": list(libraries),
        "notice_files": dict(PULL.SCHEMA5_NOTICE_FILES),
    }
    return lines, row, []


def inspect(item: Unpinned, *, tag: str, pins, repository: str,
            environment: dict[str, str], cache: Path, cache_is_scratch: bool) -> bool:
    """Download, verify, report; the download never outlives this call.

    Under main's scratch directory a failed delete is left to main, which
    deletes the whole directory again and reports what stays.
    """
    print(f"inspect {item.slice}: {item.name}")
    workdir = Path(tempfile.mkdtemp(prefix=".inspect-", dir=cache))
    try:
        downloaded = workdir / "archive.tar.gz"
        with downloaded.open("xb") as output:
            downloaded.chmod(0o600)
            PULL.github_api(
                f"repos/{repository}/releases/assets/{item.asset_id}", environment, output
            )
        receipt, metadata, notices_match = read_unpinned(downloaded, item, tag)
    except BaseException:
        # The original error is the report; a stale download is reported too.
        if not remove_private(workdir) and not cache_is_scratch:
            report_error(INSPECT_CLEANUP_FAILED)
        raise
    PULL.require(remove_private(workdir) or cache_is_scratch, INSPECT_CLEANUP_FAILED)
    lines, row, failed = assess(
        receipt, metadata, notices_match, item=item, tag=tag,
        pinned_targets={pin.entry["target"] for pin in pins},
    )
    print("  archive: size and sha256 equal the release asset; members follow zzz_pull.py's rules")
    for text in lines:
        print(text)
    if row is None:
        print(f"  candidate row: withheld; failed: {', '.join(failed)}")
        return False
    print("  candidate natives-manifest.json row (public by design; adopt only after review):")
    print(json.dumps(row, indent=2))
    return True


def selected(inventory: Inventory, slices: list[str]) -> list[Unpinned]:
    """Every requested archive must be inspectable before any download starts."""
    chosen = []
    for name in slices:
        found = [item for item in inventory.unpinned if item.slice == name]
        PULL.require(len(found) == 1, "--inspect names no single unpinned speech archive in the release")
        item = found[0]
        PULL.require(item.uploaded, "--inspect: the unpinned archive is not uploaded")
        PULL.require(
            0 < item.size <= PULL.MAX_ARCHIVE_BYTES,
            "--inspect: the unpinned archive size is outside the archive limit",
        )
        PULL.require(
            item.sha256 is not None,
            "--inspect: the unpinned archive has no sha256 release digest to verify against",
        )
        chosen.append(item)
    return chosen


# --- command line ------------------------------------------------------------


def report_error(message: str) -> None:
    # CI merges both streams through tee; keep the report's order.
    sys.stdout.flush()
    print(f"zzz-inventory: {message}", file=sys.stderr)


class Parser(argparse.ArgumentParser):
    def error(self, _message):  # argparse echoes values, which may be private paths
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: invalid arguments\n")


def slice_argument(value: str) -> str:
    if len(value) > MAX_SLICE or re.fullmatch(SLICE, value, re.ASCII) is None:
        raise argparse.ArgumentTypeError("invalid slice")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = Parser(prog="zzz_inventory", description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=None,
                        help="pins to compare (default: crates/zzz-sys/natives-manifest.json)")
    parser.add_argument("--strict", action="store_true",
                        help="also fail when the release carries unpinned speech archives")
    parser.add_argument("--inspect", action="append", default=[], type=slice_argument,
                        metavar="SLICE", help="download and inspect one unpinned speech archive")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="private (0700) parent for --inspect downloads, which are always deleted")
    parser.add_argument("--use-gh-auth", action="store_true",
                        help="explicitly allow configured gh credentials locally (never CI)")
    args = parser.parse_args(argv)
    scratch: list[Path] = []
    try:
        status = run(args, scratch)
    except PULL.StageError as error:
        report_error(str(error))
        status = 1
    except (OSError, ValueError, tarfile.TarError, EOFError, zlib.error):
        # Exceptions can embed private paths, receipt values, or API response bodies.
        report_error("unable to read the pins or the engine release")
        status = 1
    finally:
        cleaned = all([remove_private(path) for path in scratch])
        if not cleaned:
            report_error(TEMPORARY_CLEANUP_FAILED)
    return status if cleaned else 1


def run(args: argparse.Namespace, scratch: list[Path]) -> int:
    """The report and any --inspect downloads; main owns the scratch directory."""
    requested = list(dict.fromkeys(args.inspect))
    pins = load_pins(args.manifest or PULL.DEFAULT_MANIFEST)
    if set(requested) & {pin.entry["slice"] for pin in pins}:
        report_error("--inspect takes an unpinned slice; zzz_pull.py verifies pinned archives")
        return 2
    tag = pins[0].release_tag
    repository, environment = PULL.github_environment(args.use_gh_auth)
    release = PULL.github_api(f"repos/{repository}/releases/tags/{tag}", environment)
    PULL.expect(release, "tag_name", tag, "release")
    PULL.expect(release, "draft", False, "release")
    release_id = release.get("id")
    PULL.require(type(release_id) is int and release_id > 0, "invalid release id")
    assets = release_assets(github_list(
        f"repos/{repository}/releases/{release_id}/assets?per_page={MAX_LISTED_ASSETS}",
        environment,
    ))
    inventory = classify(pins, assets)
    for text in render(inventory, tag, len(assets)):
        print(text)
    failures = inventory.failures
    print(f"result: {len(pins) - len(failures)} of {len(pins)} pinned archive(s) ok")
    if inventory.unpinned:
        print(f"notice: {len(inventory.unpinned)} unpinned speech archive(s) in {tag}; "
              "review one with --inspect SLICE before adopting a pin")
    status = 0
    if failures:
        report_error(f"{len(failures)} pinned archive(s) failed: "
                     f"{', '.join(sorted(set(failures)))}")
        status = 1
    if inventory.unpinned and args.strict:
        report_error("--strict: the release carries unpinned speech archives")
        status = 1
    chosen = selected(inventory, requested)
    if chosen:
        if args.cache_dir is not None:
            PULL.private_directory(args.cache_dir)
            cache = args.cache_dir
        else:
            scratch.append(Path(tempfile.mkdtemp(prefix="zzz-inventory-")))
            cache = scratch[-1]
        withheld = 0
        for item in chosen:
            if not inspect(item, tag=tag, pins=pins, repository=repository,
                           environment=environment, cache=cache,
                           cache_is_scratch=bool(scratch)):
                withheld += 1
        if withheld:
            report_error(f"--inspect: {withheld} candidate row(s) withheld; see the failed checks")
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
